"""Calibrated Anomaly Scorer for FC-DSKD (Method A - Module A3).

Implements:
1. Normal-Validation Calibration (Eq. A10a, A10b) under Zero Test Leakage protocol.
2. Rectified Z-score Standardization (Eq. A11).
3. Synergistic Multi-Scale Complementary Fusion (Eq. A12).
4. Bilinear Upsampling + Gaussian Smoothing (Eq. A13).
5. Tail-Fraction Value-at-Risk Image Scoring (Eq. A14).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

from src.anomaly_detection.losses.fc_dskd_loss import (
    compute_contextual_patch_features,
    compute_fc_layer_discrepancy,
)
from src.anomaly_detection.models.dskd import DSKDModel, l2_normalize_features


class NormalCalibrator:
    """Computes and stores normal-validation calibration statistics {(mu_s^k, sigma_s^k)}.
    
    Adheres strictly to the Zero Test-Set Leakage protocol:
    Calibration is calculated exclusively on `val/good` normal images (or train/good).
    """

    def __init__(self, eps: float = 1e-8, min_sigma: float = 1e-3) -> None:
        self.eps = eps
        self.min_sigma = min_sigma
        self.stats: Dict[str, Dict[str, float]] = {}

    @torch.no_grad()
    def fit(
        self,
        model: DSKDModel,
        val_loader: DataLoader,
        loss_lambda: float = 0.1,
        omega_ctx: float = 0.5,
        norm_variant: str = "N1",
        device: Optional[torch.device] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Fits empirical mean and std of discrepancy maps on normal validation set.
        
        Args:
            model: Trained DSKDModel.
            val_loader: DataLoader containing normal images (val/good).
            loss_lambda: Lambda coefficient (default 0.1).
            omega_ctx: Context coefficient (default 0.5).
            norm_variant: Normalization variant (default "N1").
            device: Compute device.
            
        Returns:
            Dictionary with keys like "t-e_k0", "t-d_k0", "e-d_k0" storing "mean" and "std".
        """
        model.eval()
        dev = device or next(model.parameters()).device

        # Accumulators: sum and sum of squares per source and layer
        sources = ["t-e", "t-d", "e-d"]
        sums: Dict[str, float] = {}
        sq_sums: Dict[str, float] = {}
        pixel_counts: Dict[str, int] = {}

        for batch in val_loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            elif isinstance(batch, dict):
                images = batch["image"]
            else:
                images = batch

            images = images.to(dev)
            f_t, f_e, f_d = model(images)
            k_stages = len(f_t)

            for k in range(k_stages):
                # Discrepancy maps
                m_te, _, _ = compute_fc_layer_discrepancy(
                    f_t[k], f_e[k],
                    loss_lambda=loss_lambda,
                    omega_ctx=omega_ctx,
                    norm_variant=norm_variant,
                    eps=self.eps,
                )
                m_td, _, _ = compute_fc_layer_discrepancy(
                    f_t[k], f_d[k],
                    loss_lambda=loss_lambda,
                    omega_ctx=omega_ctx,
                    norm_variant=norm_variant,
                    eps=self.eps,
                )
                m_ed, _, _ = compute_fc_layer_discrepancy(
                    f_e[k], f_d[k],
                    loss_lambda=loss_lambda,
                    omega_ctx=omega_ctx,
                    norm_variant=norm_variant,
                    eps=self.eps,
                )

                layer_maps = {"t-e": m_te, "t-d": m_td, "e-d": m_ed}

                for s_name, m_tensor in layer_maps.items():
                    key = f"{s_name}_k{k}"
                    num_px = m_tensor.numel()
                    s_val = float(torch.sum(m_tensor).item())
                    sq_val = float(torch.sum(m_tensor ** 2).item())

                    sums[key] = sums.get(key, 0.0) + s_val
                    sq_sums[key] = sq_sums.get(key, 0.0) + sq_val
                    pixel_counts[key] = pixel_counts.get(key, 0) + num_px

        # Compute empirical mean and standard deviation
        stats: Dict[str, Dict[str, float]] = {}
        for key in sums:
            total_n = max(1, pixel_counts[key])
            mean_val = sums[key] / total_n
            variance = max(0.0, (sq_sums[key] / total_n) - (mean_val ** 2))
            std_val = max(self.min_sigma, float(np.sqrt(variance + self.eps)))

            stats[key] = {
                "mean": mean_val,
                "std": std_val,
                "count": total_n,
            }

        self.stats = stats
        return stats

    def save(self, filepath: Union[str, Path]) -> None:
        """Saves calibration statistics to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.stats, f, indent=2)

    def load(self, filepath: Union[str, Path]) -> Dict[str, Dict[str, float]]:
        """Loads calibration statistics from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            self.stats = json.load(f)
        return self.stats

    def get(self, source: str, layer_idx: int) -> Tuple[float, float]:
        """Retrieves (mean, std) for a given discrepancy source and layer index."""
        key = f"{source}_k{layer_idx}"
        if key not in self.stats:
            # Fallback to neutral standardization if not calibrated
            return 0.0, 1.0
        return self.stats[key]["mean"], self.stats[key]["std"]


class FCDSKDAnomalyScorer:
    """Calibrated Multi-Scale Complementary Anomaly Scorer for FC-DSKD (Method A).
    
    Generates high-fidelity pixel anomaly maps and noise-robust image anomaly scores.
    """

    def __init__(
        self,
        calibrator: Optional[NormalCalibrator] = None,
        img_size: int = 256,
        loss_lambda: float = 0.1,
        omega_ctx: float = 0.5,
        alpha_weights: Tuple[float, float, float] = (0.4, 0.6, 0.8),
        eta_concordance: float = 0.3,
        zeta_consistency: float = 0.0,
        rho_tail: float = 0.001,  # Top-0.1% area (65 pixels for 256x256)
        gaussian_sigma: float = 4.0,
        norm_variant: str = "N1",
        use_calibration: bool = True,
        eps: float = 1e-8,
    ) -> None:
        self.calibrator = calibrator or NormalCalibrator()
        self.img_size = img_size
        self.loss_lambda = loss_lambda
        self.omega_ctx = omega_ctx
        self.alpha_weights = alpha_weights
        self.eta_concordance = eta_concordance
        self.zeta_consistency = zeta_consistency
        self.rho_tail = rho_tail
        self.gaussian_sigma = gaussian_sigma
        self.norm_variant = norm_variant
        self.use_calibration = use_calibration
        self.eps = eps

    def compute_tail_fraction_score(
        self,
        anomaly_map: np.ndarray,
        rho_tail: Optional[float] = None,
    ) -> float:
        """Computes image-level anomaly score as the mean of Top-q% highest pixels (Eq. A14).
        
        Args:
            anomaly_map: 2D smoothed anomaly map of shape [H, W].
            rho_tail: Fraction of tail pixels (e.g. 0.001 for Top-0.1%).
            
        Returns:
            Scalar anomaly score.
        """
        rho = self.rho_tail if rho_tail is None else rho_tail
        if rho <= 0.0:
            return float(np.max(anomaly_map))

        total_pixels = anomaly_map.size
        k_tail = max(1, int(np.floor(rho * total_pixels)))
        flat_map = anomaly_map.reshape(-1)

        # Fast partition to retrieve top k elements without full O(N log N) sort
        top_k_indices = np.argpartition(flat_map, -k_tail)[-k_tail:]
        return float(np.mean(flat_map[top_k_indices]))

    @torch.no_grad()
    def predict_batch(
        self,
        model: DSKDModel,
        images: torch.Tensor,
        return_components: bool = False,
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]]:
        """Predicts calibrated anomaly maps and image scores for a batch of images.
        
        Args:
            model: Trained DSKDModel in eval mode.
            images: Tensor of shape [B, 3, H, W].
            return_components: If True, also returns intermediate components for visualization.
            
        Returns:
            Tuple of:
            - smoothed_maps: NumPy array [B, H, W] of continuous pixel anomaly scores.
            - image_scores: NumPy array [B] of continuous image-level scores.
            - Optional components dict (when return_components=True).
        """
        model.eval()
        device = images.device
        batch_size = images.shape[0]

        # Extract features from T, S_e, S_d
        f_t, f_e, f_d = model(images)
        k_stages = len(f_t)

        fused_maps_tensor = torch.zeros((batch_size, 1, self.img_size, self.img_size), device=device)

        component_maps_dict: Dict[str, List[torch.Tensor]] = {
            "m_te_raw": [],
            "m_td_raw": [],
            "m_ed_raw": [],
            "m_te_calib": [],
            "m_td_calib": [],
            "m_fuse_layer": [],
        }

        need_ed = (self.zeta_consistency != 0.0) or return_components

        for k in range(k_stages):
            # 1. Compute layer discrepancy maps (Eq. A3 - A5) reusing per-branch normalized features
            if self.norm_variant == "N1":
                norm_t = l2_normalize_features(f_t[k], eps=self.eps)
                norm_e = l2_normalize_features(f_e[k], eps=self.eps)
                norm_d = l2_normalize_features(f_d[k], eps=self.eps)

                d_pt_te = (
                    self.loss_lambda * 0.5 * torch.sum((norm_t - norm_e) ** 2, dim=1, keepdim=True)
                    + (1.0 - torch.sum(norm_t * norm_e, dim=1, keepdim=True))
                )
                d_pt_td = (
                    self.loss_lambda * 0.5 * torch.sum((norm_t - norm_d) ** 2, dim=1, keepdim=True)
                    + (1.0 - torch.sum(norm_t * norm_d, dim=1, keepdim=True))
                )

                if self.omega_ctx > 0.0:
                    g_t = compute_contextual_patch_features(f_t[k], kernel_size=3, eps=self.eps)
                    g_e = compute_contextual_patch_features(f_e[k], kernel_size=3, eps=self.eps)
                    g_d = compute_contextual_patch_features(f_d[k], kernel_size=3, eps=self.eps)
                    m_te_k = d_pt_te + self.omega_ctx * (1.0 - torch.sum(g_t * g_e, dim=1, keepdim=True))
                    m_td_k = d_pt_td + self.omega_ctx * (1.0 - torch.sum(g_t * g_d, dim=1, keepdim=True))
                else:
                    g_e = g_d = None
                    m_te_k = d_pt_te
                    m_td_k = d_pt_td

                if need_ed:
                    d_pt_ed = (
                        self.loss_lambda * 0.5 * torch.sum((norm_e - norm_d) ** 2, dim=1, keepdim=True)
                        + (1.0 - torch.sum(norm_e * norm_d, dim=1, keepdim=True))
                    )
                    if self.omega_ctx > 0.0 and g_e is not None and g_d is not None:
                        m_ed_k = d_pt_ed + self.omega_ctx * (1.0 - torch.sum(g_e * g_d, dim=1, keepdim=True))
                    else:
                        m_ed_k = d_pt_ed
                else:
                    m_ed_k = None
            else:
                m_te_k, _, _ = compute_fc_layer_discrepancy(
                    f_t[k], f_e[k],
                    loss_lambda=self.loss_lambda,
                    omega_ctx=self.omega_ctx,
                    norm_variant=self.norm_variant,
                    eps=self.eps,
                )
                m_td_k, _, _ = compute_fc_layer_discrepancy(
                    f_t[k], f_d[k],
                    loss_lambda=self.loss_lambda,
                    omega_ctx=self.omega_ctx,
                    norm_variant=self.norm_variant,
                    eps=self.eps,
                )
                if need_ed:
                    m_ed_k, _, _ = compute_fc_layer_discrepancy(
                        f_e[k], f_d[k],
                        loss_lambda=self.loss_lambda,
                        omega_ctx=self.omega_ctx,
                        norm_variant=self.norm_variant,
                        eps=self.eps,
                    )
                else:
                    m_ed_k = None

            # 2. Rectified Z-score standardization (Eq. A11)
            if self.use_calibration:
                mu_te, std_te = self.calibrator.get("t-e", k)
                mu_td, std_td = self.calibrator.get("t-d", k)

                hat_te_k = torch.clamp((m_te_k - mu_te) / std_te, min=0.0)
                hat_td_k = torch.clamp((m_td_k - mu_td) / std_td, min=0.0)
                if m_ed_k is not None:
                    mu_ed, std_ed = self.calibrator.get("e-d", k)
                    hat_ed_k = torch.clamp((m_ed_k - mu_ed) / std_ed, min=0.0)
                else:
                    hat_ed_k = None
            else:
                hat_te_k = m_te_k
                hat_td_k = m_td_k
                hat_ed_k = m_ed_k

            # 3. Synergistic Multi-Scale Fusion (Eq. A12)
            alpha_k = self.alpha_weights[k] if k < len(self.alpha_weights) else 0.5
            
            # Complementary linear union (Soft-OR)
            linear_union = alpha_k * hat_td_k + (1.0 - alpha_k) * hat_te_k
            
            # Geometric concordance multiplicative boost (Soft-AND)
            concordance = self.eta_concordance * torch.sqrt(torch.clamp(hat_td_k * hat_te_k, min=0.0) + self.eps)
            
            # Cross-student consistency contribution
            if self.zeta_consistency != 0.0 and hat_ed_k is not None:
                m_fuse_k = linear_union + concordance + self.zeta_consistency * hat_ed_k
            else:
                m_fuse_k = linear_union + concordance

            # 4. Upsample to original image resolution and accumulate (Eq. A13)
            m_fuse_up = F.interpolate(
                m_fuse_k,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )
            fused_maps_tensor = fused_maps_tensor + m_fuse_up

            if return_components:
                component_maps_dict["m_te_raw"].append(m_te_k)
                component_maps_dict["m_td_raw"].append(m_td_k)
                component_maps_dict["m_ed_raw"].append(m_ed_k)
                component_maps_dict["m_te_calib"].append(hat_te_k)
                component_maps_dict["m_td_calib"].append(hat_td_k)
                component_maps_dict["m_fuse_layer"].append(m_fuse_up)

        # Convert to NumPy for Gaussian smoothing
        maps_np = fused_maps_tensor.squeeze(1).cpu().numpy().astype(np.float32)

        # 5. Gaussian filter smoothing (sigma = 4.0)
        smoothed_maps = np.zeros_like(maps_np)
        for i in range(batch_size):
            smoothed_maps[i] = gaussian_filter(maps_np[i], sigma=self.gaussian_sigma)

        # 6. Tail-fraction Top-q% image score (Eq. A14)
        image_scores = np.zeros(batch_size, dtype=np.float32)
        for i in range(batch_size):
            image_scores[i] = self.compute_tail_fraction_score(smoothed_maps[i])

        if return_components:
            # Process components for visualization
            vis_components: Dict[str, np.ndarray] = {
                "fused_raw": maps_np,
                "fused_smoothed": smoothed_maps,
            }
            # Upsample component maps for visualization
            if len(component_maps_dict["m_te_raw"]) > 0:
                te_sum = torch.zeros((batch_size, 1, self.img_size, self.img_size), device=device)
                td_sum = torch.zeros((batch_size, 1, self.img_size, self.img_size), device=device)
                for k in range(k_stages):
                    te_sum += F.interpolate(component_maps_dict["m_te_raw"][k], size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
                    td_sum += F.interpolate(component_maps_dict["m_td_raw"][k], size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
                vis_components["m_te_accum"] = te_sum.squeeze(1).cpu().numpy().astype(np.float32)
                vis_components["m_td_accum"] = td_sum.squeeze(1).cpu().numpy().astype(np.float32)

            return smoothed_maps, image_scores, vis_components

        return smoothed_maps, image_scores
