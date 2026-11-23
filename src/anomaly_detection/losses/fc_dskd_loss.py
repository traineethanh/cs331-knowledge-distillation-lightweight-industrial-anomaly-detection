"""Focal & Contextual Loss for Dual-Student Knowledge Distillation (FC-DSKD - Method A).

Reference Formulation:
Method A Proposal: Focal Collaborative Dual-Student Distillation with Calibrated
Complementary Anomaly Map Fusion (FC-DSKD)
Equations: (Eq. A1) - (Eq. A9)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.anomaly_detection.models.dskd import l2_normalize_features


def compute_contextual_patch_features(
    features: torch.Tensor,
    kernel_size: int = 3,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Computes local contextual patch representation via spatial average pooling (Eq. A2).
    
    Args:
        features: Feature tensor of shape [B, C, H, W].
        kernel_size: Context pooling kernel size (default 3x3).
        eps: Small epsilon for numerical stability.
        
    Returns:
        L2-normalized contextual patch features of shape [B, C, H, W].
    """
    pad = kernel_size // 2
    # Spatial average pooling across local neighborhood N_r(i, j)
    f_bar = F.avg_pool2d(features, kernel_size=kernel_size, stride=1, padding=pad)
    # Unit-L2 normalization on contextual representation
    norm = torch.norm(f_bar, p=2, dim=1, keepdim=True)
    return f_bar / (norm + eps)


def compute_fc_layer_discrepancy(
    f_t: torch.Tensor,
    f_s: torch.Tensor,
    loss_lambda: float = 0.1,
    omega_ctx: float = 0.5,
    norm_variant: str = "N1",
    kernel_size: int = 3,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes point-wise and contextual patch discrepancy maps at layer k (Eq. A3-A5).
    
    Args:
        f_t: Teacher feature tensor [B, C, H, W].
        f_s: Student feature tensor [B, C, H, W].
        loss_lambda: Weight balancing L2 and cosine terms (default 0.1).
        omega_ctx: Weight for contextual patch discrepancy term (default 0.5).
        norm_variant: Feature normalization variant ("N1" unit-L2).
        kernel_size: Neighborhood window size (default 3x3).
        eps: Small constant for stability.
        
    Returns:
        Tuple:
        - m_k: Combined discrepancy map [B, 1, H, W] (Eq. A5).
        - d_pt: Point-wise discrepancy map [B, 1, H, W] (Eq. A3).
        - d_ctx: Contextual patch discrepancy map [B, 1, H, W] (Eq. A4).
    """
    if norm_variant == "N1":
        # Eq. A1: Point-wise Unit-L2 normalized features
        norm_t = l2_normalize_features(f_t, eps=eps)
        norm_s = l2_normalize_features(f_s, eps=eps)

        # Eq. A3: Point-wise discrepancy = 0.5 * lambda * ||norm_t - norm_s||^2 + (1 - cos_sim)
        loss_l2_pt = 0.5 * torch.sum((norm_t - norm_s) ** 2, dim=1, keepdim=True)
        cos_sim_pt = torch.sum(norm_t * norm_s, dim=1, keepdim=True)
        d_pt = loss_lambda * loss_l2_pt + (1.0 - cos_sim_pt)

        # Eq. A2 & A4: Contextual patch representation and discrepancy
        if omega_ctx > 0.0:
            g_t = compute_contextual_patch_features(f_t, kernel_size=kernel_size, eps=eps)
            g_s = compute_contextual_patch_features(f_s, kernel_size=kernel_size, eps=eps)
            cos_sim_ctx = torch.sum(g_t * g_s, dim=1, keepdim=True)
            d_ctx = 1.0 - cos_sim_ctx
        else:
            d_ctx = torch.zeros_like(d_pt)

    elif norm_variant == "N2":
        # Unnormalized features
        loss_l2_pt = 0.5 * torch.sum((f_t - f_s) ** 2, dim=1, keepdim=True)
        norm_t_len = torch.norm(f_t, p=2, dim=1, keepdim=True)
        norm_s_len = torch.norm(f_s, p=2, dim=1, keepdim=True)
        cos_sim_pt = torch.sum(f_t * f_s, dim=1, keepdim=True) / torch.clamp(norm_t_len * norm_s_len, min=eps)
        d_pt = loss_lambda * loss_l2_pt + (1.0 - cos_sim_pt)

        if omega_ctx > 0.0:
            g_t = compute_contextual_patch_features(f_t, kernel_size=kernel_size, eps=eps)
            g_s = compute_contextual_patch_features(f_s, kernel_size=kernel_size, eps=eps)
            cos_sim_ctx = torch.sum(g_t * g_s, dim=1, keepdim=True)
            d_ctx = 1.0 - cos_sim_ctx
        else:
            d_ctx = torch.zeros_like(d_pt)
    else:
        raise ValueError(f"Unsupported norm_variant: {norm_variant}")

    # Eq. A5: M^k = d_pt^k + omega_ctx * d_ctx^k
    m_k = d_pt + omega_ctx * d_ctx
    return m_k, d_pt, d_ctx


def compute_spatial_focal_weights(
    discrepancy_map: torch.Tensor,
    gamma: float = 1.0,
    max_weight: float = 5.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Computes self-normalized spatial-focal hard-mining weights (Eq. A6).
    
    Formula:
        w_{ij} = (sg[M_{ij}] + eps)^gamma / mean((sg[M_{uv}] + eps)^gamma)
        
    When gamma == 0, w_{ij} = 1.0 everywhere (degenerate baseline uniform weighting).
    The weights are normalized such that mean(w) == 1.0 across spatial dimensions.
    An optional upper clamp (max_weight) prevents gradient explosion on outlier spikes.
    
    Args:
        discrepancy_map: Tensor of shape [B, 1, H, W].
        gamma: Focal exponent (default 1.0).
        max_weight: Upper bound for focal weight before renormalization (default 5.0).
        eps: Small constant for numerical stability.
        
    Returns:
        Focal weights tensor of shape [B, 1, H, W] with detached gradient.
    """
    if gamma <= 0.0:
        return torch.ones_like(discrepancy_map)

    # Detach gradient to ensure weights only guide gradient scaling without altering metric
    detached_map = discrepancy_map.detach()
    
    # Non-negative safe clipping
    safe_map = torch.clamp(detached_map, min=0.0) + eps

    # Numerator: (sg[M] + eps)^gamma
    powered = safe_map ** gamma

    # Spatial mean per sample: [B, 1, 1, 1]
    spatial_mean = torch.mean(powered, dim=(2, 3), keepdim=True) + eps

    # Self-normalized weights: mean(w) == 1.0 per sample
    weights = powered / spatial_mean

    # Optional stabilization clamp and re-normalization
    if max_weight > 0.0:
        weights = torch.clamp(weights, max=max_weight)
        re_mean = torch.mean(weights, dim=(2, 3), keepdim=True) + eps
        weights = weights / re_mean

    return weights


class SpatialFocalContextualLoss(nn.Module):
    """Computes Module A1: Spatial-Focal & Contextual Patch Distillation Loss (Eq. A1-A7)."""

    def __init__(
        self,
        loss_lambda: float = 0.1,
        omega_ctx: float = 0.5,
        gamma: float = 1.0,
        norm_variant: str = "N1",
        max_weight: float = 5.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.loss_lambda = loss_lambda
        self.omega_ctx = omega_ctx
        self.gamma = gamma
        self.norm_variant = norm_variant
        self.max_weight = max_weight
        self.eps = eps

    def forward(
        self,
        features_t: List[torch.Tensor],
        features_s: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Calculates focal-weighted distillation loss between Teacher and Student.
        
        Args:
            features_t: Teacher multi-scale features [F_t^1, F_t^2, F_t^3].
            features_s: Student multi-scale features [F_s^1, F_s^2, F_s^3].
            
        Returns:
            Tuple of:
            - loss: Scalar focal distillation loss (Eq. A7).
            - maps: List of K raw discrepancy maps [B, 1, H_k, W_k].
            - weights: List of K spatial focal weight maps [B, 1, H_k, W_k].
        """
        k_stages = len(features_t)
        maps: List[torch.Tensor] = []
        weights: List[torch.Tensor] = []
        loss_total = torch.tensor(0.0, device=features_t[0].device)

        for k in range(k_stages):
            m_k, _, _ = compute_fc_layer_discrepancy(
                features_t[k],
                features_s[k],
                loss_lambda=self.loss_lambda,
                omega_ctx=self.omega_ctx,
                norm_variant=self.norm_variant,
                eps=self.eps,
            )
            w_k = compute_spatial_focal_weights(
                m_k,
                gamma=self.gamma,
                max_weight=self.max_weight,
                eps=self.eps,
            )

            # Eq. A7: Focal-weighted spatial mean
            weighted_map = w_k * m_k
            layer_loss = torch.mean(weighted_map)

            maps.append(m_k)
            weights.append(w_k)
            loss_total = loss_total + layer_loss

        loss = loss_total / k_stages
        return loss, maps, weights


class CrossStudentConsistencyLoss(nn.Module):
    """Computes Module A2: Asymmetric Stop-Gradient Cross-Student Consistency Loss (Eq. A8).
    
    Constrains Student Decoder S_d to stay consistent with Student Encoder S_e on normal samples:
        sg[F_e^k] -> F_d^k
    """

    def __init__(
        self,
        loss_lambda: float = 0.1,
        omega_ctx: float = 0.5,
        norm_variant: str = "N1",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.loss_lambda = loss_lambda
        self.omega_ctx = omega_ctx
        self.norm_variant = norm_variant
        self.eps = eps

    def forward(
        self,
        features_e: List[torch.Tensor],
        features_d: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Calculates asymmetric consistency loss where S_e features are detached.
        
        Args:
            features_e: Student Encoder features [F_e^1, F_e^2, F_e^3].
            features_d: Student Decoder features [F_d^1, F_d^2, F_d^3].
            
        Returns:
            Tuple of:
            - loss: Scalar cross-student consistency loss (Eq. A8).
            - maps_e_d: List of K cross-student discrepancy maps [B, 1, H_k, W_k].
        """
        k_stages = len(features_e)
        maps_e_d: List[torch.Tensor] = []
        loss_total = torch.tensor(0.0, device=features_e[0].device)

        for k in range(k_stages):
            # Asymmetric stop-gradient: Detach S_e features so S_e is not regularized by S_d
            f_e_detached = features_e[k].detach()
            f_d = features_d[k]

            m_ed_k, _, _ = compute_fc_layer_discrepancy(
                f_e_detached,
                f_d,
                loss_lambda=self.loss_lambda,
                omega_ctx=self.omega_ctx,
                norm_variant=self.norm_variant,
                eps=self.eps,
            )

            maps_e_d.append(m_ed_k)
            loss_total = loss_total + torch.mean(m_ed_k)

        loss = loss_total / k_stages
        return loss, maps_e_d


class FCDSKDLoss(nn.Module):
    """Complete Unified Loss for FC-DSKD (Method A).
    
    Integrates:
    - Module A1: Spatial-Focal & Contextual Patch Distillation for S_e and S_d (Eq. A7a, A7b).
    - Module A2: Asymmetric Cross-Student Consistency with Warmup (Eq. A8, A9).
    """

    def __init__(
        self,
        loss_lambda: float = 0.1,
        omega_ctx: float = 0.5,
        gamma: float = 1.0,
        beta_max: float = 0.15,
        warmup_epochs: int = 20,
        norm_variant: str = "N1",
        max_weight: float = 5.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.loss_lambda = loss_lambda
        self.omega_ctx = omega_ctx
        self.gamma = gamma
        self.beta_max = beta_max
        self.warmup_epochs = warmup_epochs
        self.norm_variant = norm_variant
        self.max_weight = max_weight
        self.eps = eps

        self.focal_distill = SpatialFocalContextualLoss(
            loss_lambda=loss_lambda,
            omega_ctx=omega_ctx,
            gamma=gamma,
            norm_variant=norm_variant,
            max_weight=max_weight,
            eps=eps,
        )

        self.cross_consistency = CrossStudentConsistencyLoss(
            loss_lambda=loss_lambda,
            omega_ctx=omega_ctx,
            norm_variant=norm_variant,
            eps=eps,
        )

    def get_current_beta(self, epoch: int) -> float:
        """Calculates current consistency weight beta(t) following linear warmup schedule."""
        if self.warmup_epochs <= 0:
            return self.beta_max
        ratio = min(1.0, float(epoch) / float(self.warmup_epochs))
        return self.beta_max * ratio

    def forward(
        self,
        features_t: List[torch.Tensor],
        features_e: List[torch.Tensor],
        features_d: List[torch.Tensor],
        epoch: int = 1,
    ) -> Dict[str, Any]:
        """Calculates complete training losses for S_e and S_d.
        
        Args:
            features_t: Teacher multi-scale features [F_t^1, F_t^2, F_t^3].
            features_e: Student Encoder features [F_e^1, F_e^2, F_e^3].
            features_d: Student Decoder features [F_d^1, F_d^2, F_d^3].
            epoch: Current training epoch (1-based) for beta warmup.
            
        Returns:
            Dict containing:
            - "loss_e": Loss for S_e (Eq. A9).
            - "loss_d": Loss for S_d + DFE (Eq. A9).
            - "loss_ed": Unweighted cross-student consistency loss (Eq. A8).
            - "beta": Current beta value.
            - "loss_total": loss_e + loss_d.
            - "maps_t_e": List of K discrepancy maps between T and S_e.
            - "maps_t_d": List of K discrepancy maps between T and S_d.
            - "maps_e_d": List of K cross-student discrepancy maps.
            - "weights_e": List of K focal weight maps for S_e.
            - "weights_d": List of K focal weight maps for S_d.
        """
        # Module A1: Compute focal distillation losses for S_e and S_d
        loss_e_focal, maps_t_e, weights_e = self.focal_distill(features_t, features_e)
        loss_d_focal, maps_t_d, weights_d = self.focal_distill(features_t, features_d)

        # Module A2: Compute asymmetric cross-student consistency loss
        loss_ed, maps_e_d = self.cross_consistency(features_e, features_d)

        # Warmup coefficient beta(t)
        current_beta = self.get_current_beta(epoch)

        # Eq. A9: Independent training objectives
        # L_e = l_e^focal
        loss_e = loss_e_focal
        # L_d = l_d^focal + beta(t) * l_ed^asym
        loss_d = loss_d_focal + current_beta * loss_ed

        return {
            "loss_e": loss_e,
            "loss_d": loss_d,
            "loss_ed": loss_ed,
            "beta": current_beta,
            "loss_total": loss_e + loss_d,
            "maps_t_e": maps_t_e,
            "maps_t_d": maps_t_d,
            "maps_e_d": maps_e_d,
            "weights_e": weights_e,
            "weights_d": weights_d,
        }
