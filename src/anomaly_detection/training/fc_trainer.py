"""Specialized Training Pipeline for FC-DSKD (Method A).

Manages:
1. Dual-optimizer optimization with beta warmup schedule (Eq. A9).
2. Comprehensive multi-component loss logging (L_e, L_d, L_ed, beta).
3. Post-training automatic Normal-Validation Calibration (Module A3, Eq. A10).
4. Automatic visualization artifact generation (training curves, focal weight distributions).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.anomaly_detection.inference.calibrated_scorer import NormalCalibrator
from src.anomaly_detection.losses.fc_dskd_loss import FCDSKDLoss
from src.anomaly_detection.models.dskd import DSKDModel
from src.anomaly_detection.training.checkpoint import CheckpointManager
from src.anomaly_detection.visualization.training_visualizer import TrainingVisualizer


class FCDSKDTrainer:
    """Manages the end-to-end training and calibration lifecycle for FC-DSKD."""

    def __init__(
        self,
        model: DSKDModel,
        loss_fn: FCDSKDLoss,
        learning_rate: float = 0.001,
        betas: Tuple[float, float] = (0.5, 0.999),
        weight_decay: float = 0.0,
        device: Optional[torch.device] = None,
        checkpoint_dir: Union[str, Path] = "checkpoints/method_a_fc_dskd",
        clip_grad_norm: float = 1.0,
        auto_visualize: bool = True,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.clip_grad_norm = clip_grad_norm
        self.auto_visualize = auto_visualize
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Dual Adam optimizers
        self.optimizer_e = torch.optim.Adam(
            self.model.get_encoder_params(),
            lr=learning_rate,
            betas=betas,
            weight_decay=weight_decay,
        )

        self.optimizer_d = torch.optim.Adam(
            self.model.get_decoder_system_params(),
            lr=learning_rate,
            betas=betas,
            weight_decay=weight_decay,
        )

        self.checkpoint_manager = CheckpointManager(self.checkpoint_dir)
        self.visualizer = TrainingVisualizer()
        self.calibrator = NormalCalibrator()

        self.history: Dict[str, list] = {
            "epoch": [],
            "train_loss_e": [],
            "train_loss_d": [],
            "train_loss_ed": [],
            "train_loss_total": [],
            "beta": [],
            "val_loss_total": [],
        }

        # Cache of sample focal weights for visualization
        self.sample_weights_e: Optional[np.ndarray] = None
        self.sample_weights_d: Optional[np.ndarray] = None

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Runs one full training epoch for Method A."""
        self.model.train()
        self.model.teacher.eval()  # Teacher remains permanently frozen in eval mode

        total_loss_e = 0.0
        total_loss_d = 0.0
        total_loss_ed = 0.0
        num_batches = len(train_loader)

        current_beta = self.loss_fn.get_current_beta(epoch)

        for batch_idx, batch in enumerate(train_loader):
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            elif isinstance(batch, dict):
                images = batch["image"]
            else:
                images = batch

            images = images.to(self.device)

            self.optimizer_e.zero_grad()
            self.optimizer_d.zero_grad()

            # Forward pass
            f_t, f_e, f_d = self.model(images)

            # Compute Method A unified losses
            loss_dict = self.loss_fn(f_t, f_e, f_d, epoch=epoch)
            loss_e = loss_dict["loss_e"]
            loss_d = loss_dict["loss_d"]
            loss_ed = loss_dict["loss_ed"]

            # Backward pass
            if self.model.detach_dfe_input:
                # Disjoint subgraphs: S_e is completely isolated from S_d
                loss_e.backward()
                loss_d.backward()
            else:
                loss_e.backward(retain_graph=True)
                loss_d.backward()

            # Optional gradient clipping
            if self.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.get_encoder_params(), self.clip_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.model.get_decoder_system_params(), self.clip_grad_norm)

            self.optimizer_e.step()
            self.optimizer_d.step()

            total_loss_e += loss_e.item()
            total_loss_d += loss_d.item()
            total_loss_ed += loss_ed.item()

            # Save sample weights from the last batch for focal distribution visualization
            if batch_idx == num_batches - 1 and len(loss_dict["weights_e"]) > 0:
                self.sample_weights_e = loss_dict["weights_e"][0].detach().cpu().numpy()
                self.sample_weights_d = loss_dict["weights_d"][0].detach().cpu().numpy()

        avg_loss_e = total_loss_e / max(1, num_batches)
        avg_loss_d = total_loss_d / max(1, num_batches)
        avg_loss_ed = total_loss_ed / max(1, num_batches)

        return {
            "loss_e": avg_loss_e,
            "loss_d": avg_loss_d,
            "loss_ed": avg_loss_ed,
            "loss_total": avg_loss_e + avg_loss_d,
            "beta": current_beta,
        }

    @torch.no_grad()
    def validate(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Evaluates model convergence on normal validation images."""
        self.model.eval()

        total_loss_e = 0.0
        total_loss_d = 0.0
        num_batches = len(val_loader)

        for batch in val_loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            elif isinstance(batch, dict):
                images = batch["image"]
            else:
                images = batch

            images = images.to(self.device)
            f_t, f_e, f_d = self.model(images)
            loss_dict = self.loss_fn(f_t, f_e, f_d, epoch=epoch)

            total_loss_e += loss_dict["loss_e"].item()
            total_loss_d += loss_dict["loss_d"].item()

        avg_loss_e = total_loss_e / max(1, num_batches)
        avg_loss_d = total_loss_d / max(1, num_batches)

        return {
            "val_loss_e": avg_loss_e,
            "val_loss_d": avg_loss_d,
            "val_loss_total": avg_loss_e + avg_loss_d,
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 200,
        val_frequency: int = 5,
        save_best: bool = True,
        on_epoch_end: Optional[Callable[[int, Dict[str, float]], None]] = None,
    ) -> Dict[str, Any]:
        """Executes full multi-epoch training schedule followed by automatic validation calibration."""
        best_val_loss = float("inf")
        start_time = time.time()

        print(f"==================================================================")
        print(f"Starting FC-DSKD (Method A) Training on {self.device} for {epochs} epochs...")
        print(f"  Focal Exponent (gamma):    {self.loss_fn.gamma}")
        print(f"  Context Weight (omega_ctx): {self.loss_fn.omega_ctx}")
        print(f"  Max Beta (beta_max):       {self.loss_fn.beta_max} (Warmup: {self.loss_fn.warmup_epochs} epochs)")
        print(f"  Checkpoint Directory:      {self.checkpoint_dir}")
        print(f"==================================================================")

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            train_metrics = self.train_epoch(train_loader, epoch=epoch)
            epoch_duration = time.time() - epoch_start

            val_metrics = {}
            if val_loader is not None and (epoch % val_frequency == 0 or epoch == epochs):
                val_metrics = self.validate(val_loader, epoch=epoch)

            # Record history without substituting train loss on non-validation epochs
            val_logged: Optional[float] = (
                val_metrics["val_loss_total"]
                if val_metrics
                else (None if val_loader is not None else train_metrics["loss_total"])
            )

            self.history["epoch"].append(epoch)
            self.history["train_loss_e"].append(train_metrics["loss_e"])
            self.history["train_loss_d"].append(train_metrics["loss_d"])
            self.history["train_loss_ed"].append(train_metrics["loss_ed"])
            self.history["train_loss_total"].append(train_metrics["loss_total"])
            self.history["beta"].append(train_metrics["beta"])
            self.history["val_loss_total"].append(val_logged)

            # Select best checkpoint strictly on validation epochs when val_loader is provided
            if val_loader is not None:
                is_best = bool(val_metrics) and (val_metrics["val_loss_total"] < best_val_loss)
                if is_best:
                    best_val_loss = val_metrics["val_loss_total"]
            else:
                is_best = train_metrics["loss_total"] < best_val_loss
                if is_best:
                    best_val_loss = train_metrics["loss_total"]

            # Save checkpoint
            checkpoint_state = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_e_state_dict": self.optimizer_e.state_dict(),
                "optimizer_d_state_dict": self.optimizer_d.state_dict(),
                "best_val_loss": best_val_loss,
                "history": self.history,
                "gamma": self.loss_fn.gamma,
                "omega_ctx": self.loss_fn.omega_ctx,
            }

            self.checkpoint_manager.save(
                checkpoint_state,
                is_best=(is_best and save_best),
            )

            # Console output
            val_str = f" | Val: {val_metrics['val_loss_total']:.5f}" if val_metrics else ""
            best_mark = " [*Best*]" if is_best and (val_metrics or val_loader is None) else ""
            print(
                f"Epoch [{epoch:3d}/{epochs:3d}] ({epoch_duration:.2f}s) "
                f"L_e: {train_metrics['loss_e']:.5f} | "
                f"L_d: {train_metrics['loss_d']:.5f} | "
                f"L_ed: {train_metrics['loss_ed']:.5f} (beta={train_metrics['beta']:.3f}) | "
                f"Total: {train_metrics['loss_total']:.5f}"
                f"{val_str}{best_mark}"
            )

            if on_epoch_end is not None:
                combined_metrics = {**train_metrics, **val_metrics}
                on_epoch_end(epoch, combined_metrics)

        total_time = time.time() - start_time
        print(f"Training completed in {total_time / 60:.2f} minutes. Best Val Loss: {best_val_loss:.5f}")

        # Post-training Normal-Validation Calibration using best_checkpoint weights (when available)
        calib_stats = {}
        if val_loader is not None:
            best_ckpt_path = self.checkpoint_manager.get_best_checkpoint()
            if save_best and best_ckpt_path is not None:
                best_state = self.checkpoint_manager.load(best_ckpt_path, map_location=self.device)
                self.model.load_state_dict(best_state["model_state_dict"])
                print(
                    f"Loaded best checkpoint (epoch {best_state.get('epoch', '?')}) "
                    "for matched Normal-Validation Calibration (Module A3)..."
                )
            else:
                print("Running post-training Normal-Validation Calibration (Module A3)...")
            calib_stats = self.calibrator.fit(
                model=self.model,
                val_loader=val_loader,
                loss_lambda=self.loss_fn.loss_lambda,
                omega_ctx=self.loss_fn.omega_ctx,
                norm_variant=self.loss_fn.norm_variant,
                device=self.device,
            )
            calib_file = self.checkpoint_dir / "calibration_stats.json"
            self.calibrator.save(calib_file)
            print(f"Calibration stats saved to: {calib_file}")

        # Automatic Visualization Generation
        if self.auto_visualize:
            print("Generating visual training evidence charts...")
            curves_file = self.checkpoint_dir / "training_curves.png"
            self.visualizer.plot_training_curves(
                self.history,
                save_path=curves_file,
                title="FC-DSKD Training Dynamics (Method A)",
            )
            print(f"Saved training curves chart to: {curves_file}")

            if self.sample_weights_e is not None and self.sample_weights_d is not None:
                weights_file = self.checkpoint_dir / "focal_weights_distribution.png"
                self.visualizer.plot_focal_weights_distribution(
                    self.sample_weights_e,
                    self.sample_weights_d,
                    save_path=weights_file,
                )
                print(f"Saved focal weights distribution to: {weights_file}")

        return {
            "total_time_seconds": total_time,
            "best_val_loss": best_val_loss,
            "history": self.history,
            "calibration_stats": calib_stats,
        }
