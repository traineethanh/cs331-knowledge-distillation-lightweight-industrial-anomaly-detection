"""Training Dynamics Visualizer for DSKD & FC-DSKD (Method A).

Generates publication-quality charts for:
1. Multi-epoch training loss convergence (L_e, L_d, L_total, L_val).
2. Cross-student consistency loss L_ed and warmup schedule beta(t).
3. Comparative convergence analysis: Baseline vs FC-DSKD.
4. Spatial focal weight distribution and gradient modulation evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np


class TrainingVisualizer:
    """Produces visual charts illustrating training convergence and dynamics."""

    def __init__(self, style: str = "seaborn-v0_8-whitegrid", dpi: int = 300) -> None:
        self.dpi = dpi
        try:
            plt.style.use(style)
        except Exception:
            # Fallback to default style
            plt.style.use("default")

    def plot_training_curves(
        self,
        history: Dict[str, list],
        save_path: Optional[Union[str, Path]] = None,
        title: str = "FC-DSKD Training Convergence (Method A)",
    ) -> plt.Figure:
        """Plots multi-panel training loss convergence curves.
        
        Args:
            history: Dictionary containing lists for "epoch", "train_loss_e", "train_loss_d",
                     "train_loss_total", and optionally "val_loss_total", "train_loss_ed", "beta".
            save_path: Destination image path (e.g. "training_curves.png").
            title: Overall figure title.
            
        Returns:
            Matplotlib Figure object.
        """
        epochs = history.get("epoch", list(range(1, len(history.get("train_loss_total", [])) + 1)))
        has_ed = "train_loss_ed" in history and len(history["train_loss_ed"]) > 0
        has_beta = "beta" in history and len(history["beta"]) > 0
        has_val = "val_loss_total" in history and len(history["val_loss_total"]) > 0

        # Create a 2x2 or 1x3 grid based on available metrics
        fig, axes = plt.subplots(1, 3 if has_ed else 2, figsize=(15 if has_ed else 11, 4.5), dpi=self.dpi)
        if not isinstance(axes, (np.ndarray, list)):
            axes = [axes]

        # Panel 1: S_e vs S_d Loss
        ax0 = axes[0]
        if "train_loss_e" in history:
            ax0.plot(epochs, history["train_loss_e"], label=r"$S_e$ Loss ($\ell_e$)", color="#1f77b4", linewidth=2.0)
        if "train_loss_d" in history:
            ax0.plot(epochs, history["train_loss_d"], label=r"$S_d$ Loss ($\ell_d$)", color="#ff7f0e", linewidth=2.0)
        ax0.set_xlabel("Epoch", fontsize=11, fontweight="bold")
        ax0.set_ylabel("Distillation Loss", fontsize=11, fontweight="bold")
        ax0.set_title("Student Encoder vs Decoder Loss", fontsize=12, fontweight="bold")
        ax0.grid(True, linestyle="--", alpha=0.6)
        ax0.legend(frameon=True, loc="upper right")

        # Panel 2: Total Train vs Validation Loss
        ax1 = axes[1]
        if "train_loss_total" in history:
            ax1.plot(epochs, history["train_loss_total"], label="Train Total Loss", color="#2ca02c", linewidth=2.2)
        if has_val:
            val_pairs = [(ep, v) for ep, v in zip(epochs, history["val_loss_total"]) if v is not None]
            if val_pairs:
                val_eps, val_vals = zip(*val_pairs)
                ax1.plot(val_eps, val_vals, label="Validation Loss (Normal)", color="#d62728", linewidth=2.0, linestyle="--", marker="o", markersize=2.5)
        ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Total Loss", fontsize=11, fontweight="bold")
        ax1.set_title("Loss Convergence & Generalization", fontsize=12, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend(frameon=True, loc="upper right")

        # Panel 3: Cross-Student Consistency & Warmup (if Method A)
        if has_ed and len(axes) > 2:
            ax2 = axes[2]
            color_ed = "#9467bd"
            color_beta = "#8c564b"

            ax2.plot(epochs, history["train_loss_ed"], label=r"Consistency $\ell_{e-d}^{asym}$", color=color_ed, linewidth=2.0)
            ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
            ax2.set_ylabel(r"Cross-Student Loss $\ell_{e-d}$", fontsize=11, fontweight="bold", color=color_ed)
            ax2.tick_params(axis="y", labelcolor=color_ed)
            ax2.grid(True, linestyle="--", alpha=0.6)

            if has_beta:
                ax2_twin = ax2.twinx()
                ax2_twin.plot(epochs, history["beta"], label=r"Warmup $\beta(t)$", color=color_beta, linewidth=1.8, linestyle=":")
                ax2_twin.set_ylabel(r"Weight $\beta(t)$", fontsize=11, fontweight="bold", color=color_beta)
                ax2_twin.tick_params(axis="y", labelcolor=color_beta)
                ax2_twin.set_ylim(0, max(0.2, max(history["beta"]) * 1.25))

            ax2.set_title("Cross-Student Consistency Regularization", fontsize=12, fontweight="bold")

        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()

        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, bbox_inches="tight", dpi=self.dpi)
            plt.close(fig)

        return fig

    def plot_comparative_convergence(
        self,
        baseline_history: Dict[str, list],
        method_a_history: Dict[str, list],
        save_path: Optional[Union[str, Path]] = None,
        category: str = "carpet",
    ) -> plt.Figure:
        """Plots side-by-side comparison of baseline vs FC-DSKD training convergence."""
        epochs_base = baseline_history.get("epoch", list(range(1, len(baseline_history.get("train_loss_total", [])) + 1)))
        epochs_a = method_a_history.get("epoch", list(range(1, len(method_a_history.get("train_loss_total", [])) + 1)))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=self.dpi)

        # Subplot 1: Total Training Loss
        ax1.plot(epochs_base, baseline_history.get("train_loss_total", []), label="Baseline B0-Clean", color="#7f7f7f", linewidth=2.0, linestyle="--")
        ax1.plot(epochs_a, method_a_history.get("train_loss_total", []), label="Method A (FC-DSKD)", color="#1f77b4", linewidth=2.2)
        ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Total Training Loss", fontsize=11, fontweight="bold")
        ax1.set_title(f"Training Loss Trajectory ({category})", fontsize=12, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend(frameon=True)

        # Subplot 2: Validation Loss
        val_base = baseline_history.get("val_loss_total", baseline_history.get("train_loss_total", []))
        val_a = method_a_history.get("val_loss_total", method_a_history.get("train_loss_total", []))

        vb_pairs = [(ep, v) for ep, v in zip(epochs_base, val_base) if v is not None]
        va_pairs = [(ep, v) for ep, v in zip(epochs_a, val_a) if v is not None]
        if vb_pairs:
            ep_b, v_b = zip(*vb_pairs)
            ax2.plot(ep_b, v_b, label="Baseline B0-Clean", color="#7f7f7f", linewidth=2.0, linestyle="--")
        if va_pairs:
            ep_a, v_a = zip(*va_pairs)
            ax2.plot(ep_a, v_a, label="Method A (FC-DSKD)", color="#2ca02c", linewidth=2.2)
        ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Validation Loss (Normal Data)", fontsize=11, fontweight="bold")
        ax2.set_title(f"Validation Convergence Fidelity ({category})", fontsize=12, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend(frameon=True)

        fig.suptitle(f"Training Convergence Comparison: Baseline vs Method A ({category})", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()

        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, bbox_inches="tight", dpi=self.dpi)
            plt.close(fig)

        return fig

    def plot_focal_weights_distribution(
        self,
        weights_e: np.ndarray,
        weights_d: np.ndarray,
        save_path: Optional[Union[str, Path]] = None,
    ) -> plt.Figure:
        """Plots distribution of spatial focal weights demonstrating hard-mining modulation."""
        fig, ax = plt.subplots(figsize=(7, 4), dpi=self.dpi)

        w_e_flat = weights_e.reshape(-1)
        w_d_flat = weights_d.reshape(-1)

        ax.hist(w_e_flat, bins=50, alpha=0.65, label=r"$S_e$ Focal Weights ($w_e$)", color="#1f77b4", density=True)
        ax.hist(w_d_flat, bins=50, alpha=0.65, label=r"$S_d$ Focal Weights ($w_d$)", color="#ff7f0e", density=True)
        ax.axvline(1.0, color="red", linestyle="--", linewidth=1.8, label="Uniform Weight (Baseline: w=1.0)")

        ax.set_xlabel(r"Spatial Focal Weight $w_{ij}^k$", fontsize=11, fontweight="bold")
        ax.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
        ax.set_title("Self-Normalized Spatial Focal Weight Distribution", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(frameon=True, loc="upper right")

        plt.tight_layout()
        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, bbox_inches="tight", dpi=self.dpi)
            plt.close(fig)

        return fig
