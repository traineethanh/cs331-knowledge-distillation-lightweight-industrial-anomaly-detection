"""Anomaly Map and Defect Localization Visualizer for FC-DSKD.

Generates presentation-ready visual evidence for:
1. Side-by-side qualitative comparison: Input | GT Mask | Baseline Map | FC-DSKD Map | Overlay.
2. Multi-scale component decomposition: M_{t-e} (edge) vs M_{t-d} (context) vs M_{fuse}.
3. Halo suppression & hollow-core filling differential maps (Delta = M_FC - M_Base).
4. ROC & Precision-Recall curves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np


class AnomalyMapVisualizer:
    """Produces visual heatmaps and qualitative comparisons for anomaly localization."""

    def __init__(self, cmap: str = "turbo", dpi: int = 300) -> None:
        self.cmap = cmap
        self.dpi = dpi

    def create_comparison_grid(
        self,
        images: np.ndarray,
        gt_masks: np.ndarray,
        baseline_maps: np.ndarray,
        method_a_maps: np.ndarray,
        sample_indices: Optional[List[int]] = None,
        save_path: Optional[Union[str, Path]] = None,
        category: str = "industrial_sample",
        titles: Optional[List[str]] = None,
    ) -> plt.Figure:
        """Creates a multi-row visual comparison grid.
        
        Columns:
        1. Input Image
        2. Ground Truth Mask
        3. Baseline Anomaly Map (illustrating halo or hollow core)
        4. Method A (FC-DSKD) Anomaly Map (sharp boundary & solid core)
        5. Difference Map (Delta = Method A - Baseline)
        
        Args:
            images: Array of shape [N, H, W, 3] or [N, 3, H, W] in [0, 1] range.
            gt_masks: Binary ground-truth mask array of shape [N, H, W] in {0, 1}.
            baseline_maps: Baseline anomaly maps of shape [N, H, W].
            method_a_maps: Method A anomaly maps of shape [N, H, W].
            sample_indices: Subset of image indices to plot (default first min(N, 4)).
            save_path: Filepath to save the resulting image.
            category: Dataset category name.
            titles: Optional custom titles for each row.
            
        Returns:
            Matplotlib Figure.
        """
        # Ensure image channel order is [N, H, W, 3]
        if images.ndim == 4 and images.shape[1] == 3:
            images = np.transpose(images, (0, 2, 3, 1))

        # Clamp image pixel values to [0, 1] for visualization
        images = np.clip(images, 0.0, 1.0)

        n_total = len(images)
        if sample_indices is None:
            sample_indices = list(range(min(n_total, 4)))

        n_rows = len(sample_indices)
        fig, axes = plt.subplots(n_rows, 5, figsize=(16, 3.2 * n_rows), dpi=self.dpi)
        if n_rows == 1:
            axes = np.expand_dims(axes, 0)

        col_headers = [
            "Input Image",
            "Ground Truth Mask",
            "Baseline (DSKD B0)",
            "Method A (FC-DSKD)",
            r"Difference ($\Delta$ Map)",
        ]

        for r_idx, s_idx in enumerate(sample_indices):
            img = images[s_idx]
            gt = gt_masks[s_idx]
            base_map = baseline_maps[s_idx]
            fc_map = method_a_maps[s_idx]

            # Normalize maps to [0, 1] for visual contrast
            norm_base = (base_map - np.min(base_map)) / max(1e-8, (np.max(base_map) - np.min(base_map)))
            norm_fc = (fc_map - np.min(fc_map)) / max(1e-8, (np.max(fc_map) - np.min(fc_map)))
            delta_map = norm_fc - norm_base

            # Col 1: Original Image
            axes[r_idx, 0].imshow(img)
            axes[r_idx, 0].axis("off")
            if r_idx == 0:
                axes[r_idx, 0].set_title(col_headers[0], fontsize=12, fontweight="bold")

            # Col 2: Ground Truth Mask
            axes[r_idx, 1].imshow(gt, cmap="gray")
            axes[r_idx, 1].axis("off")
            if r_idx == 0:
                axes[r_idx, 1].set_title(col_headers[1], fontsize=12, fontweight="bold")

            # Col 3: Baseline Anomaly Map
            im3 = axes[r_idx, 2].imshow(norm_base, cmap=self.cmap, vmin=0, vmax=1)
            axes[r_idx, 2].axis("off")
            if r_idx == 0:
                axes[r_idx, 2].set_title(col_headers[2], fontsize=12, fontweight="bold")

            # Col 4: Method A Anomaly Map
            im4 = axes[r_idx, 3].imshow(norm_fc, cmap=self.cmap, vmin=0, vmax=1)
            axes[r_idx, 3].axis("off")
            if r_idx == 0:
                axes[r_idx, 3].set_title(col_headers[3], fontsize=12, fontweight="bold")

            # Col 5: Difference Heatmap (Seismic colormap: Red = Enhanced core, Blue = Suppressed halo)
            max_abs_delta = max(0.1, float(np.max(np.abs(delta_map))))
            im5 = axes[r_idx, 4].imshow(delta_map, cmap="coolwarm", vmin=-max_abs_delta, vmax=max_abs_delta)
            axes[r_idx, 4].axis("off")
            if r_idx == 0:
                axes[r_idx, 4].set_title(col_headers[4], fontsize=12, fontweight="bold")

        fig.suptitle(f"Qualitative Defect Localization Comparison ({category})", fontsize=15, fontweight="bold", y=0.995)
        plt.tight_layout()

        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, bbox_inches="tight", dpi=self.dpi)
            plt.close(fig)

        return fig

    def create_component_decomposition_grid(
        self,
        image: np.ndarray,
        gt_mask: np.ndarray,
        m_te: np.ndarray,
        m_td: np.ndarray,
        m_fuse: np.ndarray,
        save_path: Optional[Union[str, Path]] = None,
        title: str = "FC-DSKD Multi-Scale Component Decomposition",
    ) -> plt.Figure:
        """Visualizes the decomposition of the fused map into its constituent student representations.
        
        Demonstrates:
        - M_{t-e}: Sharp high-frequency edge localization (from Student Encoder S_e).
        - M_{t-d}: Broad semantic coverage (from Student Decoder S_d).
        - M_{fuse}: Synergistic combination eliminating false halos while filling defect centers.
        """
        if image.ndim == 3 and image.shape[0] == 3:
            image = np.transpose(image, (1, 2, 0))
        image = np.clip(image, 0.0, 1.0)

        fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), dpi=self.dpi)

        # Normalize components
        def _norm(x: np.ndarray) -> np.ndarray:
            return (x - np.min(x)) / max(1e-8, (np.max(x) - np.min(x)))

        norm_te = _norm(m_te)
        norm_td = _norm(m_td)
        norm_fuse = _norm(m_fuse)

        axes[0].imshow(image)
        axes[0].set_title("Input Image", fontsize=11, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(gt_mask, cmap="gray")
        axes[1].set_title("Ground Truth", fontsize=11, fontweight="bold")
        axes[1].axis("off")

        axes[2].imshow(norm_te, cmap=self.cmap)
        axes[2].set_title(r"$M_{t-e}$ (Encoder: High-Freq Edges)", fontsize=11, fontweight="bold")
        axes[2].axis("off")

        axes[3].imshow(norm_td, cmap=self.cmap)
        axes[3].set_title(r"$M_{t-d}$ (Decoder: Global Context)", fontsize=11, fontweight="bold")
        axes[3].axis("off")

        axes[4].imshow(norm_fuse, cmap=self.cmap)
        axes[4].set_title(r"$M_{fuse}$ (Synergistic Fusion)", fontsize=11, fontweight="bold")
        axes[4].axis("off")

        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()

        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, bbox_inches="tight", dpi=self.dpi)
            plt.close(fig)

        return fig

    def plot_roc_pr_comparison(
        self,
        base_fpr: np.ndarray,
        base_tpr: np.ndarray,
        base_auroc: float,
        fc_fpr: np.ndarray,
        fc_tpr: np.ndarray,
        fc_auroc: float,
        save_path: Optional[Union[str, Path]] = None,
        metric_name: str = "Pixel-Level AUROC",
        category: str = "carpet",
    ) -> plt.Figure:
        """Plots comparative ROC curve between Baseline and Method A."""
        fig, ax = plt.subplots(figsize=(6, 5), dpi=self.dpi)

        ax.plot(base_fpr, base_tpr, label=f"Baseline B0 (AUROC = {base_auroc * 100:.2f}%)", color="#7f7f7f", linewidth=2.0, linestyle="--")
        ax.plot(fc_fpr, fc_tpr, label=f"Method A FC-DSKD (AUROC = {fc_auroc * 100:.2f}%)", color="#1f77b4", linewidth=2.2)
        ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.2, label="Random Chance")

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate (FPR)", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Positive Rate (TPR)", fontsize=11, fontweight="bold")
        ax.set_title(f"{metric_name} Comparison ({category})", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="lower right", frameon=True)

        plt.tight_layout()
        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, bbox_inches="tight", dpi=self.dpi)
            plt.close(fig)

        return fig
