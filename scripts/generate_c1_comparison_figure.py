#!/usr/bin/env python3
"""Generate 3-Seed Core-5 Comparison Figure: B0-Clean vs FC-DSKD vs Lite-DSKD-0.50 vs C1."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    methods = [
        "B0-Clean\n(9.77M train)",
        "FC-DSKD (A)\n(9.77M train)",
        "Lite-DSKD (B3-0.50)\n(1.66M train)",
        "C1: FC-Lite-DSKD\n(1.66M train)",
    ]

    # Verified Core-5 3-seed (42, 123, 777) Mean & Std
    img_mean = [93.77, 95.09, 89.55, 94.64]
    img_std = [1.48, 0.33, 5.39, 0.29]

    pix_mean = [97.04, 98.02, 97.82, 97.94]
    pix_std = [1.38, 0.02, 0.05, 0.06]

    pro30_mean = [88.43, 91.39, 91.39, 90.95]
    pro30_std = [5.07, 0.18, 0.08, 0.22]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=200)
    x = np.arange(len(methods))
    colors = ["#6c757d", "#2b5c8f", "#3d9970", "#e07a5f"]

    panels = [
        (axes[0], "Image AUROC (%)", img_mean, img_std, (82, 98)),
        (axes[1], "Pixel AUROC (%)", pix_mean, pix_std, (94, 99.5)),
        (axes[2], "Pixel PRO@0.30 (%)", pro30_mean, pro30_std, (80, 95)),
    ]

    for ax, title, means, stds, ylim in panels:
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, width=0.58, alpha=0.92, edgecolor="#222222", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + s + (ylim[1] - ylim[0]) * 0.02,
                f"{m:.2f}±{s:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    plt.suptitle("Core-5 MVTec AD 3-Seed Verification (Seeds 42, 123, 777): Accuracy, Stability & Efficiency", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_path = fig_dir / "method_b_c1_3seed_comparison.png"
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
