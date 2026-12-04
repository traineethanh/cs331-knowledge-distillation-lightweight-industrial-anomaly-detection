#!/usr/bin/env python3
"""Generate Pareto Trade-off & Profiling Figures for Method B (Lite-DSKD)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ablation_dir = root / "results" / "method_b_ablation"
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    prof = json.loads((ablation_dir / "method_b_profiling.json").read_text(encoding="utf-8"))
    gpu = prof["gpu_bs1"]
    cpu = prof["cpu_bs1"]

    # Order of variants for bar/trade-off charts
    order = ["B0-Clean", "B1-LiteDFE", "B2-Slim0.50", "B3-0.75", "B3-0.50", "B3-0.25"]
    labels = ["B0-Clean", "B1\n(Lite-DFE)", "B2\n(Slim-0.50)", "B3-0.75\n(Lite-DSKD)", "B3-0.50\n(Lite-DSKD)", "B3-0.25\n(Lite-DSKD)"]

    trainable_m = [gpu[k]["trainable_params"] / 1e6 for k in order]
    flops_g = [gpu[k]["flops_g"] for k in order]
    gpu_fps = [gpu[k]["throughput_fps"] for k in order]
    cpu_fps = [cpu[k]["throughput_fps"] for k in order]

    # Core-5 metrics (B0-Clean from verified K1/K3 Core-5 report: 95.32 Img / 97.77 Pix / 91.11 PRO30)
    core5_map = {
        "B0-Clean": {"img": 95.32, "pix": 97.77, "pro30": 91.11},
    }
    tag_map = {
        "B1-LiteDFE": "b1_lite_dfe",
        "B2-Slim0.50": "b2_slim_050",
        "B3-0.75": "b3_lite_075",
        "B3-0.50": "b3_lite_050",
    }
    for k, tag in tag_map.items():
        s = json.loads((ablation_dir / tag / "summary_metrics.json").read_text(encoding="utf-8"))
        core5_map[k] = {
            "img": s["mean_image_auroc"],
            "pix": s["mean_pixel_auroc"],
            "pro30": s["mean_pixel_aupro_30"],
        }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=200)
    x = np.arange(len(order))

    # Panel 1: Trainable Params (M) & FLOPs (G)
    ax1 = axes[0]
    w = 0.36
    b1 = ax1.bar(x - w / 2, trainable_m, width=w, label="Trainable Params (M)", color="#2b5c8f")
    b2 = ax1.bar(x + w / 2, flops_g, width=w, label="FLOPs (G)", color="#e07a5f")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Count (M / G)")
    ax1.set_title("(a) Model Size & Compute Cost")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)

    # Panel 2: Throughput (FPS) on Tesla T4 & CPU
    ax2 = axes[1]
    b3 = ax2.bar(x - w / 2, gpu_fps, width=w, label="Tesla T4 GPU (FPS)", color="#3d9970")
    b4 = ax2.bar(x + w / 2, cpu_fps, width=w, label="CPU (FPS)", color="#8d99ae")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Throughput (FPS, bs=1)")
    ax2.set_title("(b) Inference Speedup (GPU & CPU)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)
    for bar in b3:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=7)
    for bar in b4:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7)

    # Panel 3: Pareto Trade-off (FLOPs vs Pixel PRO@0.30 & Pixel AUROC on Core-5)
    ax3 = axes[2]
    pareto_keys = ["B0-Clean", "B1-LiteDFE", "B2-Slim0.50", "B3-0.75", "B3-0.50"]
    p_flops = [gpu[k]["flops_g"] for k in pareto_keys]
    p_pro30 = [core5_map[k]["pro30"] for k in pareto_keys]
    p_pix = [core5_map[k]["pix"] for k in pareto_keys]

    ax3.scatter(p_flops, p_pro30, s=90, color="#d62828", label="Core-5 PRO@0.30 (%)", zorder=4)
    ax3.scatter(p_flops, p_pix, s=90, marker="^", color="#1d3557", label="Core-5 Pixel AUROC (%)", zorder=4)
    for k, fx, py, px in zip(pareto_keys, p_flops, p_pro30, p_pix):
        ax3.annotate(k, (fx, py), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.5)
        ax3.annotate(f"{px:.2f}%", (fx, px), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="#1d3557")

    ax3.set_xlabel("Inference FLOPs (G, 256x256)")
    ax3.set_ylabel("Localization Score (%)")
    ax3.set_title("(c) Pareto Efficiency vs. Localization")
    ax3.set_ylim(89.5, 99.5)
    ax3.invert_xaxis()
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    out_path = fig_dir / "method_b_pareto_efficiency.png"
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
