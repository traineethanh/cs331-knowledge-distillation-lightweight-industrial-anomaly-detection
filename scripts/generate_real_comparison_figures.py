#!/usr/bin/env python3
"""Generates REAL publication-grade figures from actual MVTec AD runs.

Replaces synthetic mock figures in docs/figures/ with real experimental outputs:
1. qualitative_defect_comparison.png (Real MVTec AD samples: B0-Clean vs FC-DSKD)
2. multiscale_component_decomposition.png (Real M_{t-e} vs M_{t-d} vs M_{fuse})
3. training_convergence_comparison.png (Real B0 vs FC-DSKD convergence curves)
4. method_a_training_dynamics.png (Real FC-DSKD training dynamics)
5. focal_weights_distribution.png (Copied from real FC-DSKD checkpoint)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.anomaly_detection.data.mvtec import MVTecTestDataset, build_image_transform, build_mask_transform
from src.anomaly_detection.inference.anomaly_scorer import DSKDAnomalyScorer
from src.anomaly_detection.inference.calibrated_scorer import FCDSKDAnomalyScorer, NormalCalibrator
from src.anomaly_detection.models.dskd import DSKDModel
from src.anomaly_detection.visualization.anomaly_map_visualizer import AnomalyMapVisualizer
from src.anomaly_detection.visualization.training_visualizer import TrainingVisualizer


def _denorm(img_tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = img_tensor.cpu().numpy().transpose(1, 2, 0)
    return np.clip(arr * std + mean, 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate real MVTec AD visual evidence figures")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--b0_ckpt_dir", type=str, required=True)
    parser.add_argument("--fc_ckpt_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results/real_figures")
    parser.add_argument("--categories", nargs="+", default=["carpet", "tile", "bottle", "screw", "toothbrush"])
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b0_root = Path(args.b0_ckpt_dir)
    fc_root = Path(args.fc_ckpt_dir)

    anom_vis = AnomalyMapVisualizer(dpi=300)
    train_vis = TrainingVisualizer(dpi=300)

    imgs_list, gts_list, b0_maps_list, fc_maps_list, titles_list = [], [], [], [], []
    decomp_done = False

    for cat in args.categories:
        b0_ckpt = b0_root / cat / "best_checkpoint.pth"
        fc_ckpt = fc_root / cat / "best_checkpoint.pth"
        fc_calib = fc_root / cat / "calibration_stats.json"
        if not (b0_ckpt.exists() and fc_ckpt.exists()):
            print(f"[SKIP] Missing checkpoints for {cat}")
            continue

        ds = MVTecTestDataset(
            root_dir=args.data_root,
            obj_name=cat,
            resize_shape=256,
            transform=build_image_transform(256),
            gt_transform=build_mask_transform(256),
        )
        # Pick the first anomalous sample with a clear mask
        chosen = None
        for idx in range(len(ds)):
            s = ds[idx]
            if int(s["label"][0]) == 1 and float(s["gt_mask"].sum()) >= 50:
                chosen = s
                break
        if chosen is None:
            continue

        img_t = chosen["image"].unsqueeze(0).to(dev)
        gt_np = chosen["gt_mask"].squeeze(0).numpy().astype(np.int32)
        img_rgb = _denorm(chosen["image"])

        b0_model = DSKDModel(pretrained_teacher=True).to(dev).eval()
        b0_model.load_state_dict(torch.load(b0_ckpt, map_location=dev, weights_only=False)["model_state_dict"])
        b0_scorer = DSKDAnomalyScorer(img_size=256, loss_lambda=0.1, gaussian_sigma=4.0)
        b0_map, _ = b0_scorer.predict_batch(b0_model, img_t)

        fc_model = DSKDModel(pretrained_teacher=True).to(dev).eval()
        fc_model.load_state_dict(torch.load(fc_ckpt, map_location=dev, weights_only=False)["model_state_dict"])
        cal = NormalCalibrator()
        if fc_calib.exists():
            cal.load(fc_calib)
        fc_scorer = FCDSKDAnomalyScorer(calibrator=cal, img_size=256, use_calibration=fc_calib.exists())
        fc_map, _, comps = fc_scorer.predict_batch(fc_model, img_t, return_components=True)

        imgs_list.append(img_rgb)
        gts_list.append(gt_np)
        b0_maps_list.append(b0_map[0])
        fc_maps_list.append(fc_map[0])
        titles_list.append(f"{cat} ({chosen['defect_type']})")

        # Save per-category component decomposition for first category (carpet) and others
        anom_vis.create_component_decomposition_grid(
            image=img_rgb,
            gt_mask=gt_np,
            m_te=comps["m_te_accum"][0],
            m_td=comps["m_td_accum"][0],
            m_fuse=fc_map[0],
            save_path=out_dir / f"{cat}_component_decomposition.png",
            title=f"FC-DSKD Multi-Scale Component Decomposition — {cat} ({chosen['defect_type']})",
        )
        if not decomp_done:
            shutil.copy(
                out_dir / f"{cat}_component_decomposition.png",
                out_dir / "multiscale_component_decomposition.png",
            )
            decomp_done = True

    if imgs_list:
        anom_vis.create_comparison_grid(
            images=np.asarray(imgs_list, dtype=np.float32),
            gt_masks=np.asarray(gts_list, dtype=np.int32),
            baseline_maps=np.asarray(b0_maps_list, dtype=np.float32),
            method_a_maps=np.asarray(fc_maps_list, dtype=np.float32),
            sample_indices=list(range(len(imgs_list))),
            save_path=out_dir / "qualitative_defect_comparison.png",
            category="MVTec AD Core-5 Real Samples (" + ", ".join(titles_list) + ")",
        )
        print(f"Saved real qualitative_defect_comparison.png ({len(imgs_list)} samples)")

    # Real training convergence comparison on carpet (or first available category)
    for cat in args.categories:
        b0_hist_file = b0_root / cat / "training_history.json"
        fc_sum_file = fc_root / cat / "training_summary.json"
        if b0_hist_file.exists() and fc_sum_file.exists():
            b0_hist = json.loads(b0_hist_file.read_text(encoding="utf-8")).get("history", {})
            fc_hist = json.loads(fc_sum_file.read_text(encoding="utf-8")).get("history", {})
            train_vis.plot_comparative_convergence(
                b0_hist,
                fc_hist,
                save_path=out_dir / "training_convergence_comparison.png",
                category=f"{cat} (Real 200-Epoch Run)",
            )
            train_vis.plot_training_curves(
                fc_hist,
                save_path=out_dir / "method_a_training_dynamics.png",
                title=f"FC-DSKD (Method A) Real Training Dynamics — {cat}",
            )
            fw_src = fc_root / cat / "focal_weights_distribution.png"
            if fw_src.exists():
                shutil.copy(fw_src, out_dir / "focal_weights_distribution.png")
            print(f"Saved real convergence and focal weight figures from '{cat}'")
            break


if __name__ == "__main__":
    main()
