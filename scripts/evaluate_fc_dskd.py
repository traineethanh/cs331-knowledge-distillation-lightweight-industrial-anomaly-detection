#!/usr/bin/env python3
"""CLI Evaluation and Visual Artifacts Generator for FC-DSKD (Method A).

Computes:
- Image AUROC & Average Precision
- Pixel AUROC & Average Precision
- Pixel AUPRO @ max_fpr = 0.30 & 0.05
- Multi-component Qualitative Visualizations (Halo suppression & core filling)

Usage:
    python scripts/evaluate_fc_dskd.py --checkpoint checkpoints/method_a_fc_dskd/carpet/best_checkpoint.pth --category carpet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.anomaly_detection.data.mvtec import (
    MVTecTestDataset,
    build_image_transform,
    build_mask_transform,
)
from src.anomaly_detection.evaluation.metrics import compute_aupro, compute_auroc_and_ap
from src.anomaly_detection.inference.calibrated_scorer import (
    FCDSKDAnomalyScorer,
    NormalCalibrator,
)
from src.anomaly_detection.models.dskd import DSKDModel
from src.anomaly_detection.training.checkpoint import CheckpointManager
from src.anomaly_detection.utils.config import load_yaml_config
from src.anomaly_detection.visualization.anomaly_map_visualizer import AnomalyMapVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FC-DSKD (Method A) Model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pth)")
    parser.add_argument("--baseline_checkpoint", type=str, default=None, help="Path to baseline checkpoint for comparative visualization")
    parser.add_argument("--calibration_file", type=str, default=None, help="Path to calibration_stats.json")
    parser.add_argument("--config", type=str, default="configs/method_a_fc_dskd.yaml", help="Path to config")
    parser.add_argument("--category", type=str, default=None, help="MVTec category")
    parser.add_argument("--data_root", "--data_dir", type=str, default=None, help="Path to MVTec AD dataset directory")
    parser.add_argument("--batch_size", type=int, default=16, help="Evaluation batch size")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cuda' or 'cpu')")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save evaluation results and plots")
    parser.add_argument("--num_vis_samples", type=int, default=5, help="Number of qualitative samples to visualize")
    # Ablation inference overrides
    parser.add_argument("--omega_ctx", type=float, default=None, help="Override contextual patch weight omega_ctx")
    parser.add_argument("--alpha_weights", type=float, nargs=3, default=None, help="Override 3 depth fusion weights")
    parser.add_argument("--eta_concordance", type=float, default=None, help="Override concordance boost eta")
    parser.add_argument("--zeta_consistency", type=float, default=None, help="Override consistency weight zeta")
    parser.add_argument("--rho_tail", type=float, default=None, help="Override tail-fraction rho_tail (0.0 = max)")
    parser.add_argument("--no_calibration", action="store_true", default=False, help="Disable Z-score calibration")
    parser.add_argument(
        "--scorer_mode",
        type=str,
        default="fc",
        choices=["fc", "baseline"],
        help="Scorer mode: 'fc' (FCDSKDAnomalyScorer) or 'baseline' (DSKDAnomalyScorer M_{t-d} + max)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)

    category = args.category or config.get("dataset", {}).get("category", "carpet")
    data_root = args.data_root or config.get("dataset", {}).get("data_root", "/kaggle/input/mvtec-ad")
    img_size = config.get("dataset", {}).get("img_size", 256)

    # Scorer hyperparameters (with CLI ablation overrides)
    loss_lambda = config.get("loss", {}).get("lambda", 0.1)
    omega_ctx = args.omega_ctx if args.omega_ctx is not None else config.get("loss", {}).get("omega_ctx", 0.5)
    norm_variant = config.get("loss", {}).get("norm_variant", "N1")

    alpha_weights = tuple(args.alpha_weights) if args.alpha_weights is not None else tuple(config.get("inference", {}).get("alpha_weights", [0.4, 0.6, 0.8]))
    eta_concordance = args.eta_concordance if args.eta_concordance is not None else config.get("inference", {}).get("eta_concordance", 0.3)
    zeta_consistency = args.zeta_consistency if args.zeta_consistency is not None else config.get("inference", {}).get("zeta_consistency", 0.0)
    rho_tail = args.rho_tail if args.rho_tail is not None else config.get("inference", {}).get("rho_tail", 0.001)
    gaussian_sigma = config.get("inference", {}).get("gaussian_sigma", 4.0)
    use_calibration = (not args.no_calibration) and config.get("inference", {}).get("use_calibration", True)

    dfe_input_type = config.get("model", {}).get("dfe_input_type", "raw")
    detach_dfe_input = config.get("model", {}).get("detach_dfe_input", True)
    has_f3_conv = config.get("model", {}).get("has_f3_conv", True)
    upsample_mode = config.get("model", {}).get("upsample_mode", "bilinear")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output_dir or Path(args.checkpoint).parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"==================================================================")
    print(f"FC-DSKD (Method A) Evaluation Setup:")
    print(f"  Category:        {category}")
    print(f"  Data Root:       {data_root}")
    print(f"  Checkpoint:      {args.checkpoint}")
    print(f"  Device:          {device}")
    print(f"  Output Dir:      {output_dir}")
    print(f"==================================================================")

    # 1. Load Model
    model = DSKDModel(
        pretrained_teacher=True,
        has_f3_conv=has_f3_conv,
        dfe_input_type=dfe_input_type,
        detach_dfe_input=detach_dfe_input,
        upsample_mode=upsample_mode,
    ).to(device)

    chk_manager = CheckpointManager(output_dir)
    state = chk_manager.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # 2. Load Normal-Validation Calibration
    calibrator = NormalCalibrator()
    calib_file = args.calibration_file or (Path(args.checkpoint).parent / "calibration_stats.json")
    if Path(calib_file).exists():
        calibrator.load(calib_file)
        print(f"Loaded calibration statistics from: {calib_file}")
    else:
        print(f"[NOTE] Calibration file not found at '{calib_file}'. Using uncalibrated mode.")
        use_calibration = False

    # 3. Load Test Dataset
    img_transform = build_image_transform(resize_shape=img_size)
    mask_transform = build_mask_transform(resize_shape=img_size)

    if not os.path.exists(data_root) or not os.path.exists(os.path.join(data_root, category)):
        print(f"[WARNING] Dataset directory not found at '{data_root}'. Exiting.")
        return

    test_dataset = MVTecTestDataset(
        root_dir=data_root,
        obj_name=category,
        resize_shape=img_size,
        transform=img_transform,
        gt_transform=mask_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0,
    )

    print(f"Loaded test dataset: {len(test_dataset)} total images.")

    # 4. Instantiate Anomaly Scorer
    if args.scorer_mode == "baseline":
        from src.anomaly_detection.inference.anomaly_scorer import DSKDAnomalyScorer
        scorer = DSKDAnomalyScorer(
            img_size=img_size,
            loss_lambda=loss_lambda,
            gaussian_sigma=gaussian_sigma,
            norm_variant=norm_variant,
        )
    else:
        scorer = FCDSKDAnomalyScorer(
            calibrator=calibrator,
            img_size=img_size,
            loss_lambda=loss_lambda,
            omega_ctx=omega_ctx,
            alpha_weights=alpha_weights,
            eta_concordance=eta_concordance,
            zeta_consistency=zeta_consistency,
            rho_tail=rho_tail,
            gaussian_sigma=gaussian_sigma,
            norm_variant=norm_variant,
            use_calibration=use_calibration,
        )

    all_pred_maps = []
    all_pred_scores = []
    all_gt_masks = []
    all_gt_labels = []
    sample_raw_images = []

    print("Running calibrated inference across test set...")
    for batch_idx, batch in enumerate(tqdm(test_loader, desc="Inference")):
        if isinstance(batch, dict):
            images = batch["image"]
            masks = batch["gt_mask"]
            is_anomaly = batch["label"]
        else:
            images, masks, is_anomaly, _, _ = batch

        images = images.to(device)
        batch_maps, batch_scores = scorer.predict_batch(model, images)

        all_pred_maps.append(batch_maps)
        all_pred_scores.append(batch_scores)

        masks_np = masks.squeeze(1).cpu().numpy().astype(np.int32)
        all_gt_masks.append(masks_np)
        all_gt_labels.append(is_anomaly.cpu().numpy().astype(np.int32))

        if batch_idx == 0:
            sample_raw_images = images.cpu().numpy()

    pred_maps = np.concatenate(all_pred_maps, axis=0)
    pred_scores = np.concatenate(all_pred_scores, axis=0)
    gt_masks = np.concatenate(all_gt_masks, axis=0)
    gt_labels = np.concatenate(all_gt_labels, axis=0)

    # 5. Compute Quantitative Metrics
    metrics_dict = compute_auroc_and_ap(
        anomaly_maps=pred_maps,
        image_labels=gt_labels,
        gt_masks=gt_masks,
        image_scores=pred_scores,
    )
    img_auroc = metrics_dict["auroc_img"]
    img_ap    = metrics_dict["ap_img"]
    pix_auroc = metrics_dict["auroc_pix"]
    pix_ap    = metrics_dict["ap_pix"]
    aupro_30 = compute_aupro(pred_maps, gt_masks, max_fpr=0.30, num_thresholds=500)
    aupro_05 = compute_aupro(pred_maps, gt_masks, max_fpr=0.05, num_thresholds=500)

    results = {
        "category": category,
        "image_auroc": float(img_auroc),
        "image_ap": float(img_ap),
        "pixel_auroc": float(pix_auroc),
        "pixel_ap": float(pix_ap),
        "pixel_aupro_30": float(aupro_30),
        "pixel_aupro_05": float(aupro_05),
        "num_test_samples": int(len(gt_labels)),
        "num_anomalous_samples": int(np.sum(gt_labels)),
    }

    print("\n" + "=" * 60)
    print(f"FC-DSKD Evaluation Results ({category}):")
    print(f"  Image AUROC:   {img_auroc * 100:.2f}%")
    print(f"  Image AP:      {img_ap * 100:.2f}%")
    print(f"  Pixel AUROC:   {pix_auroc * 100:.2f}%")
    print(f"  Pixel AP:      {pix_ap * 100:.2f}%")
    print(f"  AUPRO @ 0.30:  {aupro_30 * 100:.2f}%")
    print(f"  AUPRO @ 0.05:  {aupro_05 * 100:.2f}%")
    print("=" * 60 + "\n")

    # Save metrics JSON & CSV
    json_path = output_dir / f"{category}_eval_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = output_dir / f"{category}_eval_metrics.csv"
    pd.DataFrame([results]).to_csv(csv_path, index=False)

    # 6. Qualitative Visual Evidence Generation
    visualizer = AnomalyMapVisualizer()

    # Pick defective samples for visualization
    anom_indices = np.where(gt_labels == 1)[0]
    if len(anom_indices) > 0:
        vis_indices = anom_indices[: min(len(anom_indices), args.num_vis_samples)]

        # If baseline checkpoint is provided, load baseline maps for side-by-side comparison
        baseline_maps = pred_maps  # Default fallback
        if args.baseline_checkpoint and os.path.exists(args.baseline_checkpoint):
            print("Loading baseline checkpoint for visual delta comparison...")
            base_model = DSKDModel(
                pretrained_teacher=True,
                has_f3_conv=has_f3_conv,
                dfe_input_type=dfe_input_type,
                detach_dfe_input=detach_dfe_input,
                upsample_mode=upsample_mode,
            ).to(device)
            base_state = torch.load(args.baseline_checkpoint, map_location=device, weights_only=False)
            base_model.load_state_dict(base_state["model_state_dict"])
            from src.anomaly_detection.inference.anomaly_scorer import DSKDAnomalyScorer
            base_scorer = DSKDAnomalyScorer(img_size=img_size, loss_lambda=loss_lambda)
            base_pred_maps = []
            for batch in test_loader:
                imgs = batch["image"] if isinstance(batch, dict) else batch[0]
                bm, _ = base_scorer.predict_batch(base_model, imgs.to(device))
                base_pred_maps.append(bm)
            baseline_maps = np.concatenate(base_pred_maps, axis=0)

        grid_path = output_dir / f"{category}_qualitative_comparison.png"
        # test_dataset[i] returns a Dict; extract image tensor and denormalize for visualization
        vis_images_np = []
        for i in vis_indices:
            sample = test_dataset[i]
            img_tensor = sample["image"] if isinstance(sample, dict) else sample[0]
            # Denormalize from ImageNet stats for display: (C, H, W) -> (H, W, C) in [0, 1]
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img_np = img_tensor.numpy().transpose(1, 2, 0)
            img_np = np.clip(img_np * std + mean, 0.0, 1.0)
            vis_images_np.append(img_np)
        vis_images_np = np.array(vis_images_np, dtype=np.float32)

        visualizer.create_comparison_grid(
            images=vis_images_np,
            gt_masks=gt_masks[vis_indices],
            baseline_maps=baseline_maps[vis_indices],
            method_a_maps=pred_maps[vis_indices],
            sample_indices=list(range(len(vis_indices))),
            save_path=grid_path,
            category=category,
        )
        print(f"Qualitative visualization grid saved to: {grid_path}")

    print("FC-DSKD evaluation and visualization pipeline completed successfully!")


if __name__ == "__main__":
    main()
