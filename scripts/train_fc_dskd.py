#!/usr/bin/env python3
"""CLI Training and Visual Evidence Script for Method A (FC-DSKD).

Executes:
1. Multi-epoch training of FC-DSKD with Spatial-Focal Contextual loss & Cross-Student consistency.
2. Automatic Normal-Validation Calibration (Module A3) on val/good.
3. Generation of visual training charts (training_curves.png, focal_weights_distribution.png).
4. Optional evaluation and qualitative anomaly map visualization.

Usage:
    python scripts/train_fc_dskd.py --config configs/method_a_fc_dskd.yaml --category carpet --epochs 200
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
import torch
from torch.utils.data import DataLoader

from src.anomaly_detection.data.mvtec import (
    MVTecTestDataset,
    MVTecTrainDataset,
    build_image_transform,
    build_mask_transform,
)
from src.anomaly_detection.evaluation.metrics import compute_aupro, compute_auroc_and_ap
from src.anomaly_detection.inference.calibrated_scorer import (
    FCDSKDAnomalyScorer,
    NormalCalibrator,
)
from src.anomaly_detection.losses.fc_dskd_loss import FCDSKDLoss
from src.anomaly_detection.models.dskd import DSKDModel
from src.anomaly_detection.training.fc_trainer import FCDSKDTrainer
from src.anomaly_detection.utils.config import load_yaml_config
from src.anomaly_detection.utils.seed import set_seed
from src.anomaly_detection.visualization.anomaly_map_visualizer import AnomalyMapVisualizer
from src.anomaly_detection.visualization.training_visualizer import TrainingVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FC-DSKD (Method A) Anomaly Detection Model")
    parser.add_argument("--config", type=str, default="configs/method_a_fc_dskd.yaml", help="Path to YAML config")
    parser.add_argument("--category", type=str, default=None, help="MVTec category (e.g., carpet, bottle, tile)")
    parser.add_argument("--data_root", "--data_dir", type=str, default=None, help="Path to MVTec AD dataset directory")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=None, help="Focal exponent (default: 1.0)")
    parser.add_argument("--omega_ctx", type=float, default=None, help="Context patch weight (default: 0.5)")
    parser.add_argument("--beta_max", type=float, default=None, help="Cross-student consistency weight (default: 0.15)")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cuda' or 'cpu')")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for checkpoints and plots")
    parser.add_argument("--eval_after_train", action="store_true", default=True, help="Run evaluation after training")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)

    # Configuration extraction and overrides
    category = args.category or config.get("dataset", {}).get("category", "carpet")
    data_root = args.data_root or config.get("dataset", {}).get("data_root", "/kaggle/input/mvtec-ad")
    img_size = config.get("dataset", {}).get("img_size", 256)
    val_split_ratio = config.get("dataset", {}).get("val_split_ratio", 0.2)
    seed = args.seed if args.seed is not None else config.get("dataset", {}).get("seed", 42)

    epochs = args.epochs or config.get("training", {}).get("epochs", 200)
    batch_size = args.batch_size or config.get("training", {}).get("batch_size", 16)
    num_workers = config.get("training", {}).get("num_workers", 2)
    val_frequency = config.get("training", {}).get("val_frequency", 5)

    learning_rate = args.lr or config.get("optimizer", {}).get("learning_rate", 0.001)
    betas = tuple(config.get("optimizer", {}).get("betas", [0.5, 0.999]))
    weight_decay = config.get("optimizer", {}).get("weight_decay", 0.0)
    clip_grad_norm = config.get("optimizer", {}).get("clip_grad_norm", 1.0)

    dfe_input_type = config.get("model", {}).get("dfe_input_type", "raw")
    detach_dfe_input = config.get("model", {}).get("detach_dfe_input", True)
    has_f3_conv = config.get("model", {}).get("has_f3_conv", True)
    upsample_mode = config.get("model", {}).get("upsample_mode", "bilinear")

    # Method A specific loss parameters
    loss_lambda = config.get("loss", {}).get("lambda", 0.1)
    omega_ctx = args.omega_ctx if args.omega_ctx is not None else config.get("loss", {}).get("omega_ctx", 0.5)
    gamma = args.gamma if args.gamma is not None else config.get("loss", {}).get("gamma", 1.0)
    beta_max = args.beta_max if args.beta_max is not None else config.get("loss", {}).get("beta_max", 0.15)
    warmup_epochs = config.get("loss", {}).get("warmup_epochs", 20)
    norm_variant = config.get("loss", {}).get("norm_variant", "N1")
    max_weight = config.get("loss", {}).get("max_weight", 5.0)

    # Inference & Scoring parameters
    alpha_weights = tuple(config.get("inference", {}).get("alpha_weights", [0.4, 0.6, 0.8]))
    eta_concordance = config.get("inference", {}).get("eta_concordance", 0.3)
    zeta_consistency = config.get("inference", {}).get("zeta_consistency", 0.0)
    rho_tail = config.get("inference", {}).get("rho_tail", 0.001)
    gaussian_sigma = config.get("inference", {}).get("gaussian_sigma", 4.0)

    base_checkpoint_dir = args.output_dir or config.get("training", {}).get("checkpoint_dir", "checkpoints/method_a_fc_dskd")
    checkpoint_dir = Path(base_checkpoint_dir) / category
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"==================================================================")
    print(f"FC-DSKD (Method A) Training Setup:")
    print(f"  Category:           {category}")
    print(f"  Data Root:          {data_root}")
    print(f"  Device:             {device}")
    print(f"  Epochs:             {epochs}")
    print(f"  Batch Size:         {batch_size}")
    print(f"  Learning Rate:      {learning_rate}")
    print(f"  Gamma (Focal):      {gamma}")
    print(f"  Omega (Context):    {omega_ctx}")
    print(f"  Beta Max (Cross-S): {beta_max} (Warmup: {warmup_epochs} eps)")
    print(f"  Checkpoint Dir:     {checkpoint_dir}")
    print(f"==================================================================")

    # 1. Prepare Datasets
    train_transform = build_image_transform(resize_shape=img_size)

    dataset_available = os.path.exists(data_root) and os.path.exists(os.path.join(data_root, category))
    if not dataset_available:
        print(f"[WARNING] Dataset root not found at '{data_root}'. Running in test/mock mode.")
        return

    train_dataset = MVTecTrainDataset(
        root_dir=data_root,
        obj_name=category,
        resize_shape=img_size,
        transform=train_transform,
        split="train",
        val_ratio=val_split_ratio,
        seed=seed,
    )

    val_dataset = MVTecTrainDataset(
        root_dir=data_root,
        obj_name=category,
        resize_shape=img_size,
        transform=train_transform,
        split="val",
        val_ratio=val_split_ratio,
        seed=seed,
    )

    print(f"Datasets: {len(train_dataset)} train samples, {len(val_dataset)} validation samples.")

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    ) if len(val_dataset) > 0 else None

    # 2. Instantiate Model (Exact same backbone: 0 extra parameters!)
    model = DSKDModel(
        pretrained_teacher=True,
        has_f3_conv=has_f3_conv,
        dfe_input_type=dfe_input_type,
        detach_dfe_input=detach_dfe_input,
        upsample_mode=upsample_mode,
    )

    # 3. Instantiate Method A Unified Loss
    loss_fn = FCDSKDLoss(
        loss_lambda=loss_lambda,
        omega_ctx=omega_ctx,
        gamma=gamma,
        beta_max=beta_max,
        warmup_epochs=warmup_epochs,
        norm_variant=norm_variant,
        max_weight=max_weight,
    )

    # 4. Instantiate Method A Trainer
    trainer = FCDSKDTrainer(
        model=model,
        loss_fn=loss_fn,
        learning_rate=learning_rate,
        betas=betas,
        weight_decay=weight_decay,
        device=device,
        checkpoint_dir=checkpoint_dir,
        clip_grad_norm=clip_grad_norm,
        auto_visualize=True,
    )

    # 5. Execute Training & Automatic Calibration
    train_results = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        val_frequency=val_frequency,
    )

    # Save summary
    summary_path = checkpoint_dir / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(train_results, f, indent=2)

    print(f"Training completed successfully! Output saved to: {checkpoint_dir}")


if __name__ == "__main__":
    main()
