#!/usr/bin/env python3
"""CLI Training Script for Method B: Lightweight Dual-Student Knowledge Distillation (Lite-DSKD).

Usage:
    python scripts/train_lite_dskd.py --config configs/method_b_lite_dskd.yaml --category carpet --epochs 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.anomaly_detection.data.mvtec import MVTecTrainDataset, build_image_transform
from src.anomaly_detection.losses.dskd_loss import DSKDLoss
from src.anomaly_detection.losses.fc_dskd_loss import FCDSKDLoss
from src.anomaly_detection.models.lite_dskd import LiteDSKDModel
from src.anomaly_detection.training.fc_trainer import FCDSKDTrainer
from src.anomaly_detection.training.trainer import DSKDTrainer
from src.anomaly_detection.utils.config import load_yaml_config
from src.anomaly_detection.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Lite-DSKD (Method B) Anomaly Detection Model")
    parser.add_argument("--config", type=str, default="configs/method_b_lite_dskd.yaml", help="Path to YAML config")
    parser.add_argument("--category", type=str, default=None, help="MVTec category (e.g., carpet, bottle)")
    parser.add_argument("--data_root", "--data_dir", type=str, default=None, help="Path to MVTec AD dataset directory")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--width_mult", type=float, default=None, help="Student width multiplier alpha in (0, 1]")
    parser.add_argument("--dfe_type", type=str, default=None, choices=["lite", "dense"], help="DFE type")
    parser.add_argument("--bottleneck_ratio", type=float, default=None, help="BDRF bottleneck ratio rho")
    parser.add_argument("--dfe_input_type", type=str, default=None, choices=["raw", "norm"], help="DFE input type")
    parser.add_argument("--detach_dfe_input", type=lambda x: str(x).lower() in ("true", "1"), default=None, help="Stop gradient to Se")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cuda' or 'cpu')")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save checkpoints and logs")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--use_fc_loss", action="store_true", help="Enable Method A FCDSKDLoss + calibration (C1)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)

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

    model_cfg = config.get("model", {})
    width_mult = args.width_mult if args.width_mult is not None else model_cfg.get("width_mult", 0.5)
    dfe_type = args.dfe_type or model_cfg.get("dfe_type", "lite")
    bottleneck_ratio = args.bottleneck_ratio if args.bottleneck_ratio is not None else model_cfg.get("bottleneck_ratio", 0.5)
    dfe_input_type = args.dfe_input_type or model_cfg.get("dfe_input_type", "raw")
    detach_dfe_input = args.detach_dfe_input if args.detach_dfe_input is not None else model_cfg.get("detach_dfe_input", True)
    has_f3_conv = model_cfg.get("has_f3_conv", True)
    upsample_mode = model_cfg.get("upsample_mode", "bilinear")

    loss_lambda = config.get("loss", {}).get("lambda", 0.1)
    norm_variant = config.get("loss", {}).get("norm_variant", "N1")

    base_checkpoint_dir = args.output_dir or config.get("training", {}).get("checkpoint_dir", "checkpoints/method_b_lite_dskd")
    checkpoint_dir = Path(base_checkpoint_dir) / category
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("==================================================================")
    print("Lite-DSKD (Method B) Training Setup:")
    print(f"  Category:        {category}")
    print(f"  Data Root:       {data_root}")
    print(f"  Device:          {device}")
    print(f"  Width Mult (a):  {width_mult}")
    print(f"  DFE Type:        {dfe_type} (rho={bottleneck_ratio})")
    print(f"  Epochs / BS:     {epochs} / {batch_size}")
    print(f"  Seed:            {seed}")
    print(f"  Checkpoint Dir:  {checkpoint_dir}")
    print("==================================================================")

    train_transform = build_image_transform(resize_shape=img_size)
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
    print(f"Dataset loaded: {len(train_dataset)} train samples, {len(val_dataset)} validation samples.")

    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers if device.type == "cuda" else 0,
            pin_memory=(device.type == "cuda"),
        )
        if len(val_dataset) > 0
        else None
    )

    model = LiteDSKDModel(
        pretrained_teacher=True,
        width_mult=width_mult,
        dfe_type=dfe_type,
        bottleneck_ratio=bottleneck_ratio,
        has_f3_conv=has_f3_conv,
        dfe_input_type=dfe_input_type,
        detach_dfe_input=detach_dfe_input,
        upsample_mode=upsample_mode,
    )

    if args.use_fc_loss:
        loss_fn = FCDSKDLoss(loss_lambda=loss_lambda)
        trainer = FCDSKDTrainer(
            model=model,
            loss_fn=loss_fn,
            learning_rate=learning_rate,
            betas=betas,
            weight_decay=weight_decay,
            device=device,
            checkpoint_dir=checkpoint_dir,
            clip_grad_norm=clip_grad_norm,
        )
    else:
        loss_fn = DSKDLoss(loss_lambda=loss_lambda, norm_variant=norm_variant)
        trainer = DSKDTrainer(
            model=model,
            loss_fn=loss_fn,
            learning_rate=learning_rate,
            betas=betas,
            weight_decay=weight_decay,
            device=device,
            checkpoint_dir=checkpoint_dir,
            clip_grad_norm=clip_grad_norm,
        )

    results = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        val_frequency=val_frequency,
    )

    history_file = checkpoint_dir / "training_history.json"
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Training completed successfully! Saved history to: {history_file}")


if __name__ == "__main__":
    main()
