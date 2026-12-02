#!/usr/bin/env python3
"""Automated Sequential Multi-Class Training & Evaluation Pipeline for Method B (Lite-DSKD).

Usage:
    python scripts/run_all_lite_dskd.py --data_root /kaggle/input/mvtec-ad --categories core5 --width_mult 0.50 --dfe_type lite
    python scripts/run_all_lite_dskd.py --data_root /kaggle/input/mvtec-ad --categories all --width_mult 0.50 --dfe_type lite
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_all_baseline import (
    ALL_CATEGORIES,
    CORE5_CATEGORIES,
    OBJECT_CATEGORIES,
    PAPER_BENCHMARKS,
    TEXTURE_CATEGORIES,
    resolve_categories,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequential Multi-Class Runner for Lite-DSKD (Method B)")
    parser.add_argument("--config", type=str, default="configs/method_b_lite_dskd.yaml", help="Path to config YAML")
    parser.add_argument("--data_root", type=str, required=True, help="Path to MVTec AD dataset directory")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["core5"],
        help="Categories to run: 'all', 'core5', 'textures', 'objects', or explicit list",
    )
    parser.add_argument("--width_mult", type=float, default=0.50, help="Student width multiplier alpha")
    parser.add_argument("--dfe_type", type=str, default="lite", choices=["lite", "dense"], help="DFE type")
    parser.add_argument("--bottleneck_ratio", type=float, default=0.50, help="BDRF bottleneck ratio rho")
    parser.add_argument("--epochs", type=int, default=200, help="Epochs per category (default: 200)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device ('cuda' or 'cpu')")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/method_b_lite_dskd", help="Root checkpoint dir")
    parser.add_argument("--output_dir", type=str, default="results/method_b_lite_dskd", help="Root results dir")
    parser.add_argument("--skip_existing", action="store_true", default=True, help="Skip if eval JSON exists")
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false", help="Force retrain")
    parser.add_argument("--use_fc_loss", action="store_true", help="Enable C1 (FC-Lite-DSKD)")
    return parser.parse_args()


def aggregate_results(results_dir: Path, categories: List[str]) -> None:
    rows: List[Dict[str, Any]] = []
    for cat in categories:
        eval_json = results_dir / cat / f"{cat}_eval_metrics.json"
        if not eval_json.exists():
            continue
        with open(eval_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        paper = PAPER_BENCHMARKS.get(cat, {})
        rows.append(
            {
                "category": cat,
                "type": "Texture" if cat in TEXTURE_CATEGORIES else "Object",
                "image_auroc": data["image_auroc"] * 100.0,
                "image_ap": data["image_ap"] * 100.0,
                "pixel_auroc": data["pixel_auroc"] * 100.0,
                "pixel_ap": data["pixel_ap"] * 100.0,
                "pixel_aupro_30": data["pixel_aupro_30"] * 100.0,
                "pixel_aupro_05": data["pixel_aupro_05"] * 100.0,
                "paper_img_auroc": paper.get("paper_img_auroc"),
                "paper_pix_auroc": paper.get("paper_pix_auroc"),
                "paper_pro": paper.get("paper_pro"),
            }
        )

    if not rows:
        return

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "summary_metrics.csv", index=False)

    summary_payload = {
        "num_categories": len(df),
        "mean_image_auroc": float(df["image_auroc"].mean()),
        "mean_image_ap": float(df["image_ap"].mean()),
        "mean_pixel_auroc": float(df["pixel_auroc"].mean()),
        "mean_pixel_ap": float(df["pixel_ap"].mean()),
        "mean_pixel_aupro_30": float(df["pixel_aupro_30"].mean()),
        "mean_pixel_aupro_05": float(df["pixel_aupro_05"].mean()),
        "per_category": rows,
    }
    with open(results_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)


def main() -> None:
    args = parse_args()
    categories = resolve_categories(args.categories)
    ckpt_root = Path(args.checkpoint_dir)
    out_root = Path(args.output_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Running Lite-DSKD (width_mult={args.width_mult}, dfe={args.dfe_type}, seed={args.seed}) on {len(categories)} categories...")
    for idx, cat in enumerate(categories, start=1):
        eval_json = out_root / cat / f"{cat}_eval_metrics.json"
        if args.skip_existing and eval_json.exists():
            print(f"[{idx}/{len(categories)}] Skipping '{cat}' (already evaluated).")
            continue

        t0 = time.time()
        print(f"\n[{idx}/{len(categories)}] Training '{cat}'...")
        train_cmd = [
            sys.executable,
            "scripts/train_lite_dskd.py",
            "--config", args.config,
            "--category", cat,
            "--data_root", args.data_root,
            "--width_mult", str(args.width_mult),
            "--dfe_type", args.dfe_type,
            "--bottleneck_ratio", str(args.bottleneck_ratio),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--seed", str(args.seed),
            "--device", args.device,
            "--output_dir", str(ckpt_root),
        ]
        if args.use_fc_loss:
            train_cmd.append("--use_fc_loss")
        subprocess.run(train_cmd, check=True)

        best_ckpt = ckpt_root / cat / "best_checkpoint.pth"
        print(f"[{idx}/{len(categories)}] Evaluating '{cat}'...")
        eval_cmd = [
            sys.executable,
            "scripts/evaluate_lite_dskd.py",
            "--checkpoint", str(best_ckpt),
            "--config", args.config,
            "--category", cat,
            "--data_root", args.data_root,
            "--width_mult", str(args.width_mult),
            "--dfe_type", args.dfe_type,
            "--bottleneck_ratio", str(args.bottleneck_ratio),
            "--batch_size", str(args.batch_size),
            "--device", args.device,
            "--output_dir", str(out_root / cat),
        ]
        if args.use_fc_loss:
            eval_cmd.append("--use_fc_loss")
        subprocess.run(eval_cmd, check=True)
        print(f"[{idx}/{len(categories)}] Finished '{cat}' in {(time.time() - t0)/60.0:.2f} min.")
        aggregate_results(out_root, categories)

    aggregate_results(out_root, categories)
    print(f"\nAll done! Summary saved to: {out_root / 'summary_metrics.csv'}")


if __name__ == "__main__":
    main()
