#!/usr/bin/env python3
"""Automated Sequential Multi-Class Training & Evaluation Pipeline for FC-DSKD (Method A).

Runs Stage 1 (Core-5 Ablation) or Stage 2 (Full-15 Benchmark) for Method A.

Usage examples:
    # Stage 1: Core-5 Ablation (Cfg-7 = Full FC-DSKD)
    python scripts/run_all_fc_dskd.py --data_root /kaggle/input/mvtec-ad --categories core5

    # Stage 2: Full 15 categories
    python scripts/run_all_fc_dskd.py --data_root /kaggle/input/mvtec-ad --categories all

    # Single category test
    python scripts/run_all_fc_dskd.py --data_root /kaggle/input/mvtec-ad --categories carpet

    # With custom hyperparameters (ablation sub-configs)
    python scripts/run_all_fc_dskd.py --data_root /kaggle/input/mvtec-ad \\
        --categories core5 --gamma 0.0 --omega_ctx 0.0 --tag cfg0_baseline
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Paper reference results for comparison delta computation
PAPER_BENCHMARKS: Dict[str, Dict[str, float]] = {
    "carpet":     {"paper_img_auroc": 100.0, "paper_pix_auroc": 99.2, "paper_pro": 97.7},
    "grid":       {"paper_img_auroc": 100.0, "paper_pix_auroc": 99.4, "paper_pro": 97.7},
    "leather":    {"paper_img_auroc": 100.0, "paper_pix_auroc": 99.4, "paper_pro": 99.1},
    "tile":       {"paper_img_auroc": 98.4,  "paper_pix_auroc": 94.5, "paper_pro": 88.2},
    "wood":       {"paper_img_auroc": 99.6,  "paper_pix_auroc": 94.3, "paper_pro": 91.6},
    "bottle":     {"paper_img_auroc": 100.0, "paper_pix_auroc": 98.7, "paper_pro": 96.4},
    "cable":      {"paper_img_auroc": 99.2,  "paper_pix_auroc": 97.5, "paper_pro": 92.5},
    "capsule":    {"paper_img_auroc": 93.1,  "paper_pix_auroc": 98.7, "paper_pro": 94.4},
    "hazelnut":   {"paper_img_auroc": 100.0, "paper_pix_auroc": 98.8, "paper_pro": 94.6},
    "metal_nut":  {"paper_img_auroc": 99.7,  "paper_pix_auroc": 96.7, "paper_pro": 89.5},
    "pill":       {"paper_img_auroc": 96.2,  "paper_pix_auroc": 97.1, "paper_pro": 94.7},
    "screw":      {"paper_img_auroc": 97.1,  "paper_pix_auroc": 99.4, "paper_pro": 94.2},
    "toothbrush": {"paper_img_auroc": 98.9,  "paper_pix_auroc": 99.1, "paper_pro": 94.5},
    "transistor": {"paper_img_auroc": 97.5,  "paper_pix_auroc": 91.5, "paper_pro": 80.2},
    "zipper":     {"paper_img_auroc": 97.4,  "paper_pix_auroc": 97.5, "paper_pro": 93.5},
}

# Baseline B0-Clean results (from internal reproduction)
BASELINE_B0_RESULTS: Dict[str, Dict[str, float]] = {
    "carpet":     {"img_auroc": 88.64, "pix_auroc": 96.99, "pro_30": 88.61},
    "grid":       {"img_auroc": 99.75, "pix_auroc": 99.28, "pro_30": 97.47},
    "leather":    {"img_auroc": 78.53, "pix_auroc": 95.01, "pro_30": 82.22},
    "tile":       {"img_auroc": 89.11, "pix_auroc": 93.51, "pro_30": 77.69},
    "wood":       {"img_auroc": 99.56, "pix_auroc": 83.23, "pro_30": 62.91},
    "bottle":     {"img_auroc": 100.0, "pix_auroc": 98.73, "pro_30": 96.25},
    "cable":      {"img_auroc": 97.83, "pix_auroc": 96.07, "pro_30": 91.17},
    "capsule":    {"img_auroc": 89.75, "pix_auroc": 98.49, "pro_30": 94.04},
    "hazelnut":   {"img_auroc": 95.54, "pix_auroc": 98.52, "pro_30": 91.81},
    "metal_nut":  {"img_auroc": 99.07, "pix_auroc": 96.57, "pro_30": 93.25},
    "pill":       {"img_auroc": 95.94, "pix_auroc": 97.45, "pro_30": 94.82},
    "screw":      {"img_auroc": 88.56, "pix_auroc": 99.12, "pro_30": 95.19},
    "toothbrush": {"img_auroc": 93.89, "pix_auroc": 99.06, "pro_30": 92.40},
    "transistor": {"img_auroc": 86.92, "pix_auroc": 85.47, "pro_30": 75.00},
    "zipper":     {"img_auroc": 98.58, "pix_auroc": 98.78, "pro_30": 96.36},
}

TEXTURE_CATEGORIES = ["carpet", "grid", "leather", "tile", "wood"]
OBJECT_CATEGORIES = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
ALL_CATEGORIES = TEXTURE_CATEGORIES + OBJECT_CATEGORIES
CORE5_CATEGORIES = ["carpet", "tile", "bottle", "screw", "toothbrush"]  # 2 textures + 3 objects

# Kaggle 12h session safety cutoff
KAGGLE_TIMEOUT_SECONDS = 11.0 * 3600  # 11h (1h safety margin)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequential Multi-Class Runner for FC-DSKD (Method A)")
    parser.add_argument("--config", type=str, default="configs/method_a_fc_dskd.yaml")
    parser.add_argument("--data_root", type=str, required=True, help="Path to MVTec AD dataset")
    parser.add_argument(
        "--categories", nargs="+", default=["core5"],
        help="'all', 'core5', 'textures', 'objects', or specific category names",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/method_a_fc_dskd")
    parser.add_argument("--output_dir", type=str, default="results/method_a_fc_dskd")
    parser.add_argument("--skip_existing", action="store_true", default=True)
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false")
    # Method A ablation overrides (for Cfg-0 to Cfg-7)
    parser.add_argument("--gamma", type=float, default=None, help="Focal exponent override (0.0 for Cfg-0/1)")
    parser.add_argument("--omega_ctx", type=float, default=None, help="Context weight override")
    parser.add_argument("--beta_max", type=float, default=None, help="Beta_max override (0.0 to disable A2)")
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
        help="Evaluation scorer mode ('fc' for Module A3, 'baseline' for Cfg-0..Cfg-4)",
    )
    parser.add_argument("--tag", type=str, default=None,
                        help="Experiment tag appended to checkpoint_dir and output_dir (e.g. 'cfg0', 'cfg7')")
    return parser.parse_args()


def resolve_categories(raw: List[str]) -> List[str]:
    resolved: List[str] = []
    for item in raw:
        lower = item.lower()
        if lower == "all":
            for c in ALL_CATEGORIES:
                if c not in resolved:
                    resolved.append(c)
        elif lower == "core5":
            for c in CORE5_CATEGORIES:
                if c not in resolved:
                    resolved.append(c)
        elif lower == "textures":
            for c in TEXTURE_CATEGORIES:
                if c not in resolved:
                    resolved.append(c)
        elif lower == "objects":
            for c in OBJECT_CATEGORIES:
                if c not in resolved:
                    resolved.append(c)
        elif lower in ALL_CATEGORIES:
            if lower not in resolved:
                resolved.append(lower)
        else:
            print(f"[WARNING] Unrecognized category '{item}'. Skipping.")
    return resolved


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    headers = [str(c) for c in df.columns]
    rows = [[str(v) for v in row] for row in df.values]
    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    head = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    body = ["| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |" for r in rows]
    return "\n".join([head, sep] + body)


def update_summary_tables(output_dir: Path, categories: List[str]) -> pd.DataFrame:
    """Scans output_dir for category result JSONs and writes summary markdown + CSV."""
    records: List[Dict[str, Any]] = []
    for cat in categories:
        json_file = output_dir / cat / f"{cat}_eval_metrics.json"
        if not json_file.exists():
            json_file = output_dir / f"{cat}_eval_metrics.json"
        if not json_file.exists():
            continue
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            b0 = BASELINE_B0_RESULTS.get(cat, {})
            paper = PAPER_BENCHMARKS.get(cat, {})
            img = round(float(data.get("image_auroc", 0)) * 100, 2)
            pix = round(float(data.get("pixel_auroc", 0)) * 100, 2)
            pro = round(float(data.get("pixel_aupro_30", 0)) * 100, 2)
            pro05 = round(float(data.get("pixel_aupro_05", 0)) * 100, 2)
            records.append({
                "category": cat,
                "group": "Texture" if cat in TEXTURE_CATEGORIES else "Object",
                "img_auroc": img,
                "b0_img": b0.get("img_auroc", 0.0),
                "delta_img_vs_b0": round(img - b0.get("img_auroc", 0.0), 2),
                "pix_auroc": pix,
                "b0_pix": b0.get("pix_auroc", 0.0),
                "delta_pix_vs_b0": round(pix - b0.get("pix_auroc", 0.0), 2),
                "pro_30": pro,
                "b0_pro": b0.get("pro_30", 0.0),
                "delta_pro_vs_b0": round(pro - b0.get("pro_30", 0.0), 2),
                "pro_05": pro05,
                "num_test": data.get("num_test_samples", 0),
            })
        except Exception as e:
            print(f"[WARNING] Error reading {json_file}: {e}")

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "summary_metrics_fc.csv", index=False)

    tex_df = df[df["group"] == "Texture"]
    obj_df = df[df["group"] == "Object"]

    lines = [
        "# FC-DSKD (Method A) Benchmark Summary on MVTec AD",
        f"\n**Completed:** {len(df)} / {len(categories)} categories",
        "\n### Per-Category Results (FC-DSKD vs B0-Clean)\n",
        df_to_markdown(df),
        "\n### Group Means\n",
    ]
    means_rows = []
    for label, sub in [("Texture", tex_df), ("Object", obj_df), ("Overall", df)]:
        if len(sub) > 0:
            means_rows.append({
                "Group": f"{label} ({len(sub)})",
                "Img AUROC": f"{sub['img_auroc'].mean():.2f}%",
                "Δ Img vs B0": f"{sub['delta_img_vs_b0'].mean():+.2f}%",
                "Pix AUROC": f"{sub['pix_auroc'].mean():.2f}%",
                "Δ Pix vs B0": f"{sub['delta_pix_vs_b0'].mean():+.2f}%",
                "PRO@0.30": f"{sub['pro_30'].mean():.2f}%",
                "Δ PRO vs B0": f"{sub['delta_pro_vs_b0'].mean():+.2f}%",
            })
    lines.append(df_to_markdown(pd.DataFrame(means_rows)))
    (output_dir / "summary_table_fc.md").write_text("\n".join(lines), encoding="utf-8")
    return df


def main() -> None:
    args = parse_args()
    categories = resolve_categories(args.categories)

    if not categories:
        print("[ERROR] No valid categories selected. Exiting.")
        sys.exit(1)

    data_root = Path(args.data_root).resolve()
    if not data_root.exists():
        print(f"[ERROR] Data root not found: {data_root}")
        sys.exit(1)

    # Tag support for ablation experiments
    tag_suffix = f"_{args.tag}" if args.tag else ""
    ckpt_root = Path(args.checkpoint_dir + tag_suffix).resolve()
    out_root = Path(args.output_dir + tag_suffix).resolve()
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("FC-DSKD (Method A) Sequential Multi-Class Pipeline")
    print(f"  Target Categories ({len(categories)}): {categories}")
    print(f"  Data Root:     {data_root}")
    print(f"  Device:        {args.device}")
    print(f"  Epochs/Cat:    {args.epochs}")
    print(f"  Batch Size:    {args.batch_size}")
    print(f"  Skip Existing: {args.skip_existing}")
    print(f"  Tag:           {args.tag or '(none)'}")
    print(f"  Checkpoints:   {ckpt_root}")
    print(f"  Results:       {out_root}")
    if args.gamma is not None:
        print(f"  [OVERRIDE] gamma    = {args.gamma}")
    if args.omega_ctx is not None:
        print(f"  [OVERRIDE] omega_ctx = {args.omega_ctx}")
    if args.beta_max is not None:
        print(f"  [OVERRIDE] beta_max  = {args.beta_max}")
    print("=" * 75)

    pipeline_start = time.time()
    completed_cats = 0
    skipped_cats = 0
    failed_cats: List[Tuple[str, str]] = []

    for idx, category in enumerate(categories, 1):
        # Kaggle 12h watchdog
        elapsed = time.time() - pipeline_start
        if elapsed >= KAGGLE_TIMEOUT_SECONDS:
            print(f"\n[WATCHDOG] Elapsed {elapsed/3600:.2f}h >= {KAGGLE_TIMEOUT_SECONDS/3600:.1f}h limit.")
            print(f"[WATCHDOG] Stopping safely. Remaining: {categories[idx-1:]}")
            update_summary_tables(out_root, categories)
            break

        cat_start = time.time()
        cat_ckpt = ckpt_root / category
        cat_out = out_root / category
        cat_ckpt.mkdir(parents=True, exist_ok=True)
        cat_out.mkdir(parents=True, exist_ok=True)

        best_ckpt = cat_ckpt / "best_checkpoint.pth"
        eval_json = cat_out / f"{category}_eval_metrics.json"

        print(f"\n>>> [{idx}/{len(categories)}] Category: '{category.upper()}'")

        if args.skip_existing and eval_json.exists():
            print(f"    [SKIP] Existing results found: {eval_json}")
            skipped_cats += 1
            update_summary_tables(out_root, categories)
            continue

        # ── Step 1: Train ────────────────────────────────────────
        if not best_ckpt.exists():
            print(f"    [TRAIN] Starting FC-DSKD training for {args.epochs} epochs...")
            train_cmd = [
                sys.executable, "scripts/train_fc_dskd.py",
                "--config", args.config,
                "--category", category,
                "--data_root", str(data_root),
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--seed", str(args.seed),
                "--device", args.device,
                "--output_dir", str(ckpt_root),
            ]
            if args.gamma is not None:
                train_cmd += ["--gamma", str(args.gamma)]
            if args.omega_ctx is not None:
                train_cmd += ["--omega_ctx", str(args.omega_ctx)]
            if args.beta_max is not None:
                train_cmd += ["--beta_max", str(args.beta_max)]
            ret = subprocess.run(train_cmd)
            if ret.returncode != 0:
                print(f"    [ERROR] Training failed (exit code {ret.returncode})")
                failed_cats.append((category, "Train failed"))
                continue
        else:
            print(f"    [TRAIN SKIP] Checkpoint found: {best_ckpt}")

        # ── Step 2: Evaluate ─────────────────────────────────────
        print(f"    [EVAL] Evaluating on test set...")
        eval_cmd = [
            sys.executable, "scripts/evaluate_fc_dskd.py",
            "--checkpoint", str(best_ckpt),
            "--config", args.config,
            "--category", category,
            "--data_root", str(data_root),
            "--batch_size", str(args.batch_size),
            "--device", args.device,
            "--output_dir", str(cat_out),
            "--scorer_mode", args.scorer_mode,
        ]
        if args.omega_ctx is not None:
            eval_cmd += ["--omega_ctx", str(args.omega_ctx)]
        if args.alpha_weights is not None:
            eval_cmd += ["--alpha_weights"] + [str(a) for a in args.alpha_weights]
        if args.eta_concordance is not None:
            eval_cmd += ["--eta_concordance", str(args.eta_concordance)]
        if args.zeta_consistency is not None:
            eval_cmd += ["--zeta_consistency", str(args.zeta_consistency)]
        if args.rho_tail is not None:
            eval_cmd += ["--rho_tail", str(args.rho_tail)]
        if args.no_calibration:
            eval_cmd += ["--no_calibration"]
        # Pass baseline checkpoint if available for visual comparison
        base_ckpt_path = Path("checkpoints/baseline_b0") / category / "best_checkpoint.pth"
        if base_ckpt_path.exists():
            eval_cmd += ["--baseline_checkpoint", str(base_ckpt_path)]

        ret = subprocess.run(eval_cmd)
        if ret.returncode != 0:
            print(f"    [ERROR] Evaluation failed (exit code {ret.returncode})")
            failed_cats.append((category, "Eval failed"))
            continue

        cat_duration = time.time() - cat_start
        print(f"    [DONE] '{category}' completed in {cat_duration/60:.2f} min.")
        completed_cats += 1

        # ── Step 3: Update Summary ───────────────────────────────
        summary_df = update_summary_tables(out_root, categories)
        if not summary_df.empty:
            cat_row = summary_df[summary_df["category"] == category]
            if not cat_row.empty:
                r = cat_row.iloc[0]
                print(f"    [RESULT] ImgAUROC={r['img_auroc']:.2f}% (Δ{r['delta_img_vs_b0']:+.2f}%) | "
                      f"PixAUROC={r['pix_auroc']:.2f}% (Δ{r['delta_pix_vs_b0']:+.2f}%) | "
                      f"PRO@30={r['pro_30']:.2f}% (Δ{r['delta_pro_vs_b0']:+.2f}%)")

    # ── Final Report ─────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    print("\n" + "=" * 75)
    print("PIPELINE EXECUTION FINISHED")
    print(f"  Total Duration: {total_time/3600:.2f}h ({total_time/60:.2f}min)")
    print(f"  Completed:      {completed_cats}")
    print(f"  Skipped:        {skipped_cats}")
    print(f"  Failed:         {len(failed_cats)}")
    if failed_cats:
        print(f"  Failed details: {failed_cats}")
    print("=" * 75)

    final_df = update_summary_tables(out_root, categories)
    if not final_df.empty:
        md_path = out_root / "summary_table_fc.md"
        if md_path.exists():
            print("\n" + md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
