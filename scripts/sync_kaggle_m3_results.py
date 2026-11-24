#!/usr/bin/env python3
"""Downloads and verifies Mức 3 Kaggle GPU experiment outputs (Kernels 1-5).

Usage:
    # Check live status of all 5 Kaggle kernels
    python scripts/sync_kaggle_m3_results.py --status

    # Launch Wave 2 (K3 Ablation + K4 MultiSeed + K5 Real Visuals after K1 & K2 finish)
    python scripts/sync_kaggle_m3_results.py --launch-wave2

    # Download & extract all completed kernel outputs into results_m3_clean/
    python scripts/sync_kaggle_m3_results.py --download
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

KERNELS = {
    "k1_b0_full15": "trannthanhh/cs331-clean-b0-full15",
    "k2_fc_full15": "trannthanhh/cs331-clean-fc-full15",
    "k3_ablation_core5": "trannthanhh/cs331-ablation-core5",
    "k4_multiseed_core5": "trannthanhh/cs331-multiseed-core5",
    "k5_real_visuals": "trannthanhh/cs331-real-visuals",
}

CORE5 = ["carpet", "tile", "bottle", "screw", "toothbrush"]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, out


def check_status() -> dict[str, str]:
    statuses = {}
    for name, slug in KERNELS.items():
        rc, out = run_cmd(["kaggle", "kernels", "status", slug])
        statuses[name] = out if rc == 0 else f"NOT_PUSHED_OR_ERROR: {out}"
        print(f"  {name:20s} ({slug}): {statuses[name]}")
    return statuses


def launch_wave2(jobs_root: Path) -> None:
    """Launches Wave 2 GPU kernels (K3 Ablation + K4 MultiSeed, filling 2 Kaggle GPU slots)."""
    for folder in ["k3_ablation_core5", "k4_multiseed_core5"]:
        kdir = jobs_root / folder
        if not kdir.exists():
            print(f"[SKIP] Missing {kdir}")
            continue
        print(f"Pushing {folder} -> {KERNELS[folder]}...")
        rc, out = run_cmd(["kaggle", "kernels", "push", "-p", "."], cwd=kdir)
        print(f"  rc={rc}: {out}")


def launch_visuals(jobs_root: Path) -> None:
    """Launches K5 Real Visuals (~2 min GPU) after K1 & K2 finish and a GPU slot is free."""
    kdir = jobs_root / "k5_real_visuals"
    if not kdir.exists():
        print(f"[SKIP] Missing {kdir}")
        return
    print(f"Pushing k5_real_visuals -> {KERNELS['k5_real_visuals']}...")
    rc, out = run_cmd(["kaggle", "kernels", "push", "-p", "."], cwd=kdir)
    print(f"  rc={rc}: {out}")


def _download_kernel_result_zips(slug: str, dl_dir: Path, include_checkpoints: bool = False) -> list[Path]:
    """Selectively downloads only lightweight result .zip artifacts via Kaggle SDK (skips raw .pth files)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    api = KaggleApi()
    api.authenticate()
    owner, kernel_slug = slug.split("/", 1)

    downloaded: list[Path] = []
    page_token = None
    with api.build_kaggle_client() as kaggle:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name = owner
            req.kernel_slug = kernel_slug
            if page_token:
                req.page_token = page_token
            resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
            for item in getattr(resp, "files", []) or []:
                fname = getattr(item, "file_name", "")
                url = getattr(item, "url", "")
                if not fname or not url:
                    continue
                if not fname.endswith(".zip"):
                    continue
                if "checkpoints" in fname and not include_checkpoints:
                    print(f"  [SKIP WEIGHTS] {fname}")
                    continue
                target = dl_dir / Path(fname).name
                print(f"  [GET] {fname} -> {target.name}")
                urllib.request.urlretrieve(url, target)
                downloaded.append(target)
            page_token = getattr(resp, "next_page_token", None)
            if not page_token:
                break
    return downloaded


def download_and_summarize(out_root: Path, include_checkpoints: bool = False) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    for name, slug in KERNELS.items():
        rc, status_out = run_cmd(["kaggle", "kernels", "status", slug])
        if "COMPLETE" not in status_out.upper():
            print(f"[WAIT] {name} is not complete yet: {status_out}")
            continue
        dl_dir = out_root / "raw_zips" / name
        dl_dir.mkdir(parents=True, exist_ok=True)
        print(f"[DOWNLOAD] Pulling result zips of {slug} -> {dl_dir}")
        zips = _download_kernel_result_zips(slug, dl_dir, include_checkpoints=include_checkpoints)
        for zf_path in zips:
            if "checkpoints" in zf_path.name:
                print(f"  [KEEP ZIP] Skipping extraction of heavy weights zip: {zf_path.name}")
                continue
            extract_target = out_root / "extracted" / name
            extract_target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(extract_target)
            print(f"  [EXTRACTED] {zf_path.name} -> {extract_target}")

    # Compute 3-seed summary if K1, K2, K4 are present
    k1_res = out_root / "extracted" / "k1_b0_full15" / "results" / "baseline_b0_clean"
    k2_res = out_root / "extracted" / "k2_fc_full15" / "results" / "method_a_fc_dskd_cfg7_clean"
    k4_res = out_root / "extracted" / "k4_multiseed_core5" / "results"

    if k1_res.exists() and k2_res.exists() and k4_res.exists():
        print("\n=== 3-SEED CORE-5 STATISTICAL SUMMARY (Seeds 42, 123, 777) ===")
        for label, dirs in [
            ("B0-Clean", [k1_res, k4_res / "b0_clean_seed123", k4_res / "b0_clean_seed777"]),
            ("FC-DSKD", [k2_res, k4_res / "method_a_fc_dskd_cfg7_seed123", k4_res / "method_a_fc_dskd_cfg7_seed777"]),
        ]:
            seed_means = {m: [] for m in ["image_auroc", "pixel_auroc", "pixel_aupro_30", "pixel_aupro_05"]}
            for d in dirs:
                vals = {m: [] for m in seed_means}
                for c in CORE5:
                    jf = d / c / f"{c}_eval_metrics.json"
                    if jf.exists():
                        data = json.loads(jf.read_text(encoding="utf-8"))
                        for m in seed_means:
                            vals[m].append(float(data[m]) * 100.0)
                if len(vals["image_auroc"]) == len(CORE5):
                    for m in seed_means:
                        seed_means[m].append(float(np.mean(vals[m])))
            print(f"  {label}:")
            for m, arr in seed_means.items():
                if arr:
                    print(f"    {m:16s}: {np.mean(arr):.2f}% ± {np.std(arr, ddof=1 if len(arr) > 1 else 0):.2f}% (n_seeds={len(arr)}: {[round(x,2) for x in arr]})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage & verify Mức 3 Kaggle runs")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--launch-wave2", action="store_true")
    parser.add_argument("--launch-visuals", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--include-checkpoints", action="store_true")
    parser.add_argument("--jobs-root", type=str, default="../kaggle_jobs")
    parser.add_argument("--out-root", type=str, default="../kaggle_m3_outputs")
    args = parser.parse_args()

    if args.status or not (args.launch_wave2 or args.launch_visuals or args.download):
        check_status()
    if args.launch_wave2:
        launch_wave2(Path(args.jobs_root).resolve())
    if args.launch_visuals:
        launch_visuals(Path(args.jobs_root).resolve())
    if args.download:
        download_and_summarize(Path(args.out_root).resolve(), include_checkpoints=args.include_checkpoints)


if __name__ == "__main__":
    main()
