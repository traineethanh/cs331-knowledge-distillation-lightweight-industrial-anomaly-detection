#!/usr/bin/env python3
"""Profiles DSKDModel + Baseline B0 Scorer + Method A FC-DSKD Scorer on GPU/CPU.

Outputs exact parameter counts, FlopCounterMode FLOPs/MACs, forward latency,
end-to-end scoring latency (including Gaussian smoothing), FPS, and Peak VRAM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.anomaly_detection.inference.anomaly_scorer import DSKDAnomalyScorer
from src.anomaly_detection.inference.calibrated_scorer import (
    FCDSKDAnomalyScorer,
    NormalCalibrator,
)
from src.anomaly_detection.models.dskd import DSKDModel
from src.anomaly_detection.utils.profiling import profile_dskd_model


def _bench_fn(fn, device: torch.device, warmup: int = 10, iters: int = 50, batch_size: int = 1) -> dict:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ts = []
    for _ in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts.append((time.perf_counter() - t0) * 1000.0 / batch_size)
    arr = np.asarray(ts, dtype=np.float64)
    peak_vram = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "latency_ms_mean": round(float(arr.mean()), 3),
        "latency_ms_std": round(float(arr.std()), 3),
        "latency_ms_p95": round(float(np.percentile(arr, 95)), 3),
        "throughput_fps": round(float(1000.0 / max(arr.mean(), 1e-6)), 2),
        "peak_vram_mb": peak_vram,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile DSKD B0 and FC-DSKD efficiency")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output", type=str, default="results/gpu_profiling.json")
    args = parser.parse_args()

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = DSKDModel(
        pretrained_teacher=False,
        has_f3_conv=True,
        dfe_input_type="raw",
        detach_dfe_input=True,
        upsample_mode="bilinear",
    ).to(dev).eval()

    fwd_profile = profile_dskd_model(
        model,
        img_size=args.img_size,
        batch_size=1,
        warmup=args.warmup,
        iters=args.iters,
        device=dev,
    )

    x1 = torch.randn(1, 3, args.img_size, args.img_size, device=dev)
    x16 = torch.randn(16, 3, args.img_size, args.img_size, device=dev)

    scorer_b0 = DSKDAnomalyScorer(img_size=args.img_size, loss_lambda=0.1, gaussian_sigma=4.0)
    cal = NormalCalibrator()
    scorer_fc = FCDSKDAnomalyScorer(
        calibrator=cal,
        img_size=args.img_size,
        loss_lambda=0.1,
        omega_ctx=0.5,
        alpha_weights=(0.4, 0.6, 0.8),
        eta_concordance=0.3,
        zeta_consistency=0.0,
        rho_tail=0.001,
        gaussian_sigma=4.0,
        use_calibration=True,
    )

    report = {
        "model_forward_bs1": fwd_profile,
        "b0_end_to_end_bs1": _bench_fn(lambda: scorer_b0.predict_batch(model, x1), dev, args.warmup, args.iters, 1),
        "fc_end_to_end_bs1": _bench_fn(lambda: scorer_fc.predict_batch(model, x1), dev, args.warmup, args.iters, 1),
        "b0_end_to_end_bs16": _bench_fn(lambda: scorer_b0.predict_batch(model, x16), dev, max(3, args.warmup // 2), max(10, args.iters // 2), 16),
        "fc_end_to_end_bs16": _bench_fn(lambda: scorer_fc.predict_batch(model, x16), dev, max(3, args.warmup // 2), max(10, args.iters // 2), 16),
    }

    # Also measure Peak Training VRAM (batch_size=16) if CUDA is available
    if dev.type == "cuda":
        from src.anomaly_detection.losses.fc_dskd_loss import FCDSKDLoss

        model.train()
        model.teacher.eval()
        loss_fn = FCDSKDLoss().to(dev)
        opt_e = torch.optim.Adam(model.get_encoder_params(), lr=1e-3, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(model.get_decoder_system_params(), lr=1e-3, betas=(0.5, 0.999))
        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(3):
            opt_e.zero_grad()
            opt_d.zero_grad()
            ft, fe, fd = model(x16)
            ld = loss_fn(ft, fe, fd, epoch=25)
            ld["loss_e"].backward()
            ld["loss_d"].backward()
            opt_e.step()
            opt_d.step()
        torch.cuda.synchronize(dev)
        report["fc_train_bs16_peak_vram_mb"] = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved GPU/CPU profiling report to: {out_path}")


if __name__ == "__main__":
    main()
