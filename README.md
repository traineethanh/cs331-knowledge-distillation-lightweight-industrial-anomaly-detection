# CS331 — Knowledge Distillation-Based Lightweight Industrial Anomaly Detection

## Research Topic
Knowledge Distillation-Based Lightweight Industrial Anomaly Detection

## Research Objective
Establish a clean, reproducible research foundation to study and improve lightweight unsupervised anomaly detection and localization on industrial surfaces. Two students independently investigated two complementary improvement methods — **Method A (`FC-DSKD`)** and **Method B (`Lite-DSKD`)** — and their plug-and-play combination **`C1 (FC-Lite-DSKD)`** based on the primary reference paper.

## Reference Paper
- **Title:** Dual-Student Knowledge Distillation Networks for Unsupervised Anomaly Detection
- **arXiv:** `2402.00448v1`
- **Link:** https://arxiv.org/abs/2402.00448

## Dataset
- **MVTec AD** (15 industrial categories: 10 object categories, 5 texture categories; unsupervised one-class protocol using `train/good` only).

## Experiment Environment
- **Compute:** Kaggle GPU
- **Version Control:** GitHub

## Report Structure
1. Introduction
2. Dataset
3. Theoretical Background
4. Methods (`B0-Clean`, Method A `FC-DSKD`, Method B `Lite-DSKD`, & Combined `C1` Complete)
5. Experiments (Clean Full-15, T4 Profiling, 8/8 Ablation & 3-Seed `Mean ± Std` Complete)
6. Conclusion

## Current Project Status
- **Reference Baseline (`B0-Clean`):** Verified clean Full-15 MVTec AD (`seed=42`, `NEAREST` mask, 15/15 val-only checkpoint): **`96.15%` Image AUROC / `96.28%` Pixel AUROC / `89.35%` PRO@0.30 / `64.70%` PRO@0.05**. Core-5 3-seed (`42, 123, 777`): **`93.77±1.48%` Img / `97.04±1.38%` Pix / `88.43±5.07%` PRO@30**. Exact cost: **`12.549M` params (`9.766M` trainable), `13.787G` FLOPs (`6.893G` MACs), `11.90 ms` (`84.00 FPS`, `73.97 MB` VRAM)** on Tesla T4 (`bs=1`).
- **Improvement Method A (`FC-DSKD` — Student 1):** Verified clean Full-15 MVTec AD (`+0.00M` extra learnable parameters): **`97.38%` Image AUROC (`+1.23%`) / `96.82%` Pixel AUROC (`+0.54%`) / `90.49%` PRO@0.30 (`+1.14%`) / `66.44%` PRO@0.05 (`+1.74%`)**, with **`+10.43%` Texture PRO@0.05**, at **`12.53 ms` (`79.84 FPS`, `75.03 MB` VRAM)** on Tesla T4 (`bs=1`). Core-5 3-seed (`42, 123, 777`): **`95.09±0.33%` Img / `98.02±0.02%` Pix / `91.39±0.18%` PRO@30 / `64.57±0.86%` PRO@05** (up to **28–69× lower std**, **`+9.41%` Texture PRO@30** vs `B0-Clean`). Full 8/8 Core-5 Ablation (`Cfg-0..Cfg-7`) and 5/5 real MVTec AD figures in `docs/figures/` completed (70/70 clean training runs verified).
- **Improvement Method B (`Lite-DSKD` — Student 2):** Verified clean on Kaggle T4 GPU (`src/anomaly_detection/models/lite_dskd.py`). Standard `B3-0.50` reduces trainable parameters by **`-83.0%`** (`9.766M → 1.656M`), total parameters by **`-64.6%`** (`12.549M → 4.439M`), and FLOPs by **`-57.4%`** (`13.787G → 5.867G`), reaching **`172.5 FPS` (`5.80 ms`)** on T4 (`bs=1`) and **`15.88 FPS` (`62.97 ms`)** on CPU while achieving **`96.32%` Pixel AUROC / `90.08%` PRO@0.30** on Full-15 MVTec AD and **`91.39 ± 0.08%` PRO@0.30** (Core-5 3-seed).
- **Combined Method (`C1: FC-Lite-DSKD-0.50`):** Plug-and-play combination of Method B (`B3-0.50`, `1.656M` trainable params) + Method A (`FCDSKDLoss` & `FCDSKDAnomalyScorer`). Core-5 3-seed (`42, 123, 777`): **`94.64 ± 0.29%` Img AUROC** (`+5.09%` over standalone `B3-0.50`, **18.6× lower std**), **`97.94 ± 0.06%` Pix AUROC**, **`90.95 ± 0.22%` PRO@0.30**.
- **Unit & Regression Tests:** **30/30 unit tests PASS** (`python -m unittest discover -s tests -v`).

> **[IMPORTANT — Team Synchronization Note for Student 2]**  
> As of `2026-11-24`, `build_mask_transform()` in `src/anomaly_detection/data/mvtec.py` uses **`InterpolationMode.NEAREST`** (instead of default bilinear) for resizing binary ground-truth masks, and `DSKDTrainer` / `FCDSKDTrainer` select `best_checkpoint.pth` strictly on validation epochs. Please pull/merge these updates before running Method B experiments so all comparisons remain strictly Apple-to-Apple.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── mvtec_ad.yaml
│   ├── baseline_b0.yaml
│   └── method_a_fc_dskd.yaml
├── docs/
│   ├── CS331_RESEARCH_REPORT.md
│   ├── PROJECT_RESEARCH_AUDIT_4W1H.md
│   ├── team_collaboration_report.md
│   ├── report_outline.md
│   ├── research_plan.md
│   ├── experiment_protocol.md
│   └── research/
├── notebooks/
│   ├── kaggle_baseline.ipynb
│   ├── kaggle_method_a_fc_dskd.ipynb
│   └── kaggle_master_pipeline.ipynb
├── scripts/
│   ├── train.py / evaluate.py / run_all_baseline.py
│   ├── train_fc_dskd.py / evaluate_fc_dskd.py / run_all_fc_dskd.py
│   ├── profile_gpu.py / generate_real_comparison_figures.py
│   └── check_environment.py / validate_dataset.py
├── src/anomaly_detection/
│   ├── data/mvtec.py
│   ├── models/dskd.py
│   ├── losses/{dskd_loss.py, fc_dskd_loss.py}
│   ├── inference/{anomaly_scorer.py, calibrated_scorer.py}
│   ├── training/{checkpoint.py, trainer.py, fc_trainer.py}
│   ├── evaluation/metrics.py
│   ├── visualization/{training_visualizer.py, anomaly_map_visualizer.py}
│   └── utils/{config.py, profiling.py, seed.py}
├── tests/
│   ├── test_dataset.py
│   ├── test_metrics.py
│   ├── test_dskd_baseline.py
│   └── test_method_a.py
├── results/
└── archive/
```
