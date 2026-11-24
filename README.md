# CS331 — Knowledge Distillation-Based Lightweight Industrial Anomaly Detection

## Research Topic
Knowledge Distillation-Based Lightweight Industrial Anomaly Detection

## Research Objective
Establish a clean, reproducible research foundation to study and improve lightweight unsupervised anomaly detection and localization on industrial surfaces. Two students will independently investigate two complementary improvement methods (`PENDING`) based on the primary reference paper.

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
4. Methods (`PENDING`)
5. Experiments (`PENDING`)
6. Conclusion (`PENDING`)

## Current Project Status
- **Reference Baseline (`B0-Clean`):** Implemented (`src/anomaly_detection/models/dskd.py`, `losses/dskd_loss.py`, `inference/anomaly_scorer.py`, `training/trainer.py`). Verified exact cost: **`12.549M` total params (`9.766M` trainable), `13.787G` FlopCounter FLOPs (`6.893G` MACs)**. Clean Full-15 Kaggle re-run scheduled after audit fixes.
- **Improvement Method A (`FC-DSKD` — Student 1):** Implemented (`losses/fc_dskd_loss.py`, `inference/calibrated_scorer.py`, `training/fc_trainer.py`, `visualization/`), `+0.00M` extra learnable parameters. Initial Full-15 results archived; clean Mức 3 re-run (Full-15 + Core-5 Ablations `Cfg-0..7` + 3 seeds `42, 123, 777` + real visual heatmaps) queued on Kaggle GPU.
- **Improvement Method B (`Lite-DSKD` — Student 2):** `IN PROGRESS` (specification in `docs/research/method_b_proposal.md`; implementation and experiments owned by Student 2).
- **Combined Method (`C1: FC-Lite-DSKD`):** `PENDING` (awaits completion of Method B).
- **Unit & Regression Tests:** **24/24 unit tests + baseline sanity test PASS** (`python -m unittest discover -s tests -v`).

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
