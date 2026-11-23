# CS331 Report Outline

**Topic:** Knowledge Distillation-Based Lightweight Industrial Anomaly Detection  
**Primary Reference Paper:** *Dual-Student Knowledge Distillation Networks for Unsupervised Anomaly Detection* (`arXiv:2402.00448v1`, https://arxiv.org/abs/2402.00448)  
**Dataset:** MVTec AD  
**Status:** `PENDING` (outline established; content to be populated after research methods and experiments are finalized)

---

## 1. Introduction
- Industrial surface anomaly detection problem statement (unsupervised one-class learning, image-level detection, pixel-level localization).
- Motivation for lightweight knowledge distillation models in resource-constrained industrial environments.
- Research objectives and contributions of the two-student team (`PENDING`).

## 2. Dataset
- MVTec AD benchmark overview (15 categories: 10 object categories and 5 texture categories).
- Data split and preprocessing protocol (normal-only `train/good`, deterministic 80/20 train/validation split, zero test-set leakage).
- Methodological rationale: Why reproduce and report `B0-Clean` baseline instead of relying solely on paper numbers (Apple-to-Apple comparison, code transparency, unbiased delta tracking).

## 3. Theoretical Background
- Unsupervised anomaly detection via Teacher–Student Knowledge Distillation.
- Primary reference architecture: *Dual-Student Knowledge Distillation Networks for Unsupervised Anomaly Detection* (`arXiv:2402.00448v1`).
- Evaluation metrics (Image/Pixel AUROC, AP, AUPRO@0.30, AUPRO@0.05) and efficiency metrics (parameters, FLOPs/MACs, latency).

## 4. Methods
- Baseline: Reference Dual-Student Knowledge Distillation architecture (`B0-Clean`).
- Improvement Method A (Student 1): `FC-DSKD` (Focal & Contextual Loss, Asymmetric Stop-Gradient Consistency, Val-Calibrated Synergistic Fusion).
- Improvement Method B (Student 2): `Lite-DSKD` (Lite-DFE, Channel Slimming $\alpha \in \{0.50, 0.75\}$ with Pointwise Projection Heads).
- Combined Method C1: `FC-Lite-DSKD` (Orthogonal integration of A + B).
- Theoretical justification for fixed anchor hyperparameters ($\alpha, \gamma, \beta, \eta, \rho_{\text{tail}}$) to prevent combinatorial explosion and hyperparameter overfitting.

## 5. Experiments
- Experiment environment: Kaggle GPU (Tesla T4) + GitHub version control.
- Two-Stage Experimental Strategy: Stage 1 (Core-5 Fast-Gating & Ablation Studies) and Stage 2 (Full-15 Benchmark).
- Baseline reproduction results on 15/15 categories vs. paper numbers.
- Improvement A, B, and C ablation studies and efficiency vs. accuracy Pareto analysis.

## 6. Conclusion
- Summary of findings: `PENDING`.
- Limitations and future work: `PENDING`.
