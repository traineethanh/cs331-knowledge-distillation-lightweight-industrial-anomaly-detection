# Hướng Dẫn Chạy Thực Nghiệm Trên Kaggle

> **Đồ án CS331 — Method A: FC-DSKD (Focal-Contextual Dual-Student Knowledge Distillation)**  
> *Dành cho sinh viên trình bày kết quả trên Kaggle Notebook (GPU T4/P100)*

---

## 1. Yêu Cầu Môi Trường Kaggle

| Thành phần | Yêu cầu tối thiểu |
|------------|-------------------|
| GPU | T4 (16 GB VRAM) hoặc P100 |
| RAM | 16 GB (Kaggle default) |
| Thời gian session | Tối đa 12 giờ / lần chạy |
| Python | 3.10+ (Kaggle default) |
| PyTorch | 2.0+ (pre-installed on Kaggle) |

---

## 2. Upload Code Lên Kaggle

### Phương án 1: GitHub (Khuyến nghị)
```bash
# Trong Kaggle Notebook, cell đầu tiên:
!git clone https://github.com/<username>/CS331-Anomaly-Detection.git
%cd CS331-Anomaly-Detection/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection
```

### Phương án 2: Upload ZIP
1. Nén thư mục `cs331-knowledge-distillation-lightweight-industrial-anomaly-detection/` thành `.zip`
2. Upload lên Kaggle qua **Add Data → Upload**
3. Giải nén trong notebook:
```bash
!unzip /kaggle/input/<dataset-name>/code.zip -d /kaggle/working/
%cd /kaggle/working/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection
```

---

## 3. Mount Dataset MVTec AD

### Thêm Dataset Vào Notebook
1. Mở Kaggle Notebook → **Add Data** (góc phải)
2. Tìm: `MVTec Anomaly Detection` (dataset ID: `ipythonx/mvtec-ad` hoặc tương đương)
3. Mount → đường dẫn sẽ là `/kaggle/input/mvtec-ad`

### Kiểm Tra Dataset
```bash
!ls /kaggle/input/mvtec-ad
# Expected output: bottle  cable  capsule  carpet  grid  hazelnut
#                  leather  metal_nut  pill  screw  tile  toothbrush
#                  transistor  wood  zipper
```

---

## 4. Cài Đặt Dependencies

```bash
# Kaggle đã có: torch, torchvision, numpy, scipy, pandas, matplotlib, PIL, scikit-learn
# Chỉ cần đảm bảo tqdm và PyYAML:
!pip install tqdm pyyaml -q
```

---

## 5. Chạy Thực Nghiệm

### Stage 1 — Core-5 Ablation Study (Ưu tiên trước, ~4-5 giờ)

Chạy **Cfg-7 (Full FC-DSKD)** — cấu hình đầy đủ với tất cả components:
```bash
python scripts/run_all_fc_dskd.py \
    --data_root /kaggle/input/mvtec-ad \
    --categories core5 \
    --tag cfg7
```

Chạy **Cfg-0 (Baseline DSKD)** — không có FC-DSKD components, làm đường cơ sở:
```bash
python scripts/run_all_fc_dskd.py \
    --data_root /kaggle/input/mvtec-ad \
    --categories core5 \
    --gamma 0.0 \
    --omega_ctx 0.0 \
    --beta_max 0.0 \
    --tag cfg0_baseline
```

> **Lưu ý:** Core-5 categories: `carpet`, `tile`, `bottle`, `screw`, `toothbrush`

### Stage 2 — Full-15 Categories Evaluation (~9-10 giờ)
```bash
python scripts/run_all_fc_dskd.py \
    --data_root /kaggle/input/mvtec-ad \
    --categories all \
    --tag full15
```

> ⚠️ **Giới hạn 12h Kaggle:** Script có watchdog tự động dừng sau 11 giờ và lưu progress.  
> Nếu không hoàn thành, dùng `--skip_existing` ở lần chạy tiếp theo để bỏ qua categories đã xong.

### Skip Existing (Tiếp Tục Từ Điểm Dừng)
```bash
python scripts/run_all_fc_dskd.py \
    --data_root /kaggle/input/mvtec-ad \
    --categories all \
    --tag full15 \
    --skip_existing
```

---

## 6. Chạy Baseline Để So Sánh

```bash
python scripts/run_all_baseline.py \
    --data_root /kaggle/input/mvtec-ad \
    --categories all
```

---

## 7. Vị Trí Kết Quả

```
results/
├── method_a_fc_dskd_cfg7/
│   ├── summary_table_fc.md          ← Bảng tổng hợp 15 categories
│   ├── carpet/
│   │   ├── metrics.json             ← AUROC, AP, AUPRO
│   │   ├── training_dynamics.png    ← Loss curves
│   │   └── anomaly_maps/            ← Visualizations
│   ├── tile/
│   └── ...
└── method_a_fc_dskd_cfg0_baseline/
    └── summary_table_fc.md
```

### Đọc Kết Quả Nhanh
```bash
# Xem bảng tổng hợp
cat results/method_a_fc_dskd_cfg7/summary_table_fc.md

# Xem metrics của 1 category
python -c "
import json
with open('results/method_a_fc_dskd_cfg7/carpet/metrics.json') as f:
    m = json.load(f)
print(f'Image AUROC: {m[\"image_auroc\"]:.4f}')
print(f'Pixel AUROC: {m[\"pixel_auroc\"]:.4f}')
print(f'AUPRO:       {m[\"aupro\"]:.4f}')
"
```

---

## 8. Chạy Audit Trước Khi Submit

```bash
# Kiểm tra toàn bộ pipeline logic (không cần dữ liệu thật)
python scripts/kaggle_logic_audit.py

# Chạy unit tests
python -m unittest discover tests -v
```

Expected output:
```
ISSUES: 0, WARNINGS: 0
...
Ran 21 tests in ~13s
OK
```

---

## 9. Lưu Kết Quả Ra Kaggle Output

```bash
# Copy kết quả vào /kaggle/working để download
cp -r results/ /kaggle/working/results_method_a/
cp -r checkpoints/ /kaggle/working/checkpoints_method_a/

# Zip để download dễ hơn
!zip -r /kaggle/working/results_method_a.zip /kaggle/working/results_method_a/
```

---

## 10. Điền Kết Quả Vào Báo Cáo

Sau khi có kết quả, điền vào `docs/CS331_RESEARCH_REPORT.md`:

- **§5.4** (Table 5.4): 15 categories × FC-DSKD (image AUROC / pixel AUROC / AUPRO) + Δ vs B0
- **§5.5** (Table 5.5): 8 Configurations × Core-5 categories (ablation study)

Format bảng (ví dụ §5.4):
```markdown
| Category   | Image AUROC | Pixel AUROC | AUPRO | ΔAUROC vs B0 |
|------------|------------|------------|-------|--------------|
| Carpet     | 0.xxx      | 0.xxx      | 0.xxx | +x.x%        |
| ...        | ...        | ...        | ...   | ...          |
| **Mean**   | **0.xxx**  | **0.xxx**  | **0.xxx** | **+x.x%** |
```

---

## 11. Troubleshooting

| Lỗi | Nguyên nhân | Giải pháp |
|-----|------------|-----------|
| `CUDA out of memory` | Batch size quá lớn | Giảm `batch_size` trong config hoặc `--batch_size 4` |
| `No module named 'src'` | Chạy sai thư mục | `cd` vào thư mục chứa `src/` trước khi chạy |
| `Dataset not found` | Path sai | Kiểm tra `ls /kaggle/input/mvtec-ad` |
| Session timeout sau 11h | Giới hạn Kaggle | Dùng `--skip_existing` ở session tiếp theo |
| Kết quả NaN | Lỗi numerical | Kiểm tra `python scripts/kaggle_logic_audit.py` trước |

---

*Tạo ngày: 2026-11-18 | Phiên bản: 1.0*
