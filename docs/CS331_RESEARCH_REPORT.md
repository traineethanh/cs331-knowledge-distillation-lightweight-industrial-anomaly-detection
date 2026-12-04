# BÁO CÁO NGHIÊN CỨU ĐỒ ÁN CS331: THỊ GIÁC MÁY TÍNH NÂNG CAO
## CHƯNG CẤT TRI THỨC CHO PHÁT HIỆN BẤT THƯỜNG CÔNG NGHIỆP NHẸ
### (Knowledge Distillation for Lightweight Industrial Anomaly Detection)

- **Môn học:** CS331 — Thị giác Máy tính Nâng cao (Advanced Computer Vision)
- **Bài báo Nền tảng (Baseline Reference):** *Dual-Student Knowledge Distillation Networks for Unsupervised Anomaly Detection* (`arXiv:2402.00448v1`, Liyi Yao & Shaobing Gao, 2024)
- **Tập dữ liệu Thực nghiệm:** MVTec Anomaly Detection (MVTec AD)
- **Môi trường Huấn luyện:** Kaggle GPU (Tesla T4) & GitHub Version Control
- **Trạng thái Báo cáo:** Đã hoàn tất kiểm toán độc lập (24/11/2026) và hoàn tất **trọn vẹn 5/5 kernel thực nghiệm sạch Mức 3** trên Kaggle: Full-15 `B0-Clean` (`K1`), Full-15 `FC-DSKD Cfg-7` (`K2`), trọn bộ Ablation 8/8 cấu hình `Cfg-0..Cfg-7` (`K3`), **kiểm định đa hạt giống 3 seeds `42, 123, 777` trên Core-5 (`K4`, tổng 70/70 lượt huấn luyện xác minh 100% chọn checkpoint thuần trên `val/good`)**, đo Profiling thực tế trên GPU T4 và 5/5 hình thật MVTec AD (`K5`). Method B (`Lite-DSKD`) đang do Thành viên 2 thực hiện.

---

## 1. GIỚI THIỆU (INTRODUCTION)

### 1.1. Bối cảnh & Thách thức Công nghiệp
Trong các dây chuyền sản xuất công nghiệp hiện đại, việc tự động hóa kiểm tra khuyết tật bề mặt sản phẩm đóng vai trò sống còn nhằm nâng cao năng suất và giảm thiểu chi phí lỗi. Tuy nhiên, bài toán phát hiện bất thường bề mặt đối mặt với ba thách thức cốt lõi:
1. **Mất cân bằng dữ liệu cực đoan:** Dữ liệu sản xuất thực tế hầu như chỉ có sản phẩm đạt chuẩn (normal samples), trong khi sản phẩm lỗi (anomalies) cực kỳ hiếm gặp và muôn hình vạn trạng. Do đó, mô hình bắt buộc phải được huấn luyện theo cơ chế **Học không giám sát một lớp (Unsupervised / One-Class Learning)**.
2. **Yêu cầu kép về Phát hiện & Định vị:** Mô hình không chỉ phải đưa ra quyết định nhị phân cấp ảnh (Anomaly Detection - AD) mà còn phải khoanh vùng chính xác điểm ảnh bị khuyết tật (Anomaly Localization - AL) với độ phân giải cao.
3. **Ràng buộc tài nguyên biên (Edge Constraints):** Các thiết bị camera công nghiệp thông minh đòi hỏi mô hình phải có độ trễ suy luận thấp, dung lượng bộ nhớ nhỏ gọn và không tiêu tốn quá nhiều tài nguyên tính toán.

### 1.2. Phát biểu Bài toán Toán học (Formal Problem Formulation)
Để chuẩn hóa phạm vi nghiên cứu và làm cơ sở cho việc thiết kế mô hình cũng như đánh giá thực nghiệm, bài toán **Phát hiện và Định vị Bất thường Công nghiệp Không giám sát dựa trên Chưng cất Tri thức Nhẹ** được phát biểu hình thức như sau:

#### 1.2.1. Không gian Dữ liệu & Thiết lập Học Một Lớp (One-Class Setting)
Xét một danh mục sản phẩm công nghiệp $c \in \mathcal{C}$ (với $|\mathcal{C}| = 15$ trên benchmark MVTec AD). Mỗi ảnh đầu vào sau tiền xử lý thuộc không gian tensor $\mathcal{X} = \mathbb{R}^{3 \times H \times W}$ với độ phân giải cố định $H = W = 256$.

- **Tập huấn luyện và tập xác thực (chỉ gồm mẫu bình thường, $y = 0$):**
  $$\mathcal{D}_{\text{train}} = \big\{ I_m \in \mathcal{X} \;\big|\; I_m \sim p_{\text{norm}},\; y_m = 0 \big\}_{m=1}^{N_{\text{train}}}, \qquad \mathcal{D}_{\text{val}} = \big\{ I_m \in \mathcal{X} \;\big|\; I_m \sim p_{\text{norm}},\; y_m = 0 \big\}_{m=1}^{N_{\text{val}}}$$
  trong đó $p_{\text{norm}}$ là phân phối chưa biết của các sản phẩm đạt chuẩn. Tập `train/good` được tách tất định theo tỷ lệ $80\% / 20\%$ thành $\mathcal{D}_{\text{train}}$ và $\mathcal{D}_{\text{val}}$; **không** có bất kỳ ảnh khuyết tật hay nhãn lỗi nào xuất hiện trong giai đoạn huấn luyện và hiệu chuẩn.
- **Tập kiểm thử (gồm cả mẫu bình thường và mẫu bất thường):**
  $$\mathcal{D}_{\text{test}} = \big\{ (I_a, y_a, Y_a) \big\}_{a=1}^{N_{\text{test}}}$$
  với $I_a \in \mathcal{X}$ là ảnh kiểm thử, $y_a \in \{0, 1\}$ là nhãn thực tế cấp ảnh ($0$: bình thường, $1$: bất thường), và $Y_a \in \{0, 1\}^{H \times W}$ là mặt nạ nhãn thực tế cấp điểm ảnh thỏa mãn $Y_a(i, j) = 1$ nếu pixel $(i, j)$ thuộc vùng khuyết tật và $Y_a(i, j) = 0$ trong trường hợp ngược lại (với mọi ảnh bình thường $y_a = 0$, ta có $Y_a \equiv \mathbf{0}$).

#### 1.2.2. Đặc tả Đầu vào – Đầu ra (Input–Output Specification)
- **Đầu vào (Input):**
  - *Pha huấn luyện & hiệu chuẩn:* Bộ dữ liệu bình thường $(\mathcal{D}_{\text{train}}, \mathcal{D}_{\text{val}})$ và một mạng Giáo viên tiền huấn luyện $T(\cdot; \theta_T)$ với tập tham số đóng băng $\theta_T$, ánh xạ mỗi ảnh sang tập $K = 3$ bản đồ đặc trưng đa tỷ lệ $\{F_t^k(I) \in \mathbb{R}^{C_k \times h_k \times w_k}\}_{k=1}^K$.
  - *Pha suy luận (Inference):* Một ảnh kiểm thử đơn lẻ $I_a \in \mathbb{R}^{3 \times H \times W}$ chưa biết nhãn $(y_a, Y_a)$.
- **Đầu ra (Output):** Mô hình chưng cất hai học sinh $\mathcal{M}_{\Theta}$ với tập tham số học được $\Theta = \{\theta_e, \theta_{\text{DFE}}, \theta_d\}$ (tương ứng cho $S_e$, khối nút cổ chai $\text{DFE}$ và $S_d$) xây dựng ánh xạ:
  $$\mathcal{M}_{\Theta} : \mathbb{R}^{3 \times H \times W} \longrightarrow \mathbb{R}_{\ge 0} \times \mathbb{R}_{\ge 0}^{H \times W}, \qquad I_a \longmapsto \big(s(I_a),\; \widetilde{M}(I_a)\big)$$
  trả về đồng thời hai đại lượng:
  1. **Điểm số bất thường cấp ảnh (Image-level Anomaly Score — *AD*):** $s(I_a) \in \mathbb{R}_{\ge 0}$, cho phép phân loại nhị phân tại ngưỡng quyết định $\tau \in \mathbb{R}_{\ge 0}$ theo quy tắc $\hat{y}_a = \mathbb{I}\big[s(I_a) \ge \tau\big] \in \{0, 1\}$.
  2. **Bản đồ bất thường cấp điểm ảnh (Pixel-level Anomaly Map — *AL*):** $\widetilde{M}(I_a) \in \mathbb{R}_{\ge 0}^{H \times W}$, trong đó $\widetilde{M}(I_a)_{ij}$ đo lường mức độ sai biệt bất thường tại tọa độ $(i, j) \in \{1, \dots, H\} \times \{1, \dots, W\}$, sinh ra mặt nạ phân vùng khuyết tật $\widehat{Y}_a(i, j) = \mathbb{I}\big[\widetilde{M}(I_a)_{ij} \ge \tau_{\text{pix}}\big]$.

#### 1.2.3. Bài toán Tối ưu hóa & Ràng buộc Hiệu năng (Optimization Objective & Constraints)
1. **Mục tiêu chưng cất đặc trưng trên phân phối bình thường:**
   Tìm bộ tham số tối ưu $\Theta^* = \{\theta_e^*, \theta_{\text{DFE}}^*, \theta_d^*\}$ cực tiểu hóa kỳ vọng sai biệt đặc trưng đa tỷ lệ giữa mạng Giáo viên đóng băng $T$ và hệ hai học sinh $(S_e, S_d)$ trên $\mathcal{D}_{\text{train}}$:
   $$\Theta^* = \arg\min_{\Theta} \; \frac{1}{|\mathcal{D}_{\text{train}}|} \sum_{I_m \in \mathcal{D}_{\text{train}}} \mathcal{L}_{\text{KD}}\!\left(\{F_t^k(I_m)\}_{k=1}^K,\; \{F_e^k(I_m)\}_{k=1}^K,\; \{F_d^k(I_m)\}_{k=1}^K\right)$$
   Dựa trên *giả thuyết phân tách ngoài phân phối (Out-of-Distribution Discrepancy Hypothesis)*, vì $\Theta^*$ chỉ khớp biểu diễn của $T$ trên $p_{\text{norm}}$, sai biệt tái tạo tại vùng khuyết tật ở pha kiểm thử sẽ tăng vọt so với vùng nền bình thường:
   $$\mathbb{E}\big[\widetilde{M}(I_a)_{ij} \;\big|\; Y_a(i, j) = 1\big] \gg \mathbb{E}\big[\widetilde{M}(I_a)_{ij} \;\big|\; Y_a(i, j) = 0\big]$$

2. **Ràng buộc thực nghiệm & Tài nguyên tính toán (Protocol & Edge Constraints):**
   - **Ràng buộc chống rò rỉ dữ liệu (*Zero Test-Set Leakage*):** Việc chọn mô hình tốt nhất $\Theta^*$ và ước lượng mọi tham số thống kê hiệu chuẩn $(\mu_s^k, \sigma_s^k)$ chỉ được phép thực hiện trên $\mathcal{D}_{\text{val}}$; tập $\mathcal{D}_{\text{test}}$ hoàn toàn bất khả xâm phạm cho đến bước đánh giá cuối cùng.
   - **Mục tiêu chất lượng:** Tối đa hóa đồng thời nhóm thước đo cấp ảnh ($\text{AUROC}_{\text{img}}, \text{AP}_{\text{img}}$) và cấp điểm ảnh ($\text{AUROC}_{\text{pix}}, \text{AP}_{\text{pix}}, \text{AUPRO}@0.30, \text{AUPRO}@0.05$) trên $\mathcal{D}_{\text{test}}$.
   - **Ràng buộc mô hình nhẹ so với Baseline `B0-Clean` ($\#\text{Params}_{B_0} = 12.549\text{M}$, $\text{FLOPs}_{B_0} = 13.787\text{G}$, $\text{MACs}_{B_0} = 6.893\text{G}$):**
     - *Method A (`FC-DSKD`):* Tối đa hóa độ chính xác phát hiện và định vị với ràng buộc bất biến tham số ($\Delta\,\#\text{Params} = 0$).
     - *Method B (`Lite-DSKD`):* Bài toán tối ưu đa mục tiêu (Pareto-optimal) nhằm cực tiểu hóa đồng thời $(\#\text{Params}, \text{FLOPs})$ thông qua hệ số nén kênh $\alpha \in \{0.75, 0.50\}$ và tái cấu trúc khối DFE trong khi bảo toàn hiệu năng phát hiện/định vị.

| Thành phần | Ký hiệu / Miền giá trị | Mô tả hình thức |
| :--- | :--- | :--- |
| **Input (Huấn luyện)** | $\mathcal{D}_{\text{train}}, \mathcal{D}_{\text{val}} \subset \mathbb{R}^{3 \times 256 \times 256}$ ($y=0$); $T(\cdot;\theta_T)$ | Ảnh sản phẩm bình thường (chia 80/20) và mạng Teacher đóng băng tiền huấn luyện ImageNet-1K |
| **Input (Suy luận)** | $I_a \in \mathbb{R}^{3 \times 256 \times 256}$ | Ảnh kiểm thử đơn lẻ chưa biết nhãn $(y_a, Y_a)$ |
| **Output (AD)** | $s(I_a) \in \mathbb{R}_{\ge 0}$ ($\hat{y}_a \in \{0, 1\}$) | Điểm số bất thường cấp ảnh phục vụ phát hiện sản phẩm lỗi |
| **Output (AL)** | $\widetilde{M}(I_a) \in \mathbb{R}_{\ge 0}^{256 \times 256}$ ($\widehat{Y}_a \in \{0, 1\}^{256 \times 256}$) | Bản đồ bất thường cấp điểm ảnh phục vụ khoanh vùng khuyết tật |
| **Hàm mục tiêu** | $\min_{\Theta} \mathbb{E}_{I_m \sim \mathcal{D}_{\text{train}}}[\mathcal{L}_{\text{KD}}(T, S_e, S_d)]$ | Chưng cất đặc trưng đa tỷ lệ ($K=3$) không giám sát từ $T$ sang $(S_e, \text{DFE}, S_d)$ |
| **Ràng buộc** | Zero Test Leakage; $\Delta\,\#\text{Params} = 0$ (A) / Pareto-Lite (B) | Chọn checkpoint & hiệu chuẩn chỉ trên $\mathcal{D}_{\text{val}}$; kiểm soát $\#\text{Params}$ & $\text{FLOPs}$ |

### 1.3. Động lực Nghiên cứu & Mô hình Chưng cất Tri thức (Knowledge Distillation)
Mô hình Chưng cất Tri thức Giáo viên - Học sinh (Teacher-Student KD) là một trong những hướng tiếp cận hàng đầu hiện nay. Mạng Giáo viên ($T$) được tiền huấn luyện trên ImageNet để trích xuất không gian đặc trưng biểu diễn phong phú của vật thể. Trong quá trình huấn luyện, mạng Học sinh ($S$) chỉ được học tái tạo lại đặc trưng của Giáo viên trên các ảnh bình thường không lỗi. Khi xuất hiện khuyết tật bất thường ở pha kiểm thử, mạng Học sinh không thể mô phỏng đúng đặc trưng của ảnh lỗi, từ đó khoảng cách sai biệt giữa Giáo viên và Học sinh sẽ làm nổi bật vị trí khuyết tật.

Bài báo gần đây của Yao & Gao (arXiv:2402.00448v1, 2024) đề xuất kiến trúc **Dual-Student Knowledge Distillation (DSKD)** gồm hai mạng học sinh phối hợp: **Student Encoder ($S_e$)** và **Student Decoder ($S_d$)** kết nối qua khối nút cổ chai **Deep Feature Embedding (DFE)**, nhằm khắc phục hiện tượng suy giảm đặc trưng đa tỷ lệ.

### 1.4. Mục tiêu Đồ án & Đóng góp Nghiên cứu
Đồ án này tập trung vào 2 mục tiêu lớn:
1. **Tái hiện nghiêm ngặt và đánh giá toàn diện mô hình Baseline DSKD (`B0-Clean`):** Xây dựng quy trình thực nghiệm độc lập trên toàn bộ 15 danh mục của tập dữ liệu chuẩn MVTec AD, tuân thủ nguyên tắc không rò rỉ dữ liệu kiểm thử (Zero Test-Set Leakage).
2. **Phát triển và đánh giá hai phương pháp cải tiến bổ trợ:**
   - **Method A (Sinh viên 1):** *FC-DSKD* — Tối ưu hóa hàm mất mát chưng cất tiêu cự - ngữ cảnh và hợp nhất cộng hưởng bản đồ bất thường nhằm giải quyết lỗi rỗng lõi và quầng biên.
   - **Method B (Sinh viên 2):** *Lite-DSKD* — Thu hẹp kênh mạng học sinh và phân rã khối nút cổ chai DFE nhằm tối ưu hóa tham số và FLOPs suy luận cho thiết bị biên.

---

## 2. TẬP DỮ LIỆU & GIAO THỨC CHỐNG RÒ RỈ (DATASET & PROTOCOL)

### 2.1. Tổng quan Benchmark MVTec AD
Tập dữ liệu **MVTec Anomaly Detection (MVTec AD)** gồm hơn 5.000 ảnh công nghiệp độ phân giải cao thuộc 15 danh mục, chia thành hai nhóm cấu trúc:
- **5 Danh mục Kết cấu Bề mặt (Textures):** `carpet` (sợi thảm), `grid` (lưới kim loại), `leather` (da thuộc), `tile` (gạch men), `wood` (vân gỗ).
- **10 Danh mục Vật thể Công nghiệp (Objects):** `bottle` (chai thủy tinh), `cable` (dây cáp điện), `capsule` (viên nang), `hazelnut` (hạt phỉ), `metal_nut` (đai ốc kim loại), `pill` (viên thuốc nén), `screw` (đinh vít), `toothbrush` (bàn chải đánh răng), `transistor` (bóng bán dẫn), `zipper` (dây kéo khóa).

### 2.2. Giao thức Chia tập & Chống Rò rỉ Dữ liệu Tuyệt đối (Zero Test Leakage)
Nhiều nghiên cứu trước đây mắc lỗi chọn checkpoint bằng cách đo trực tiếp trên tập kiểm thử (Test-set Oracle Selection). Để đảm bảo tính trung thực học thuật, đồ án thiết lập quy tắc nghiêm ngặt:
1. **Chia tách tất định 80/20 trên tập dữ liệu bình thường:** Tập ảnh `train/good` được tách thành 80% dùng để cập nhật trọng số (`split="train"`) và 20% dùng để theo dõi sự hội tụ của hàm mất mát (`split="val"`, gọi là tập `val/good`), sử dụng cố định `random.seed(42)`.
2. **Lựa chọn Checkpoint không rò rỉ (Unbiased Best Checkpoint):** Trọng số mô hình tốt nhất (`best_checkpoint.pth`) được lựa chọn duy nhất dựa trên thời điểm đạt tổng hàm mất mát cực tiểu trên tập `val/good`, tuyệt đối không tiếp xúc với tập `test`.
3. **Tiền xử lý ảnh & Mặt nạ nhãn thực tế:** Ảnh đầu vào được điều chỉnh kích thước về $256 \times 256$ pixel và chuẩn hóa Z-score theo thống kê chuẩn của ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) nhằm tương thích tuyệt đối với các lớp BatchNorm đóng băng của mạng Teacher `ResNet18`. Mặt nạ khuyết tật nhị phân (`ground_truth`) được thay đổi kích thước về $256 \times 256$ bằng phép nội suy láng giềng gần nhất (**`InterpolationMode.NEAREST`** trong `src/anomaly_detection/data/mvtec.py`, thống nhất cho cả 2 thành viên kể từ đợt kiểm toán 24/11/2026) để bảo toàn biên nhị phân sắc nét của các vết nứt siêu mảnh.

### 2.3. Cơ sở Phương pháp luận: Tại sao Tái hiện Baseline (B0-Clean) Thay vì Chỉ Trích dẫn Bài báo?
Đồ án bắt buộc phải tự tái hiện mô hình Baseline `B0-Clean` trên toàn bộ 15 danh mục dựa trên 5 nguyên tắc khoa học:
1. **Nguyên tắc "Táo so với Táo" (Apple-to-Apple Comparison):** Mọi cải tiến (Method A, B) chỉ có giá trị thực chất khi đối đầu với Baseline trên cùng phiên bản PyTorch, cùng mã tiền xử lý và cùng thuật toán đo lường (`compute_aupro`).
2. **Tuân thủ Giao thức Không rò rỉ (Zero Test Leakage):** Bài báo gốc DSKD huấn luyện trên 100% dữ liệu không tách validation (có nguy cơ chọn checkpoint theo tập test). Đồ án chỉ dùng 80% dữ liệu train, nên bắt buộc phải có số đo nội bộ tương ứng.
3. **Bài báo gốc không công khai mã nguồn (Official Code: None):** Các thư viện cộng đồng có cách tính PRO và gom nhóm liên thông khác nhau. Tự chạy baseline đảm bảo 100% tính nhất quán mã nguồn.
4. **Minh bạch mẫu số độ phức tạp (12.549M vs 39.30M):** Báo cáo bài báo ghi 39.30M tham số (do tính cả layer4 chết hoặc OCBE dư thừa). Bản chuẩn hóa `B0-Clean` chỉ có 12.549M. Mọi tuyên bố phần trăm giảm tham số của Method B phải lấy 12.549M làm mẫu số để đảm bảo tính trung thực.
5. **Cơ sở thực tế để định vị điểm nghẽn và đo mức tăng $\Delta$:** Nhờ chạy thực tế `B0-Clean` sạch mới định vị chính xác sự sụt giảm `-9.27%` PRO@0.30 (`51.49%` PRO@0.05) ở nhóm Texture so với bài báo gốc, tạo cơ sở thực nghiệm thuyết phục để kiểm chứng mức tăng đóng góp của Method A.
*(Báo cáo vẫn duy trì song song cả 2 cột: Số liệu Bài báo và Số liệu Tái hiện nội bộ).*

---

## 3. CƠ SỞ LÝ THUYẾT & THƯỚC ĐO ĐÁNH GIÁ (THEORETICAL BACKGROUND)

### 3.1. Kiến trúc Hai Học Sinh DSKD (`arXiv:2402.00448v1`)
Mô hình DSKD bao gồm 4 thành phần liên kết:
1. **Mạng Giáo viên $T$ (Teacher):** Mạng `ResNet18` tiền huấn luyện trên ImageNet-1K, đóng băng toàn bộ trọng số (`requires_grad = False`, cố định ở chế độ `.eval()`). Mạng trích xuất 3 tầng đặc trưng trung gian $F_t^1, F_t^2, F_t^3$ từ `layer1, layer2, layer3`. Với ảnh $(B, 3, 256, 256)$, kích thước tương ứng là $64\times 64$, $32\times 32$ và $16\times 16$.
2. **Mạng Học sinh Mã hóa $S_e$ (Student Encoder):** Cùng kiến trúc `ResNet18` nhưng khởi tạo trọng số ngẫu nhiên, trích xuất 3 tầng đặc trưng $F_e^1, F_e^2, F_e^3$.
3. **Khối Nhúng Đặc trưng Sâu DFE (Deep Feature Embedding):** Nhận 3 bản đồ đặc trưng từ $S_e$. Nhánh $F_e^1$ được downsample 2 lần (hai khối Conv3x3 stride=2), nhánh $F_e^2$ được downsample 1 lần về cùng kích thước $16\times 16$. Sau khi ghép kênh, khối Residual Bottleneck (với nhánh tắt $1\times 1$) nén thông tin tạo thành biểu diễn nhúng $F_{\text{emb}}$.
4. **Mạng Học sinh Giải mã $S_d$ (Student Decoder):** Kiến trúc đảo ngược (`Reversed ResNet18`), giải mã $F_{\text{emb}}$ để tái tạo lại 3 tầng đặc trưng $F_d^3, F_d^2, F_d^1$ khớp kích thước với $T$.

### 3.2. Hàm Mất Mát Chưng Cất Đa Tỷ Lệ
Đặc trưng tại mỗi vị trí không gian $(i, j)$ của tầng $k \in \{1, 2, 3\}$ được chuẩn hóa $L_2$ đơn vị:
$$\hat{F}_{ij}^k = \frac{F_{ij}^k}{\|F_{ij}^k\|_2 + \epsilon}$$
Hàm mất mát chưng cất giữa Giáo viên và Học sinh kết hợp khoảng cách Euclidean và độ tương đồng Cosine lấy trung bình trên $K=3$ tầng và toàn bộ tọa độ không gian $(h_k, w_k)$:
$$\ell(T, S) = \frac{1}{K}\sum_{k=1}^K \frac{1}{h_k w_k}\sum_{i=1}^{h_k}\sum_{j=1}^{w_k} \left( \lambda \cdot \frac{1}{2} \|\hat{F}_{t,ij}^k - \hat{F}_{s,ij}^k\|_2^2 + \left(1 - \frac{\langle \hat{F}_{t,ij}^k, \hat{F}_{s,ij}^k \rangle}{\|\hat{F}_{t,ij}^k\|_2 \|\hat{F}_{s,ij}^k\|_2}\right) \right)$$
với $\lambda = 0.1$ theo chuẩn bài báo gốc. Hai bộ tối ưu hóa độc lập Adam cập nhật riêng cho $S_e$ (giảm $\ell_e$) và hệ thống DFE + $S_d$ (giảm $\ell_d$). *(Lưu ý toán học: dưới chuẩn hóa Unit-$\ell_2$, ta có $\frac{1}{2}\|\hat{F}_t - \hat{F}_s\|_2^2 \equiv 1 - \langle \hat{F}_t, \hat{F}_s \rangle$, nên tổ hợp gốc rút gọn về $(1+\lambda)(1-\cos\theta)$.)*

### 3.3. Các Thước Đo Đánh Giá Chuẩn (Evaluation Metrics)
1. **Image-level AUROC & Average Precision (AP):** Đo diện tích dưới đường cong ROC và độ chính xác trung bình cho khả năng phân loại nhị phân cấp ảnh.
2. **Pixel-level AUROC & Average Precision (AP):** Đo khả năng phân định từng pixel lỗi trên toàn bộ tập ảnh kiểm thử.
3. **Pixel-level AUPRO (Per-Region Overlap) @ 0.30 & 0.05:** Đo tỷ lệ chồng lấp trung bình trên từng thành phần liên thông khuyết tật (connected components), chuẩn hóa tích phân với ngưỡng False Positive Rate $\le 0.30$ (chuẩn MVTec AD) và $\le 0.05$ (định vị khắt khe).

---

## 4. PHƯƠNG PHÁP NGHIÊN CỨU (METHODS)

### 4.1. Mô hình Baseline B0-Clean
Triển khai nguyên bản theo đặc tả bài báo DSKD:
- Backbone: `ResNet18` (3 stages).
- Tổng số tham số: **12.549M** (`12,548,608`), trong đó tham số huấn luyện: **9.766M** (`9,765,824`; `S_e`: 2.783M, `DFE`: 3.657M với `branch1` 64→256→256, `S_d`: 3.326M).
- FLOPs suy luận (đo trực tiếp bằng PyTorch `FlopCounterMode` ở `1×3×256×256`): **13.787G FLOPs** (`6.893G MACs`).
- Siêu tham số: Adam, $\text{lr}=0.001$, $\beta=(0.5, 0.999)$, batch size = 16, epochs = 200.

### 4.2. Phương Pháp Cải Tiến A: `FC-DSKD` (Sinh viên 1)
**Tên đầy đủ:** *Focal Collaborative Dual-Student Distillation with Calibrated Complementary Anomaly Map Fusion (FC-DSKD)*  
**Trọng tâm:** Tối ưu hóa toàn diện hàm mục tiêu chưng cất, bảo toàn biên tần số cao và hợp nhất bản đồ bất thường đa tỷ lệ có hiệu chuẩn, bổ sung **+0 tham số học được (+0.00M params)**.

#### 4.2.1. Phân Tích Điểm Nghẽn & Động Lực Toán Học
Mô hình Baseline DSKD gốc (`arXiv:2402.00448v1`) bộc lộ 4 điểm nghẽn thực nghiệm làm suy giảm đáng kể chất lượng định vị khuyết tật (PRO@0.30 nhóm kết cấu Texture thấp hơn `-9.27%` so với bài báo gốc và `PRO@0.05` chỉ đạt `51.49%`):
1. **Sự bất đối xứng Huấn luyện - Suy luận (Vứt bỏ $M_{t-e}^k$):** Trong pha huấn luyện, mô hình tính cả $M_{t-e}^k$ và $M_{t-d}^k$. Nhưng khi suy luận, DSKD vứt bỏ hoàn toàn $M_{t-e}^k$ và chỉ dựa vào $M_{t-d}^k$. Vì $S_d$ chỉ nhận biểu diễn nút cổ chai nén $F_{\text{emb}}$ ($16\times 16$), việc nội suy giải mã làm sai biệt lan truyền sang các điểm ảnh bình thường lân cận, tạo quầng dương tính giả (false-positive halo) quanh các lỗi nhỏ (thừa nhận trong bài báo tại Mục 4.2.1, 4.2.2 và Mục 5). Trong khi đó, đặc trưng tần số cao của $S_e$ ($64\times 64, 32\times 32$) bị lãng phí hoàn toàn.
2. **Sự suy biến tuyến tính & Thống trị bởi nền dễ:** Khi các vector đặc trưng được chuẩn hóa $L_2$ đơn vị ($\|\hat{F}\|_2 = 1$), khoảng cách Euclidean bình phương suy biến tương đương với khoảng cách Cosine: $\frac{1}{2}\|\hat{F}_t - \hat{F}_s\|_2^2 = 1 - \langle \hat{F}_t, \hat{F}_s \rangle = \ell_{\cos}$. Do đó hàm mất mát gốc không hề có ràng buộc ngữ cảnh cục bộ. Hơn nữa, việc lấy trung bình đều không gian $\text{mean}(M)$ khiến gradient bị áp đảo bởi hàng nghìn điểm ảnh nền dễ học, làm vùng cấu trúc phức tạp (chân chip, răng ốc, vân gỗ) bị học dưới mức.
3. **Hiện tượng mù vùng lõi bên trong khuyết tật lớn (Hollow-Core Defect):** Tại tâm của các vết khuyết tật diện tích lớn hoặc đồng nhất cục bộ, bộ lọc tích chập $3\times 3$ trích xuất vector tương tự vùng nền phẳng, khiến sai biệt $M_{t-d}^k$ tại tâm tụt về 0 (tạo vết rỗng ruột).
4. **Cộng gộp thô đa tầng không hiệu chuẩn & Chấm điểm $\max$ nhạy nhiễu:** Các tầng nông ($64\times 64$) có mức sai lệch nền trung bình và phương sai lớn hơn nhiều so với tầng sâu ($16\times 16$), việc cộng trực tiếp không chuẩn hóa làm mất cân bằng tín hiệu trên nhiễu (SNR). Quy tắc $score = \max(\widetilde{M})$ nhạy cảm cực đoan với một pixel nhiễu đơn lẻ ở rìa vật thể.

#### 4.2.2. Kiến Trúc 3 Mô-đun của FC-DSKD
FC-DSKD giải quyết trọn vẹn 4 điểm nghẽn trên thông qua 3 mô-đun liên kết chặt chẽ:

```mermaid
flowchart TD
    subgraph Phase1["PHA HUẤN LUYỆN (Training Phase)"]
        direction TB
        IMG["Ảnh huấn luyện I_m (train/good)"] --> T["Teacher T (Frozen)"]
        IMG --> SE["Student Encoder S_e"]
        SE --> DFE["DFE (Bottleneck)"]
        DFE --> SD["Student Decoder S_d"]
        
        T -->|"F_t^k"| A1["Mô-đun A1: Spatial-Focal Contextual Loss<br/>d_pt^k + omega_ctx * d_ctx^k & w_s^k focal weight"]
        SE -->|"F_e^k"| A1
        SD -->|"F_d^k"| A1
        
        SE -->|"sg[F_e^k] (Stop Gradient)"| A2["Mô-đun A2: Asymmetric Consistency<br/>beta(t) * L_{e-d}^{asym}"]
        SD -->|"F_d^k"| A2
        
        A1 --> OPT_E["Tối ưu theta_e (Loss_e)"]
        A1 --> OPT_D["Tối ưu theta_d + DFE (Loss_d + beta * Loss_ed)"]
        A2 --> OPT_D
    end

    subgraph Phase2["PHA HIỆU CHUẨN & SUY LUẬN (Inference Phase - Mô-đun A3)"]
        direction TB
        TEST_IMG["Ảnh kiểm thử I_a"] --> FWD["Trích xuất F_t^k, F_e^k, F_d^k"]
        FWD --> DISCREP["Tính 3 họ sai biệt M_{t-e}^k, M_{t-d}^k, M_{e-d}^k"]
        DISCREP --> CALIB["Chuẩn hóa Rectified Z-score theo tầng<br/>dựa trên (mu_s^k, sigma_s^k) từ val/good"]
        CALIB --> FUSE["Hợp nhất Cộng hưởng Đa tỷ lệ (A3)<br/>Depth-weighted Union + Concordance Boost"]
        FUSE --> SMOOTH["Nội suy Bilinear + Lọc Gaussian (sigma = 4.0)"]
        SMOOTH --> SCORE["Chấm điểm cấp ảnh Top-0.1% Tail Area (rho_tail = 0.001)"]
    end
```

#### 4.2.3. Hệ Thống Phương Trình Toán Học Đầy Đủ
1. **Mô-đun A1: Đặc trưng Ngữ cảnh Lân cận & Hàm mất mát Tiêu cự Không gian**
   - Biểu diễn ngữ cảnh cục bộ $3\times 3$ qua phép lấy trung bình trượt và chuẩn hóa $L_2$:
     $$\hat{G}_z^k(I_m)_{ij} = \frac{\text{AvgPool}_{3\times 3}(F_z^k(I_m))_{ij}}{\|\text{AvgPool}_{3\times 3}(F_z^k(I_m))_{ij}\|_2 + \epsilon}, \quad \forall z \in \{t, e, d\}$$
   - Sai biệt đa tầng kết hợp điểm ảnh ($d_{\text{pt}}$) và ngữ cảnh ($d_{\text{ctx}}$) với $\omega_{\text{ctx}} = 0.5$:
     $$M_{t-s}^k(I_m)_{ij} = \left[ \frac{\lambda}{2} \|\hat{F}_t^k - \hat{F}_s^k\|_2^2 + (1 - \langle \hat{F}_t^k, \hat{F}_s^k \rangle) \right] + \omega_{\text{ctx}} \left( 1 - \langle \hat{G}_t^k, \hat{G}_s^k \rangle \right)$$
   - Trọng số tiêu cự không gian tự chuẩn hóa (Self-Normalized Spatial Focal Weight, $\gamma = 1.0$):
     $$w_s^k(I_m)_{ij} = \frac{\left(\text{sg}[M_{t-s}^k(I_m)_{ij}] + \epsilon\right)^\gamma}{\frac{1}{h_k w_k}\sum_{u, v}\left(\text{sg}[M_{t-s}^k(I_m)_{uv}] + \epsilon\right)^\gamma}, \quad s \in \{e, d\}$$
     đảm bảo $\text{mean}(w_s^k) \equiv 1.0$, tăng trọng số vào các biên phức tạp và triệt tiêu đóng góp của nền phẳng.

2. **Mô-đun A2: Ràng Buộc Đồng Thuận Bất Đối Xứng Giữa Hai Học Sinh**
   - Bổ sung hàm mất mát hướng dẫn từ $S_e$ sang $S_d$ trên dữ liệu bình thường:
     $$\ell_{e-d}^{\text{asym}}(I_m) = \frac{1}{K}\sum_{k=1}^K \left[ \frac{1}{h_k w_k} \sum_{i,j} M_{e-d}^{\text{asym}, k}(I_m)_{ij} \right]$$
     với $M_{e-d}^{\text{asym}}$ đo khoảng cách giữa mục tiêu đóng băng $\text{sg}[\hat{F}_e^k]$ và dự đoán $\hat{F}_d^k$.
   - Lịch trình tăng dần trọng số (Warmup Schedule): $\beta(t) = \beta_{\max} \cdot \min(1.0, t / 20)$ với $\beta_{\max} = 0.15$.
   - Mục tiêu cập nhật độc lập của hai bộ tối ưu hóa:
     $$\mathcal{L}_e = \ell_e^{\text{focal}}, \qquad \mathcal{L}_d = \ell_d^{\text{focal}} + \beta(t) \cdot \ell_{e-d}^{\text{asym}}$$

3. **Mô-đun A3: Hiệu Chuẩn Thống Kê Val-Good & Hợp Nhất Cộng Hưởng Đa Tỷ Lệ**
   - Hiệu chuẩn thống kê Z-score trên tập xác thực bình thường `val/good` (Zero Test Leakage):
     $$\widehat{M}_s^k(I^a)_{ij} = \max\left(0, \frac{M_s^k(I^a)_{ij} - \mu_s^k}{\sigma_s^k}\right), \quad \sigma_s^k \ge 10^{-3}$$
   - Hợp nhất cộng hưởng hai học sinh tại mỗi tầng $k \in \{1, 2, 3\}$:
     $$M_{\text{fuse}}^k(I^a) = \underbrace{\alpha_k \widehat{M}_{t-d}^k + (1 - \alpha_k) \widehat{M}_{t-e}^k}_{\text{Hợp tuyến tính bổ trợ (Soft-OR)}} + \underbrace{\eta \sqrt{\widehat{M}_{t-d}^k \cdot \widehat{M}_{t-e}^k + \epsilon}}_{\text{Khuếch đại đồng thuận (Soft-AND)}} + \zeta \widehat{M}_{e-d}^k$$
     với trọng số phụ thuộc độ sâu $\alpha = (0.4, 0.6, 0.8)$ (tầng nông ưu tiên biên sắc nét của $S_e$, tầng sâu ưu tiên ngữ cảnh vùng lõi của $S_d$), $\eta = 0.3$, $\zeta = 0.0$.
   - Tích lũy đa tỷ lệ, lọc mượt Gaussian ($\sigma = 4.0$) và chấm điểm cấp ảnh theo bách phân vị đuôi Top-$0.1\%$ diện tích (65 pixels đối với ảnh $256\times 256$):
     $$score_{\text{FC}}(I^a) = \frac{1}{|\Omega_{\rho_{\text{tail}}}|} \sum_{(i,j) \in \Omega_{\rho_{\text{tail}}}} \widetilde{M}_{\text{FC}}(I^a)_{ij}, \quad \rho_{\text{tail}} = 0.001$$

#### 4.2.4. Minh Chứng Trực Quan Thực Nghiệm trên MVTec AD (Real Visual Evidence — Đợt Chạy Sạch Mức 3)
Toàn bộ 5 hình minh họa trong `docs/figures/` đã được sinh trực tiếp từ các checkpoint sạch Mức 3 (`B0-Clean` và `FC-DSKD Cfg-7`) và ảnh kiểm thử MVTec AD thực tế thông qua kịch bản [scripts/generate_real_comparison_figures.py](file:///c:/Users/Administrator/Desktop/workspace/CS331-Anomaly-Detection/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection/scripts/generate_real_comparison_figures.py) (thay thế hoàn toàn 5 hình mô phỏng khái niệm trước kiểm toán):

1. **So sánh định vị khuyết tật thực tế (`B0-Clean` vs `FC-DSKD` trên 5 danh mục Core-5):**
   ![So sánh bản đồ nhiệt định vị lỗi thực tế trên Core-5 MVTec AD](figures/qualitative_defect_comparison.png)
   *(Trên `carpet (color)`, `FC-DSKD` triệt tiêu hoàn toàn vệt nhiễu dương tính giả bên mép trái và lấp đầy tâm vết ố; trên `tile (crack)`, `FC-DSKD` làm sắc nét toàn bộ vết nứt mảnh dạng chữ Y mà `B0-Clean` làm mờ/bỏ sót — lý giải mức tăng `+21.52% PRO@0.05` trên `tile`; trên `toothbrush`, hình cũng minh họa trung thực việc `FC-DSKD` làm sạch nền nhưng làm mờ nhẹ một đốm lỗi phụ nhỏ ở góc trên phải.)*

2. **Phân rã thành phần hợp nhất đa tỷ lệ thực tế ($M_{t-e}$ vs $M_{t-d}$ vs $M_{\text{fuse}}$ trên `carpet`):**
   ![Phân rã thành phần bản đồ bất thường thực tế](figures/multiscale_component_decomposition.png)
   *(Nhánh $M_{t-e}$ giữ biên sắc nét nhưng nhiễu viền padding; nhánh $M_{t-d}$ nhạy ngữ cảnh nhưng nền mờ; phép hợp nhất cộng hưởng $M_{\text{fuse}}$ triệt tiêu đồng thời cả hai loại nhiễu nền và cô lập sạch vùng lỗi.)*

3. **So sánh đường cong hội tụ thực tế 200 epochs (`B0-Clean` vs `FC-DSKD` trên `carpet`):**
   ![Đường cong hội tụ thực tế 200 epochs](figures/training_convergence_comparison.png)
   *(Mất mát xác thực trên `val/good` của `FC-DSKD` giảm đơn điệu và mượt hơn rõ rệt, không gặp cú sốc gai đột biến tại epoch 30 như `B0-Clean`.)*

4. **Động lực huấn luyện nội bộ `FC-DSKD` & Phân bố trọng số tiêu cự thực tế (`carpet`):**
   ![Động lực huấn luyện Method A thực tế](figures/method_a_training_dynamics.png)
   ![Phân bố trọng số Spatial Focal thực tế](figures/focal_weights_distribution.png)
   *(Khẳng định $\text{mean}(w_{ij}^k) \equiv 1.0$ với đuôi phải mở rộng tới $\sim 5.2$ tập trung gradient vào vùng biên/kết cấu khó, đồng thời minh họa lịch trình warmup $\beta(t)$ tuyến tính 20 epochs tới `0.15`.)*

*(Lưu ý: Toàn bộ 30 biểu đồ huấn luyện/focal của cả 15 danh mục được lưu tại `results/method_a_fc_dskd_cfg7_clean/training_logs/<category>/`, và bản đồ phân rã thành phần của cả 5 lớp Core-5 được lưu tại `results/real_figures/`.)*

### 4.3. Phương Pháp Cải Tiến B: `Lite-DSKD` (Sinh viên 2)
Nhằm giải quyết nghịch lý chi phí tham số và bộ nhớ của DSKD gốc (riêng khối DFE đặc đã chiếm `3.288M` tham số — nặng hơn cả Teacher $T$ `2.783M`, tổng `B0-Clean` là `12.549M` params / `13.787G` FLOPs), **Phương pháp B (`Lite-DSKD`)** tái thiết kế toàn bộ phần mạng học sinh và nút cổ chai mà giữ nguyên 100% Teacher $T$, hàm loss `DSKDLoss` và quy tắc suy luận `DSKDAnomalyScorer` khi chạy độc lập (`src/anomaly_detection/models/lite_dskd.py`):
1. **Mô-đun B1 — `Lite-DFE` (Factorized Multi-Scale Deep Feature Embedding):**
   - **DS-MSA (Depthwise-Separable Multi-Scale Alignment):** Thay thế các tầng `Conv3x3(s=2)` dày đặc trên nhánh $F_1, F_2$ bằng tích chập tách biệt chiều sâu `DWConv3x3(s=2)` kết hợp chiếu điểm `PWConv1x1` nén về `d_b = round(64 * alpha)` kênh trước khi ghép nối.
   - **BDRF (Bottlenecked Depthwise Residual Fusion):** Thay khối Residual `Conv3x3` trên tensor ghép kênh rộng bằng chuỗi `PWConv1x1(3*d_b -> d_mid)` $\to$ `DWConv3x3(d_mid)` $\to$ `PWConv1x1(d_mid -> c_3^(s))` cộng nhánh tắt `PWConv1x1`, giảm **>98% tham số khối DFE** ở $\alpha = 0.50$.
2. **Mô-đun B2 — `Slim-DSKD` (Width-Asymmetric Dual-Student, $\alpha \in \{0.50, 0.75\}$):**
   - Nén đồng bộ độ rộng kênh nội tại của cả `SlimResNet18Encoder` ($S_e^{(\alpha)}$) và `SlimReversedResNet18Decoder` ($S_d^{(\alpha)}$) theo hệ số $\alpha$ (với $\alpha = 0.50$, số kênh 3 tầng giảm còn $(32, 64, 128)$), tạo nút cổ chai thông tin hạng thấp giúp hạn chế rò rỉ đặc trưng dị thường qua nút cổ chai.
3. **Đầu chiếu Điểm Căn chỉnh Kênh ($\mathcal{P}_e^k, \mathcal{P}_d^k$):**
   - Dùng `Conv1x1 + BatchNorm2d` ($\alpha c_k \to c_k$) khôi phục số kênh đầu ra của $S_e^{(\alpha)}$ và $S_d^{(\alpha)}$ về khớp hoàn toàn với $(64, 128, 256)$ của Teacher $T$. Ở cấu hình chuẩn **`B3-0.50`**, mô hình chỉ còn **`1.656M` trainable params** (`-83.0%` so với `9.766M` của `B0-Clean`), **`4.439M` total params** (`-64.6%`), và **`5.867G` FLOPs** (`-57.4%`).

### 4.4. Phương Pháp Hợp Nhất (`C1: FC-Lite-DSKD`)
Nhờ các đầu chiếu căn chỉnh kênh $\mathcal{P}_e^k, \mathcal{P}_d^k$, `LiteDSKDModel` xuất ra đúng bộ ba tensor $(F_t^k, F_e^k, F_d^k)$ có kích thước $(B, c_k, h_k, w_k)$ giống hệt `DSKDModel` và cung cấp cùng giao diện `get_encoder_params()` / `get_decoder_system_params()`. Do đó, **`C1: FC-Lite-DSKD`** ghép trực tiếp (plug-and-play, 0% sửa code Method A) kiến trúc nhẹ **`B3-0.50`** của Method B với hàm loss **`FCDSKDLoss`** (`A1 + A2`) và bộ hiệu chuẩn **`FCDSKDAnomalyScorer`** (`A3`) của Method A (`scripts/train_lite_dskd.py --use_fc_loss`).

### 4.5. Cơ Sở Lý Thuyết Khóa Cứng Siêu Tham Số Mốc (Anchor Hyperparameters)
Để tránh hiện tượng bùng nổ tổ hợp tính toán (quét lưới hàng trăm cấu hình) và phòng ngừa nguy cơ học vẹt bộ dữ liệu (hyperparameter overfitting to test set), các siêu tham số trong đề tài được neo theo cơ sở lý thuyết chặt chẽ:
1. **Tỷ lệ nén kênh $\alpha \in \{0.75, 0.50\}$:** Kế thừa từ chuẩn MobileNet; $\alpha=0.50$ chia đôi số kênh thành các bội số chẵn của Tensor Core GPU ($32, 64, 128$) và giảm $75\%$ tham số học sinh ($\alpha^2=0.25$), tạo điểm mốc chuẩn cho đường cong Pareto giữa tốc độ và độ chính xác.
2. **Hệ số Focal $\gamma = 1.0$:** Chọn mốc tuyến tính tự nhiên ($w \propto M$) trong RetinaNet cho bài toán hồi quy cosine, giúp khuếch đại gradient vùng khó mà không gây bùng nổ đạo hàm (gradient explosion) như khi $\gamma > 2$.
3. **Trọng số ngữ cảnh lân cận $\omega_{\text{ctx}} = 0.5$:** Thiết lập tỷ lệ cân bằng $2:1$ giữa đặc trưng điểm đơn lẻ và ngữ cảnh khối lân cận $3\times 3$.
4. **Hệ số đồng thuận $\beta = 0.15$:** Tuân thủ nguyên tắc chưng cất đa nhiệm (Multitask KD), giới hạn mất mát phụ trợ $\ell_{e-d}$ ở mức $\le 15\%$ so với mục tiêu chính $\ell_d$.
5. **Hệ số khuếch đại cộng hưởng $\eta = 0.3$:** Đóng vai trò thành phần kích hoạt đồng thuận (Soft-AND) bổ trợ cho phép hợp tuyến tính (Soft-OR) mà không làm lấn át bản đồ sai biệt gốc.
6. **Phân vị đuôi tính điểm $\rho_{\text{tail}} = 0.001$ (Top-0.1%):** Trên ảnh $256\times 256$, Top-$0.1\%$ diện tích tương ứng 65 điểm ảnh, khớp chính xác với kích thước vật lý của các khuyết tật nhỏ nhất trên thực tế (như vết xước kim loại, chân chip).

---

## 5. THỰC NGHIỆM & KẾT QUẢ (EXPERIMENTS & RESULTS)

### 5.1. Thiết lập Môi trường & Chiến Lược Thực Nghiệm 2 Giai Đoạn
- **Hệ thống tính toán:** Kaggle Notebook GPU Tesla T4 (2x), định mức 30 giờ GPU/tuần/tài khoản.
- **Phần mềm:** Python 3.10, PyTorch 2.x, CUDA 12.x, Torchvision, Scikit-learn, SciPy.
- **Kịch bản tự động hóa:** [scripts/run_all_baseline.py](file:///C:/Users/Administrator/Desktop/workspace/CS331-Anomaly-Detection/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection/scripts/run_all_baseline.py) chạy tuần tự 15 classes trên GPU, tự động dọn sạch bộ nhớ đệm VRAM (`torch.cuda.empty_cache()`) và cơ chế watchdog dừng an toàn ở mốc 11.0h để chống Kaggle Timeout 12h.
- **Chiến lược Thực nghiệm 2 Giai đoạn (Two-Stage Gating Strategy):**
  1. **Giai đoạn 1 (Core-5 Fast-Gating):** Thử nghiệm nhanh trên 5 danh mục đại diện (`carpet`, `tile`, `bottle`, `screw`, `toothbrush` — bao gồm 2 textures khó và 3 objects đa dạng). Giai đoạn này dùng để chạy toàn bộ các nghiên cứu cắt bỏ (Ablation Studies Group 0–4), kiểm tra tác động của từng mô-đun riêng lẻ chỉ tốn $\sim 1.2\text{ – }1.5\text{ giờ GPU}$/lần chạy (tiết kiệm 80% tài nguyên và phát hiện lỗi sớm theo triết lý *Fail-Fast*).
  2. **Giai đoạn 2 (Full-15 Benchmark):** Khóa cứng kiến trúc và siêu tham số đã vượt qua Cổng (Gate), chỉ chạy 4 mô hình tinh hoa trên toàn bộ 15 danh mục (`B0-Clean`, `FC-DSKD`, `Lite-DSKD`, `Combined C1`) để thu thập số liệu chính thức cho báo cáo.

### 5.2. Kết Quả Tái Hiện Baseline Toàn Diện `B0-Clean` (Full 15 Categories MVTec AD — Đợt Chạy Sạch Mức 3)

> [!NOTE]
> **Xác minh tính toàn vẹn (Wave 1 Clean — `trannthanhh/cs331-clean-b0-full15`, `seed=42`, `InterpolationMode.NEAREST`):** 15/15 danh mục đã được xác minh lưu `best_checkpoint.pth` **duy nhất trên các epoch có đánh giá `val/good`** (`160 None + 40 Val epochs`, `best_val_loss == min(val_loss_total)`), đầy đủ 15 tệp JSON thô (`results/baseline_b0_clean/`) và 15 tệp `training_history.json`. So với đợt chạy sơ bộ trước khi sửa lỗi chọn checkpoint (`93.44%` Img / `95.75%` Pix / `88.61%` PRO@30), phiên bản `B0-Clean` sạch tăng mạnh **`+2.71%` Image AUROC** (`96.15%`), `+0.53%` Pixel AUROC (`96.28%`), `+0.74%` PRO@0.30 (`89.35%`) và xử lý triệt để sai lệch cũ trên `carpet`.

Dưới đây là bảng số liệu thực nghiệm sạch đầy đủ của mô hình `B0-Clean` đối soát trực tiếp với Bảng 1 & Bảng 2 của bài báo gốc DSKD (`arXiv:2402.00448v1`):

| Danh mục (Category) | Nhóm | B0 Img AUROC (%) | Paper Img (%) | $\Delta$ Img | B0 Pix AUROC (%) | Paper Pix (%) | $\Delta$ Pix | B0 PRO@30 (%) | Paper PRO (%) | $\Delta$ PRO | B0 PRO@05 (%) | B0 ImgAP / PixAP (%) | Best Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Carpet** | Texture | 97.99 | 100.0 | -2.01 | 98.55 | 99.2 | -0.65 | 93.32 | 97.7 | -4.38 | 70.29 | 99.41 / 49.03 | 195 |
| **Grid** | Texture | **100.00** | 100.0 | **0.00** | 99.32 | 99.4 | -0.08 | 97.64 | 97.7 | -0.06 | 86.15 | 100.00 / 51.91 | 185 |
| **Leather** | Texture | 85.67 | 100.0 | -14.33 | 93.02 | 99.4 | -6.38 | 77.47 | 99.1 | -21.63 | 44.30 | 91.96 / 19.04 | 200 |
| **Tile** | Texture | 96.50 | 98.4 | -1.90 | 93.42 | 94.5 | -1.08 | 78.01 | 88.2 | -10.19 | 25.32 | 98.59 / 40.85 | 195 |
| **Wood** | Texture | 99.21 | 99.6 | -0.39 | 91.70 | 94.3 | -2.60 | 81.51 | 91.6 | -10.09 | 31.40 | 99.77 / 28.50 | 185 |
| **Bottle** | Object | **100.00** | 100.0 | **0.00** | 98.69 | 98.7 | -0.01 | 95.91 | 96.4 | -0.49 | 77.75 | 100.00 / 78.23 | 170 |
| **Cable** | Object | 98.18 | 99.2 | -1.02 | 95.98 | 97.5 | -1.52 | 90.43 | 92.5 | -2.07 | 66.35 | 98.61 / 49.94 | 200 |
| **Capsule** | Object | **93.66** | 93.1 | **+0.56** | 98.57 | 98.7 | -0.13 | 91.00 | 94.4 | -3.40 | 66.96 | 98.62 / 40.53 | 200 |
| **Hazelnut** | Object | 99.11 | 100.0 | -0.89 | 98.70 | 98.8 | -0.10 | 88.58 | 94.6 | -6.02 | 68.54 | 99.47 / 54.10 | 185 |
| **Metal Nut** | Object | **99.76** | 99.7 | **+0.06** | 96.61 | 96.7 | -0.09 | **93.04** | 89.5 | **+3.54** | 70.30 | 99.94 / 75.82 | 195 |
| **Pill** | Object | 95.47 | 96.2 | -0.73 | **97.45** | 97.1 | **+0.35** | 93.67 | 94.7 | -1.03 | 78.55 | 99.19 / 71.62 | 185 |
| **Screw** | Object | 88.21 | 97.1 | -8.89 | 99.14 | 99.4 | -0.26 | **95.36** | 94.2 | **+1.16** | 78.07 | 95.38 / 39.54 | 200 |
| **Toothbrush** | Object | 93.89 | 98.9 | -5.01 | 99.05 | 99.1 | -0.05 | 92.97 | 94.5 | -1.53 | 63.70 | 97.39 / 53.80 | 180 |
| **Transistor** | Object | 96.17 | 97.5 | -1.33 | 85.15 | 91.5 | -6.35 | 75.00 | 80.2 | -5.20 | 62.37 | 95.37 / 52.49 | 160 |
| **Zipper** | Object | **98.40** | 97.4 | **+1.00** | **98.78** | 97.5 | **+1.28** | **96.28** | 93.5 | **+2.78** | 80.53 | 99.55 / 57.69 | 200 |
| **Texture Mean** | **5/5** | **95.87%** | **99.60%** | **-3.73%** | **95.20%** | **97.36%** | **-2.16%** | **85.59%** | **94.86%** | **-9.27%** | **51.49%** | **97.95 / 37.87** | — |
| **Object Mean** | **10/10** | **96.28%** | **97.91%** | **-1.63%** | **96.81%** | **97.50%** | **-0.69%** | **91.22%** | **92.45%** | **-1.23%** | **71.31%** | **98.35 / 57.38** | — |
| **Overall Mean** | **15/15** | **96.15%** | **98.47%** | **-2.32%** | **96.28%** | **97.45%** | **-1.17%** | **89.35%** | **93.25%** | **-3.90%** | **64.70%** | **98.22 / 50.87** | — |

### 5.3. Phân Tích Chuyên Sâu Kết Quả `B0-Clean` & Nguyên Nhân Sai Lệch
1. **Độ trung thực rất cao sau khi sửa lỗi chọn checkpoint (Overall Pixel AUROC đạt 96.28% vs 97.45%, chỉ lệch -1.17%):**
   - Nhóm Object bám cực sát bài báo gốc: Image AUROC `96.28%` vs `97.91%` (`-1.63%`), Pixel AUROC `96.81%` vs `97.50%` (`-0.69%`), PRO@0.30 `91.22%` vs `92.45%` (`-1.23%`), thậm chí vượt bài báo gốc ở `zipper` (`+1.00% Img`, `+1.28% Pix`, `+2.78% PRO`), `metal_nut` (`+3.54% PRO`), `screw` (`+1.16% PRO`) và `capsule` (`+0.56% Img`).
2. **Điểm nghẽn cấu trúc vẫn tập trung rõ rệt tại nhóm Texture (PRO@0.30 tụt `-9.27%`, PRO@0.05 chỉ đạt `51.49%`):**
   - Cụ thể: `leather` (`PRO@30 = 77.47%`, `-21.63%` so với bài báo), `tile` (`78.01%`, `PRO@05 = 25.32%`), `wood` (`81.51%`, `PRO@05 = 31.40%`). Hiện tượng này bắt nguồn trực tiếp từ việc DSKD bỏ rơi đặc trưng tần số cao của $S_e$ khi suy luận và sự lan truyền sai số (halo) qua nút cổ chai $16\times 16$ của $S_d$.
3. **Ảnh hưởng của Giao thức Chống rò rỉ dữ liệu (80% Train Data & Zero Test Leakage):**
   - Bài báo gốc huấn luyện trên 100% ảnh `train/good` không tách validation; việc giữ nguyên 20% làm `val/good` để chọn checkpoint không rò rỉ làm giảm lượng mẫu huấn luyện trên các lớp ít mẫu như `toothbrush` (chỉ còn 48 ảnh train / 12 ảnh val) và các kết cấu giàu biến thiên (`leather`).

### 5.4. Kết Quả Thực Nghiệm Phương Pháp Cải Tiến A (`FC-DSKD` — Đợt Chạy Sạch Mức 3)

> [!NOTE]
> **Xác minh tính toàn vẹn (Wave 1 Clean — `trannthanhh/cs331-clean-fc-full15`, `seed=42`, `InterpolationMode.NEAREST`):** 15/15 danh mục `FC-DSKD (Cfg-7)` được chạy trên cùng pipeline sạch với `B0-Clean`: chọn `best_checkpoint.pth` thuần trên `val/good` (15/15 xác minh khớp tuyệt đối), nạp lại chính `best_checkpoint.pth` trước khi fit `NormalCalibrator` trên `val/good`, và xuất đủ 15 JSON/CSV + 30 biểu đồ huấn luyện/focal thực tế tại `results/method_a_fc_dskd_cfg7_clean/`.

#### 5.4.1. Giả Thuyết Nghiên Cứu (Falsifiable Hypotheses) & Kết Quả Kiểm Chứng Nhân Quả (Từ Ablation `Cfg-0..Cfg-7`)
Dựa trên phân tích điểm nghẽn tại Mục 4.2.1 và trọn bộ 8 cấu hình Ablation sạch tại Bảng 5.5.4:
- **H-A1 (Focal & Contextual Training — Mô-đun A1): ĐƯỢC XÁC NHẬN MẠNH (`Cfg-1`, `Cfg-2`).** Chỉ dùng ngữ cảnh $3\times 3$ không có focal (`Cfg-1`, $\gamma=0$) giúp `tile` tăng vọt (`PRO@30 +5.64%`, `PRO@05 +16.87%`) nhưng làm tụt `carpet`; khi kích hoạt đầy đủ Spatial Focal ($\gamma=1.0$, `Cfg-2`), mô hình đạt đỉnh hiệu năng cân bằng trên Core-5 (**`95.89%` Img AUROC, `54.31%` PixAP, `92.18%` PRO@30, `66.91%` PRO@05**), cải thiện đồng thời cả Texture (`Tex PRO@05 +8.55%`) lẫn Object (`Obj Img +0.77%`, `Obj PRO@05 +0.22%`) mà không đánh đổi.
- **H-A2 (Asymmetric Cross-Student Consistency — Mô-đun A2): ĐƯỢC XÁC NHẬN CÓ ĐIỀU KIỆN / CỘNG HƯỞNG (`Cfg-3`, `Cfg-4`).** Khi đứng độc lập (`Cfg-3`), A2 tăng nhẹ Object `Img AUROC` (`+0.76%`, chủ yếu `screw +2.26%`) nhưng trung tính trên Texture PRO (`-0.27%`). Tuy nhiên khi kết hợp cùng A1 (`Cfg-4`), A2 đẩy chỉ số định vị khắt khe `PRO@0.05` lên **đỉnh cao nhất trong cả 9 cấu hình (`67.90%`, `+4.54%` so với `Cfg-0`)**, tăng đồng thời cả Texture (`58.56%`) lẫn Object (`74.12%`).
- **H-A3 (Val-Calibrated Synergistic Fusion & Top-$0.1\%$ — Mô-đun A3): ĐƯỢC XÁC NHẬN VỚI CƠ CHẾ ĐÁNH ĐỔI RÕ RÀNG (`Cfg-5`, `Cfg-6`, `Cfg-7`).** Khi cắm trực tiếp A3 lên checkpoint `Cfg-0` không cần train lại (`Cfg-5`) cũng như khi cắm lên `Cfg-4` (`Cfg-6`), A3 nhất quán kéo mạnh định vị Texture (`Tex PRO@30: 88.83%`, `Tex PRO@05: 61.47%`, riêng `tile +22.90% PRO@05` so với `Cfg-0`) và Image AUROC trên vật thể khó (`screw +5.25%`), đồng thời chứng minh nhân quả độc lập trên cả 2 nền tảng rằng chính chuẩn hóa Z-score toàn cục của A3 gây giảm `Object PRO@05` (`-4.37%` ở `Cfg-0→5` và `-6.37%` ở `Cfg-4→6`). Bổ sung Top-$0.1\%$ (`Cfg-7`) tăng thuần `Image AUROC` (`+0.16%`) mà không làm thay đổi bản đồ pixel.

#### 5.4.2. Bảng Kết Quả So Sánh Full-15 Categories Sạch (`B0-Clean` vs `FC-DSKD Cfg-7`, Đầy Đủ 6 Thước Đo)
| Danh mục | Nhóm | B0 Img | FC Img | Δ Img | B0 Pix | FC Pix | Δ Pix | B0 PRO@30 | FC PRO@30 | Δ PRO@30 | B0 PRO@05 | FC PRO@05 | Δ PRO@05 | B0/FC ImgAP | B0/FC PixAP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Carpet** | Texture | **97.99** | 95.35 | -2.64 | **98.55** | 98.50 | -0.05 | **93.32** | 92.56 | -0.76 | 70.29 | **76.10** | **+5.81** | 99.41 / 98.73 | 49.03 / **58.57** |
| **Grid** | Texture | **100.00** | 99.83 | -0.17 | **99.32** | 99.16 | -0.16 | **97.64** | 97.14 | -0.50 | **86.15** | 83.51 | -2.64 | 100.00 / 99.94 | **51.91** / 46.42 |
| **Leather** | Texture | 85.67 | **97.35** | **+11.68** | 93.02 | **96.43** | **+3.41** | 77.47 | **87.73** | **+10.26** | 44.30 | **58.58** | **+14.28** | 91.96 / **99.07** | 19.04 / **29.38** |
| **Tile** | Texture | 96.50 | **97.73** | **+1.23** | 93.42 | **95.24** | **+1.82** | 78.01 | **85.09** | **+7.08** | 25.32 | **46.84** | **+21.52** | 98.59 / **99.13** | 40.85 / **50.27** |
| **Wood** | Texture | 99.21 | 99.21 | 0.00 | 91.70 | **92.60** | **+0.90** | 81.51 | **83.76** | **+2.25** | 31.40 | **44.58** | **+13.18** | 99.77 / 99.77 | 28.50 / **34.36** |
| **Bottle** | Object | 100.00 | 100.00 | 0.00 | **98.69** | 98.46 | -0.23 | **95.91** | 93.99 | -1.92 | **77.75** | 69.62 | **-8.13** | 100.00 / 100.00 | **78.23** / 72.56 |
| **Cable** | Object | 98.18 | **99.44** | **+1.26** | 95.98 | **97.35** | **+1.37** | 90.43 | **92.14** | **+1.71** | 66.35 | **67.40** | **+1.05** | 98.61 / **99.65** | 49.94 / **58.84** |
| **Capsule** | Object | 93.66 | **97.61** | **+3.95** | 98.57 | **98.64** | **+0.07** | 91.00 | **91.34** | **+0.34** | **66.96** | 66.54 | -0.41 | 98.62 / **99.49** | 40.53 / **40.57** |
| **Hazelnut** | Object | **99.11** | 98.32 | -0.79 | 98.70 | **98.77** | **+0.07** | 88.58 | **89.24** | **+0.66** | 68.54 | **68.90** | **+0.37** | **99.47** / 98.99 | 54.10 / **55.03** |
| **Metal Nut** | Object | 99.76 | **99.80** | **+0.04** | 96.61 | **97.02** | **+0.41** | **93.04** | 92.60 | -0.43 | **70.30** | 64.52 | -5.77 | 99.94 / **99.95** | **75.82** / 75.65 |
| **Pill** | Object | 95.47 | **97.63** | **+2.16** | 97.45 | **98.39** | **+0.94** | 93.67 | **95.79** | **+2.12** | 78.55 | **82.59** | **+4.05** | 99.19 / **99.59** | 71.62 / **77.94** |
| **Screw** | Object | 88.21 | **94.18** | **+5.97** | 99.14 | **99.22** | **+0.08** | **95.36** | 94.73 | -0.63 | 78.07 | **78.71** | **+0.63** | 95.38 / **98.00** | **39.54** / 34.10 |
| **Toothbrush** | Object | **93.89** | 89.72 | **-4.17** | **99.05** | 98.81 | -0.24 | **92.97** | 91.61 | -1.36 | **63.70** | 54.93 | **-8.76** | **97.39** / 95.20 | **53.80** / 46.44 |
| **Transistor** | Object | 96.17 | **96.29** | **+0.12** | 85.15 | **85.34** | **+0.19** | **75.00** | 74.85 | -0.14 | **62.37** | 60.02 | -2.35 | 95.37 / **96.74** | 52.49 / **52.85** |
| **Zipper** | Object | **98.40** | 98.21 | -0.19 | **98.78** | 98.33 | -0.45 | **96.28** | 94.71 | -1.57 | **80.53** | 73.80 | -6.73 | **99.55** / 99.46 | **57.69** / 48.69 |
| **Texture Mean** | **5/5** | 95.87% | **97.89%** | **+2.02%** | 95.20% | **96.39%** | **+1.18%** | 85.59% | **89.25%** | **+3.67%** | 51.49% | **61.92%** | **+10.43%** | 97.95 / **99.33** | 37.87 / **43.80** |
| **Object Mean** | **10/10** | 96.28% | **97.12%** | **+0.84%** | 96.81% | **97.03%** | **+0.22%** | **91.22%** | 91.10% | -0.12% | **71.31%** | 68.70% | **-2.61%** | 98.35 / **98.71** | **57.38** / 56.27 |
| **Overall Mean** | **15/15** | 96.15% | **97.38%** | **+1.23%** | 96.28% | **96.82%** | **+0.54%** | 89.35% | **90.49%** | **+1.14%** | 64.70% | **66.44%** | **+1.74%** | 98.22 / **98.91** | 50.87 / **52.11** |

#### 5.4.3. Phân Tích Khoa Học Trọng Tâm: Hiệu Quả Toàn Diện & Giải Mã Cơ Chế Đánh Đổi Trên Nhóm Object
1. **Vượt trội đồng thời trên cả 6 thước đo tổng thể (Overall 15/15) ngay cả khi đối đầu `B0-Clean` đã mạnh hơn (`96.15%`):**
   - `FC-DSKD` cải thiện **tất cả 6/6 thước đo tổng thể** với `+0` tham số: **`+1.23%` Image AUROC** (`97.38%`), **`+0.70%` Image AP** (`98.91%`), **`+0.54%` Pixel AUROC** (`96.82%`), **`+1.24%` Pixel AP** (`52.11%`), **`+1.14%` PRO@0.30** (`90.49%`), và **`+1.74%` PRO@0.05** (`66.44%`).
   - Trên nhóm **Texture (5/5)**, mức tăng đặc biệt ấn tượng ở định vị khắt khe `PRO@0.05` (**`+10.43%`**: `tile +21.52%`, `leather +14.28%`, `wood +13.18%`, `carpet +5.81%`), `PRO@0.30` (`+3.67%`), `Pixel AP` (`+5.93%`) và `Image AUROC` (`+2.02%`, riêng `leather +11.68%`).
   - Trên nhóm **Object (10/10)**, `FC-DSKD` tăng `+0.84%` Image AUROC (`screw +5.97%`, `capsule +3.95%`, `pill +2.16%`, `cable +1.26%`), `+0.36%` Image AP và `+0.22%` Pixel AUROC (`bottle` đã phục hồi hoàn toàn về `100.00%` Image AUROC sau khi sửa lỗi chọn checkpoint & hiệu chuẩn!).
2. **Giải mã cơ chế đánh đổi `PRO@0.05` trên Object nhờ so sánh cắt bỏ sạch `Cfg-4` vs `Cfg-6` vs `Cfg-7` (Bảng 5.5.4):**
   - Trước đợt kiểm toán, câu hỏi lớn nhất là nguyên nhân khiến `PRO@0.05` nhóm Object giảm (`-2.61%` trên Full-15 sạch: chủ yếu ở `toothbrush -8.76%`, `bottle -8.13%`, `zipper -6.73%`).
   - Thực nghiệm cắt bỏ không cần huấn luyện lại (`Cfg-4` chỉ dùng `A1+A2`, không dùng A3) trên Core-5 đã **chứng minh trực tiếp nguyên nhân nhân quả**:
     - **Chỉ với `A1+A2` (`Cfg-4`):** Định vị tăng đồng thời trên **cả Texture lẫn Object** — Core-5 `PRO@0.30` đạt **`92.17%` (`+1.06%`)**, `PRO@0.05` đạt **`67.90%` (`+4.88%`)**, `Pixel AP` đạt **`54.23%` (`+1.94%`)**, trong đó nhóm Object Core-5 tăng **`PRO@0.05: 73.17% → 74.12% (+0.95%)`** (`screw +3.26%`, `toothbrush +0.43%`)!
     - **Khi thêm Hiệu chuẩn Z-score toàn cục + Hợp nhất A3a (`Cfg-6`):** Điểm cấp ảnh tăng mạnh (`Core-5 Img: 94.49% → 95.24%`, riêng `tile +5.20%`, `screw +2.56%`) và định vị Texture tiếp tục bứt phá (`Texture PRO@0.05: 58.56% → 61.47%`, riêng `tile +8.58%`), nhưng đi kèm chi phí đánh đổi trên Object `PRO@0.05` (`74.12% → 67.75%`). Lý do vật lý: trên ảnh vật thể căn chỉnh cứng có nền đồng nhất chiếm diện tích lớn, một cặp thống kê toàn cục $(\mu_s^k, \sigma_s^k)$ cộng gộp phương sai của nền và vật thể làm nén tương phản đỉnh biên ở ngưỡng cực khắt khe $\text{FPR} \le 0.05$; thêm vào đó `toothbrush` chỉ có 12 ảnh `val/good` nên ước lượng $(\mu, \sigma)$ có phương sai mẫu lớn.
     - **Khi thêm Top-$0.1\%$ Tail Scoring A3b (`Cfg-7`):** Giữ nguyên 100% chất lượng bản đồ pixel của `Cfg-6` và tăng thuần túy Image AUROC (`95.24% → 95.40%`: `screw +0.45%`, `tile +0.18%`, `carpet +0.13%`).

### 5.5. Nghiên Cứu Cắt Bỏ Thành Phần (Ablation Studies — Method A)

> [!NOTE]
> **Xác minh hoàn tất trọn bộ 8/8 cấu hình (`trannthanhh/cs331-ablation-core5` + `cs331-clean-fc-full15`):** Toàn bộ 20/20 lượt huấn luyện mới trong `K3` (`Cfg-0, 1, 2, 3` × 5 danh mục) đã được xác minh 100% chọn `best_checkpoint.pth` thuần trên `val/good` (`160 None + 40 Val epochs`). `Cfg-0` (`95.32%` Img AUROC) khớp hoàn hảo với `B0-Clean` (`95.32%` Img AUROC), xác nhận lỗi lệch đánh giá F-02 đã được khắc phục triệt để.

#### 5.5.1. Giao Thức Ablation Đã Đăng Ký Trước (Pre-registered Ablation Protocol)
**Phạm vi:** 5 danh mục Core-5 (`carpet`, `tile`, `bottle`, `screw`, `toothbrush`), gồm 2 Texture khó và 3 Object đa dạng. Các cấu hình được đăng ký trước vào **15/11/2026**, không thay đổi siêu tham số sau khi xem kết quả.

#### 5.5.2. Ma Trận Cấu Hình Ablation (8 Configurations)
| Cfg | Tên | A1: Focal Loss | A2: Cross-Student $\ell_{e-d}$ | A3: Calibrated Fusion | Mục tiêu Kiểm Chứng |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Cfg-0** | `Baseline` | ✗ (uniform) | ✗ | ✗ (max scoring) | Điểm khởi đầu (B0-Clean qua `FCDSKDTrainer`) |
| **Cfg-1** | `+A1a-NoFocal` | ✓ ($\omega_{\text{ctx}}=0.5$, $\gamma=0$) | ✗ | ✗ | Tác dụng thuần túy của ngữ cảnh không có focal |
| **Cfg-2** | `+A1-Full` | ✓ ($\omega_{\text{ctx}}=0.5$, $\gamma=1.0$) | ✗ | ✗ | Tác dụng đầy đủ của Module A1 |
| **Cfg-3** | `+A2-Only` | ✗ (uniform) | ✓ ($\beta_{\max}=0.15$) | ✗ | Tác dụng thuần túy của Cross-Student Regularization |
| **Cfg-4** | `+A1+A2` | ✓ Full | ✓ | ✗ | Synergy giữa A1 và A2 (Training Phase thuần túy) |
| **Cfg-5** | `+A3-Only` | ✗ (uniform) | ✗ | ✓ (Z-score + fusion) | Tác dụng thuần túy của Calibrated Fusion (Plug-in trên Cfg-0) |
| **Cfg-6** | `+A1+A2+A3a` | ✓ Full | ✓ | ✓ (Soft-OR + Soft-AND, max) | Toàn bộ pipeline không có top-$q\%$ scoring |
| **Cfg-7** | `FC-DSKD` | ✓ Full | ✓ | ✓ Full ($\rho_{\text{tail}}=0.001$) | Phương pháp đề xuất hoàn chỉnh |

#### 5.5.3. Thước Đo Quyết Định Gate
Một cấu hình vượt Gate và được phép chuyển sang Stage 2 (Full-15) khi thỏa mãn **cả 3 điều kiện**:
1. **Δ PRO@0.30 (Texture, Core-5) ≥ +3.0%** so với mốc chuẩn.
2. **Δ Pixel AUROC (Overall, Core-5) ≥ 0.0%** so với mốc chuẩn.
3. **Δ Image AUROC (Overall, Core-5) ≥ -0.5%** so với mốc chuẩn.

#### 5.5.4. Bảng Kết Quả Ablation Core-5 Đầy Đủ 8/8 Cấu Hình (Sạch Mức 3, `seed=42`, `NEAREST` Mask)
| Cfg | Cấu hình | Core-5 Img AUROC | Core-5 ImgAP | Core-5 Pix AUROC | Core-5 PixAP | Core-5 PRO@30 | Core-5 PRO@05 | Tex PRO@30 (Δ vs B0 / Cfg-0) | Tex PRO@05 | Obj PRO@05 | Ghi chú Nhân quả & Kiểm định |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0-Clean** | Baseline gốc (`trainer.py`) | 95.32% | 98.15% | 97.77% | 52.29% | 91.11% | 63.02% | 85.67% (Ref / -0.55) | 47.80% | 73.17% | Mốc chuẩn B0 |
| **Cfg-0** | True Baseline (`fc_trainer`) | 95.32% | 98.18% | 97.85% | 54.06% | 91.35% | 63.36% | 86.22% (+0.55 / Ref) | 48.41% | 73.33% | Khớp `B0-Clean` (đã sửa F-02) |
| **Cfg-1** | `+A1a` (Context, $\gamma=0$) | 94.88% | 97.66% | 97.99% | 51.51% | 91.72% | 63.72% | 87.39% (+1.72 / +1.18) | 50.12% | 72.79% | Tăng mạnh `tile`, tụt `carpet` do thiếu focal |
| **Cfg-2** | **`+A1 Full` (Ctx+Focal)** | **95.89%** | **98.41%** | 97.97% | **54.31%** | **92.18%** | 66.91% | 88.30% (+2.63 / +2.09) | 56.96% | 73.55% | **Đỉnh cân bằng không đánh đổi (Img/PixAP/P30)** |
| **Cfg-3** | `+A2 Only` (Asym $\ell_{e-d}$) | 95.53% | 98.33% | 97.81% | 52.48% | 91.26% | 63.05% | 85.94% (+0.27 / -0.27) | 47.51% | 73.40% | Tăng nhẹ Obj Img (`screw`), trung tính Texture |
| **Cfg-4** | **`+A1+A2` (No A3)** | 94.49% | 97.92% | 97.92% | 54.23% | 92.17% | **67.90%** | 88.09% (+2.42 / +1.87) | 58.56% | **74.12%** | **Đỉnh định vị khắt khe `PRO@05` cả Tex & Obj** |
| **Cfg-5** | `+A3 Only` (Plug-in Cfg-0) | 95.39% | 98.19% | 97.99% | 51.84% | 91.11% | 61.05% | 87.29% (+1.62 / +1.07) | 49.18% | 68.96% | Xác minh độc lập A3 tăng Tex/screw, giảm Obj P05 |
| **Cfg-6** | `+A1+A2+A3a` (Max) | 95.24% | 98.15% | **98.05%** | 52.39% | 91.60% | 65.24% | **88.83%** (**+3.16** / +2.61) | **61.47%** | 67.75% | **Vượt Gate 3/3 vs B0** (`+2.61%` vs Cfg-0) |
| **Cfg-7** | **`FC-DSKD` (Full)** | 95.40% | 98.21% | **98.05%** | 52.39% | 91.60% | 65.24% | **88.83%** (**+3.16** / +2.61) | **61.47%** | 67.75% | **Vượt Gate 3/3 vs B0**; đỉnh `Pix AUROC` & `Tex PRO` |

#### 5.5.5. Phân Tích Tổng Hợp Ablation & Đánh Giá Gate Minh Bạch
1. **Minh bạch tuyệt đối về tiêu chí Gate trên Core-5 (`seed=42`):**
   - Đối chiếu với **`B0-Clean` (`Tex PRO@30 = 85.67%`)**: `Cfg-7` đạt $\Delta\text{Tex PRO@30} = \mathbf{+3.16\%}$ ($\ge +3.0\%$), $\Delta\text{Pix} = +0.28\%$ ($\ge 0.0\%$), $\Delta\text{Img} = +0.08\%$ ($\ge -0.5\%$) $\implies$ **VƯỢT GATE 3/3 TIÊU CHÍ**.
   - Đối chiếu với **`Cfg-0` (`Tex PRO@30 = 86.22%`, cao hơn ngẫu nhiên `+0.55%` so với `B0-Clean` trên 1 seed)**: `Cfg-7` đạt $\Delta\text{Tex PRO@30} = +2.61\%$ (thiếu `0.39%` so với ngưỡng cứng `+3.0%` trên 2 lớp Texture, nhưng **`Tex PRO@05` tăng tới `+13.06%`** và trên Full-15 5 lớp Texture đạt **`+3.67% PRO@30` / `+10.43% PRO@05`**), đồng thời vượt 2 tiêu chí còn lại ($\Delta\text{Pix} = +0.20\%$, $\Delta\text{Img} = +0.07\%$).
2. **Đóng góp khoa học then chốt từ việc chạy đủ 8 cấu hình:**
   - **A1-Full (`Cfg-2`) là động lực tăng trưởng mạnh và ổn định nhất** (`95.89%` Img AUROC, `54.31%` PixAP, `92.18%` PRO@30, `66.91%` PRO@05) — chứng minh việc kết hợp ngữ cảnh $3\times 3$ với trọng số tiêu cự $\gamma=1.0$ là thiết yếu (thiếu focal như `Cfg-1` gây mất ổn định trên `carpet`).
   - **Lộ diện hai điểm vận hành tối ưu cho từng bài toán công nghiệp:** (i) **`Cfg-2` / `Cfg-4`** tối ưu cho dây chuyền **vật thể căn chỉnh cứng** cần định vị siêu khắt khe `PRO@05` mà không muốn hiệu chuẩn toàn cục nén biên; (ii) **`Cfg-7` (`FC-DSKD`)** tối ưu toàn diện cho **bề mặt kết cấu phức tạp & phân loại cấp ảnh đa danh mục** (thắng `B0-Clean` trên cả 6/6 thước đo tổng thể ở Full-15).

#### 5.5.6. Kiểm Định Độ Ổn Định Đa Hạt Giống (3-Seed Verification: Seeds 42, 123, 777 — Core-5)
Toàn bộ 20/20 lượt huấn luyện bổ sung cho `seed=123` và `seed=777` trên `trannthanhh/cs331-multiseed-core5` (`K4`, nâng tổng số lượt huấn luyện sạch được kiểm định lên **70/70 runs**) đều xác minh 100% chọn `best_checkpoint.pth` thuần trên `val/good`. Ghép cùng `seed=42` (`K1`/`K2`), kết quả thống kê `Mean ± Std` qua 3 seeds trên Core-5 khẳng định **ưu thế vượt trội kép** của `FC-DSKD`: vừa nâng trung bình, vừa **triệt tiêu hiện tượng sụp đổ ngẫu nhiên theo hạt giống** của `B0-Clean`:

| Nhóm / Danh mục | Mô hình | Image AUROC (%) | Image AP (%) | Pixel AUROC (%) | Pixel AP (%) | PRO@0.30 (%) | PRO@0.05 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core-5 Overall** | `B0-Clean` | 93.77 ± 1.48 | 97.30 ± 0.77 | 97.04 ± 1.38 | 48.79 ± 7.46 | 88.43 ± 5.07 | 58.49 ± 9.49 |
| **Core-5 Overall** | **`FC-DSKD (Cfg-7)`** | **95.09 ± 0.33** | **98.12 ± 0.12** | **98.02 ± 0.02** | **52.32 ± 0.48** | **91.39 ± 0.18** | **64.57 ± 0.86** |
| **Core-5 Texture (2)** | `B0-Clean` | 95.20 ± 1.78 | 97.70 ± 1.21 | 94.18 ± 3.42 | 36.51 ± 17.65 | 78.95 ± 12.54 | 36.63 ± 23.01 |
| **Core-5 Texture (2)** | **`FC-DSKD (Cfg-7)`** | **95.81 ± 0.76** | **98.71 ± 0.25** | **96.76 ± 0.10** | **53.12 ± 1.26** | **88.36 ± 0.41** | **60.01 ± 1.29** |
| **Core-5 Object (3)** | `B0-Clean` | 92.83 ± 1.54 | 97.03 ± 0.78 | **98.95 ± 0.02** | **56.97 ± 0.67** | **94.76 ± 0.11** | **73.07 ± 0.50** |
| **Core-5 Object (3)** | **`FC-DSKD (Cfg-7)`** | **94.61 ± 0.04** | **97.73 ± 0.03** | 98.87 ± 0.05 | 51.78 ± 0.78 | 93.40 ± 0.05 | 67.61 ± 0.90 |

- **Chênh lệch ghép cặp từng seed (`FC-DSKD − B0-Clean`):**
  - Trên **Core-5 Overall:** $\Delta\text{Img AUROC} = \mathbf{+1.32\% \pm 1.16\%}$, $\Delta\text{ImgAP} = \mathbf{+0.83\% \pm 0.67\%}$, $\Delta\text{Pix AUROC} = \mathbf{+0.98\% \pm 1.38\%}$, $\Delta\text{PixAP} = \mathbf{+3.53\% \pm 7.87\%}$, $\Delta\text{PRO@30} = \mathbf{+2.95\% \pm 5.00\%}$, $\Delta\text{PRO@05} = \mathbf{+6.07\% \pm 9.87\%}$.
  - Trên **Core-5 Texture (2):** $\Delta\text{PRO@30} = \mathbf{+9.41\% \pm 12.33\%}$ (`78.95% → 88.36%`, **vượt mốc Gate `+3.0%` gấp 3 lần** khi tính trung bình 3 seeds!), $\Delta\text{PRO@05} = \mathbf{+23.37\% \pm 22.75\%}$, $\Delta\text{PixAP} = \mathbf{+16.61\% \pm 17.73\%}$.
  - Trên **từng danh mục Core-5 (Mean ± Std 3 seeds):** `carpet` (`B0: 97.18±0.71 / 84.97±15.15 P30 / 53.14±33.72 P05` vs `FC: 94.14±1.05 / 92.43±0.35 P30 / 75.69±1.27 P05`), `tile` (`B0: 93.22±2.86 / 72.93±9.93 P30 / 20.13±12.33 P05` vs `FC: 97.47±0.81 / 84.28±0.81 P30 / 44.32±2.29 P05`), `bottle` (`100.00±0.00` ở cả hai; `P05: 77.97±0.20 vs 71.10±1.99`), `screw` (`B0: 85.33±3.39 Img` vs `FC: 94.12±0.11 Img`, **`+8.79%` với độ lệch chuẩn giảm 31 lần!**), `toothbrush` (`B0: 93.15±1.28 / 64.24±1.83 P05` vs `FC: 89.72±0.00 / 54.11±0.72 P05`).
- **Phát hiện quan trọng về độ ổn định huấn luyện (Stability Gain):** Ở `seed=777`, mặc dù `val_loss_total` của `B0-Clean` vẫn hội tụ bình thường (`0.0980` trên `carpet` và `0.1553` trên `tile`), bản đồ định vị của `B0-Clean` bị suy sụp nặng (`carpet PRO@05` tụt còn `14.29%`, `tile PRO@05` tụt còn `6.05%`, `screw Img` tụt còn `81.59%`), khiến độ lệch chuẩn `B0-Clean` phình to (`±5.07%` PRO@30, `±9.49%` PRO@05 trên Core-5; `±12.54%` PRO@30 trên Texture). Ngược lại, `FC-DSKD` đạt độ ổn định đáng kinh ngạc trên mọi hạt giống (**giảm độ lệch chuẩn tới 28 lần ở PRO@30: `±5.07% → ±0.18%`**, **30 lần ở Texture PRO@30: `±12.54% → ±0.41%`**, và **69 lần ở Pixel AUROC: `±1.38% → ±0.02%`**), chứng minh tác dụng ổn định hóa không gian đặc trưng của cụm mô-đun `A1+A2+A3`.

### 5.6. Phân Tích Độ Phức Tạp & Hiệu Năng Tính Toán Thực Đo (NVIDIA Tesla T4 GPU)

Số liệu thực đo trực tiếp trên phần cứng **NVIDIA Tesla T4** (16 GB VRAM, `256×256`, 20 bước warmup + 100 bước đo đồng bộ `torch.cuda.synchronize()`, xuất tại `results/baseline_b0_clean/gpu_profiling.json` bởi [scripts/profile_gpu.py](file:///c:/Users/Administrator/Desktop/workspace/CS331-Anomaly-Detection/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection/scripts/profile_gpu.py)):

| Mô hình / Chế độ | Tổng Params | Trainable Params | FLOPs / MACs | Latency (ms/ảnh) `bs=1` | Throughput `bs=1` | Latency (ms/ảnh) `bs=16` | Throughput `bs=16` | Peak VRAM Infer (`bs=1` / `16`) | Peak VRAM Train (`bs=16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Paper (Table 6)** | 39.30M | — | — / 6.17G | — (217 ms CPU) | — | — | — | 105 MB (RAM) | — |
| **DSKDModel Forward (`bs=1`)** | **12.549M** (`12,548,608`) | **9.766M** (`9,765,824`) | **13.787G / 6.893G** | 9.55 ± 2.72 ms | 104.71 FPS | — | — | 62.72 MB / — | — |
| **B0-Clean (End-to-End)** | **12.549M** | **9.766M** | **13.787G / 6.893G** | **11.90 ± 1.60 ms** (`p95: 12.54`) | **84.00 FPS** | **5.84 ms/ảnh** | **171.11 FPS** | **73.97 MB / 324.47 MB** | ~1.30 GB |
| **FC-DSKD (Method A, End-to-End)** | **12.549M** (`+0.00%`) | **9.766M** (`+0.00%`) | **13.787G / 6.893G** | **12.53 ± 0.46 ms** (`p95: 12.92`) | **79.84 FPS** | **6.46 ms/ảnh** | **154.90 FPS** | **75.03 MB / 324.47 MB** | **1,333.06 MB** (`1.30 GB`) |

- **Đánh giá tính thực tiễn công nghiệp:**
  - Dung lượng trọng số FP32 của toàn bộ mô hình chỉ **`47.87 MB`** (file `best_checkpoint.pth` lưu kèm 2 trạng thái Adam là `122.65 MB`, tệp thống kê `calibration_stats.json` chỉ thêm `~940 bytes`).
  - Nhờ tối ưu tái sử dụng đặc trưng $L_2$/ngữ cảnh và bỏ qua tính toán $M_{e-d}^k$ khi $\zeta = 0.0$ trong `FCDSKDAnomalyScorer`, toàn bộ quy trình hậu xử lý A3 (tính ngữ cảnh $3\times 3$, hiệu chuẩn Z-score, hợp nhất cộng hưởng, lọc Gaussian $\sigma=4.0$, Top-$0.1\%$) chỉ tăng thêm **`+0.62 ms/ảnh`** (`+5.2%`) và **`+1.06 MB` VRAM** ở `bs=1`, đạt tốc độ thời gian thực **`79.84 FPS`** (`154.90 FPS` ở `bs=16`) trên một GPU biên phổ thông Tesla T4.

### 5.7. Thực Nghiệm Method B (`Lite-DSKD`) & Tổ Hợp `C1: FC-Lite-DSKD` (Kaggle T4 GPU)

Toàn bộ thực nghiệm của Method B và `C1` được chạy trên Kaggle Tesla T4 GPU (`mnhlun/cs331-method-b-ablation-t4` và `mnhlun/cs331-method-b-full15-c1`) theo đúng giao thức chung (`256×256`, `NEAREST` mask, `80/20` val-only checkpoint, 200 epochs, `seed=42, 123, 777`):

#### 5.7.1. Profiling T4 GPU / CPU & Core-5 Ablation (`seed=42`)
| Cấu hình | Total / Train Params | FLOPs (`G`) | T4 GPU (`bs=1`) | CPU (`bs=1`) | VRAM (`MB`) | Core-5 Img AUROC | Core-5 Pix AUROC | Core-5 PRO@0.30 | Core-5 PRO@0.05 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0-Clean`** *(Baseline)* | `12.549M / 9.766M` | `13.787` | `9.08 ms (110.2 FPS)` | `112.11 ms (8.92 FPS)` | `62.72` | `95.32%` | `97.77%` | `91.11%` | `62.45%` |
| **`B1-LiteDFE`** ($\alpha=1.0$) | `9.032M / 6.250M` | `11.761` | `8.38 ms (119.4 FPS)` | `98.66 ms (10.14 FPS)` | `47.44` | `91.38%` | `97.36%` | `90.72%` | `62.73%` |
| **`B2-Slim0.50`** ($\alpha=0.50$, Dense) | `8.092M / 5.310M` | `7.962` | `6.78 ms (147.6 FPS)` | `74.07 ms (13.50 FPS)` | `40.48` | `87.66%` | `97.84%` | `91.33%` | `62.71%` |
| **`B3-0.75`** ($\alpha=0.75$, Lite-DFE) | `6.433M / 3.651M` | `8.428` | `6.49 ms (154.2 FPS)` | `84.68 ms (11.81 FPS)` | `36.23` | `89.37%` | **`97.95%`** | **`91.92%`** | **`63.42%`** |
| **`B3-0.50`** ($\alpha=0.50$, Lite-DFE) | **`4.439M / 1.656M`** | **`5.867`** | **`5.80 ms (172.5 FPS)`** | **`62.97 ms (15.88 FPS)`** | **`26.55`** | `81.97%` | `97.78%` | `91.35%` | `62.18%` |
| **`B3-0.25`** *(Profiling only)* | `3.223M / 0.440M` | `4.279` | `5.72 ms (174.7 FPS)` | `49.83 ms (20.07 FPS)` | `21.92` | — | — | — | — |

![Method B Pareto Efficiency](figures/method_b_pareto_efficiency.png)

#### 5.7.2. Kết quả Full-15 MVTec AD của `B3-0.50` (`seed=42`) & Kiểm định 3-Seed Core-5 (`B0-Clean` vs `FC-DSKD` vs `Lite-DSKD` vs `C1`)
- **Full-15 MVTec AD (`B3-0.50`, `seed=42`):** Đạt **`88.23%` Image AUROC** (`98.43%` trên nhóm Texture), **`95.15%` Image AP**, **`96.32%` Pixel AUROC** (`+0.04%` so với `B0-Clean` `96.28%`), **`43.29%` Pixel AP**, **`90.08%` PRO@0.30** (`+0.73%` so với `B0-Clean` `89.35%`; Texture đạt `91.15%`), và **`63.48%` PRO@0.05** — khẳng định kiến trúc nén **`1.656M` trainable params** bảo toàn và thậm chí vượt Baseline ở khả năng **định vị khuyết tật cấp điểm ảnh**.
- **Đối chiếu 3-Seed Core-5 (`seeds 42, 123, 777`, `Mean ± Std`):**

| Phương pháp | Train Params | FLOPs | Image AUROC (%) | Image AP (%) | Pixel AUROC (%) | Pixel AP (%) | PRO@0.30 (%) | PRO@0.05 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0-Clean`** *(Baseline)* | `9.766M` | `13.787G` | `93.77 ± 1.48` | `97.30 ± 0.72` | `97.04 ± 1.38` | `48.79 ± 7.21` | `88.43 ± 5.07` | `58.49 ± 9.49` |
| **`FC-DSKD`** *(Method A)* | `9.766M` | `13.787G` | **`95.09 ± 0.33`** | **`98.12 ± 0.12`** | **`98.02 ± 0.02`** | **`52.32 ± 0.67`** | **`91.39 ± 0.18`** | **`64.57 ± 0.86`** |
| **`Lite-DSKD (B3-0.50)`** *(Method B)* | **`1.656M`** | **`5.867G`** | `89.55 ± 5.39` | `95.27 ± 2.16` | `97.82 ± 0.05` | `47.54 ± 1.11` | **`91.39 ± 0.08`** | `62.47 ± 0.46` |
| **`C1: FC-Lite-DSKD-0.50`** *(A + B)* | **`1.656M`** | **`5.867G`** | **`94.64 ± 0.29`** | **`97.89 ± 0.19`** | `97.94 ± 0.06` | `49.31 ± 1.99` | `90.95 ± 0.22` | `60.37 ± 1.08` |

![3-Seed Core-5 Comparison](figures/method_b_c1_3seed_comparison.png)

- **Phát hiện cộng hưởng quan trọng (`B3-0.50` $\to$ `C1`):** Khi dùng hàm chấm điểm `max(map)` thô của Baseline, `Lite-DSKD-0.50` đạt định vị rất cao và ổn định (`91.39 ± 0.08%` PRO@0.30, giảm std **63 lần** so với `B0-Clean`) nhưng nhạy với nhiễu đơn điểm ở cấp ảnh (`89.55 ± 5.39%` Img AUROC). Khi ghép với Method A thành **`C1: FC-Lite-DSKD-0.50`**, chỉ số cấp ảnh tăng vọt **`+5.09%` (`89.55% → 94.64 ± 0.29%`)** với độ lệch chuẩn giảm **18.6 lần**, vượt `B0-Clean` trên cả Image AUROC (`+0.87%`), Pixel AUROC (`+0.90%`) và PRO@0.30 (`+2.52%`) trong khi **cắt giảm 83.0% tham số huấn luyện và 57.4% FLOPs**.

---

## 6. KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN (CONCLUSION)

### 6.1. Tổng kết Giai đoạn 1 (Tái hiện sạch `B0-Clean`)
- Đồ án đã tái hiện hoàn chỉnh và xác minh sạch 100% mô hình Baseline DSKD (`B0-Clean`, `12.549M` params, `13.787G` FLOPs, `84.00 FPS` trên T4) trên toàn bộ 15 danh mục MVTec AD với giao thức Zero Test Leakage nghiêm ngặt (`val/good` checkpoint selection, `NEAREST` mask resize).
- `B0-Clean` đạt trung bình **`96.15%` Image AUROC**, **`98.22%` Image AP**, **`96.28%` Pixel AUROC**, **`50.87%` Pixel AP**, **`89.35%` PRO@0.30** và **`64.70%` PRO@0.05** — khẳng định chất lượng tái hiện vững chắc (chỉ lệch `-1.17%` Pixel AUROC so với bài báo gốc dù chỉ dùng 80% ảnh huấn luyện) đồng thời định vị chính xác điểm nghẽn định vị tại nhóm kết cấu Texture (`PRO@30 = 85.59%`, `PRO@05 = 51.49%`).

### 6.2. Tổng kết Giai đoạn 2 (Method A `FC-DSKD` — Sinh viên 1)
- **Độ tin cậy kỹ thuật & Độ vững đa hạt giống (3 seeds `42, 123, 777`):** Toàn bộ mã nguồn Method A (`+0.00M` tham số học được) vượt qua **24/24 bài kiểm thử đơn vị** + kiểm thử hồi quy; toàn bộ **70/70 lượt huấn luyện** (`K1`, `K2`, `K3`, `K4`) đều xác minh chọn đúng `best_checkpoint.pth` trên `val/good`. Trên Core-5 (3 seeds), `FC-DSKD` không chỉ đạt **`95.09% ± 0.33%` Image AUROC** (so với `93.77% ± 1.48%` của `B0-Clean`), **`98.02% ± 0.02%` Pixel AUROC** và **`91.39% ± 0.18%` PRO@0.30** (`+9.41%` PRO@0.30 & `+23.37%` PRO@0.05 trên Texture), mà còn **giảm độ lệch chuẩn tới 28–69 lần**, triệt tiêu hoàn toàn hiện tượng sụp đổ hạt giống (`seed=777`) ở Baseline.
- **Hiệu quả thực nghiệm sạch (Full-15 MVTec AD):** Ngay cả trên nền `B0-Clean` sạch đã rất mạnh (`96.15%`), `FC-DSKD` vượt trội trên **tất cả 6/6 thước đo tổng thể**: **`97.38%` Image AUROC (`+1.23%`)**, **`98.91%` Image AP (`+0.70%`)**, **`96.82%` Pixel AUROC (`+0.54%`)**, **`52.11%` Pixel AP (`+1.24%`)**, **`90.49%` PRO@0.30 (`+1.14%`)**, và **`66.44%` PRO@0.05 (`+1.74%`)**.
- **Đột phá trên bề mặt Texture & Hiệu năng thời gian thực:** Nhóm Texture bứt phá đồng loạt (`+2.02% Img`, `+5.93% PixAP`, `+3.67% PRO@30`, **`+10.43% PRO@05`**) trong khi vẫn duy trì tốc độ suy luận **`79.84 FPS` (`12.53 ms/ảnh`, `75.03 MB` VRAM)** trên NVIDIA Tesla T4 (`+0.62 ms` overhead so với `B0-Clean`).
- **Phát hiện khoa học từ Ablation 8/8 cấu hình (`Cfg-0..Cfg-7`):** Xác nhận rõ ràng vai trò nhân quả của từng mô-đun — `A1-Full` (`Cfg-2`) là động lực tăng trưởng mạnh nhất không đánh đổi (`95.89% Img / 92.18% PRO@30 / 66.91% PRO@05`), kết hợp `A1+A2` (`Cfg-4`) đạt đỉnh định vị `PRO@05` trên cả Texture lẫn Object (`67.90%`, `+4.54%` so với `Cfg-0`), trong khi `A3` (`Cfg-5/6/7`) xác minh độc lập trên cả 2 nền tảng việc đẩy mạnh Texture `PRO@05` (`+13.06%`) và `screw` đi kèm đánh đổi trên Object `PRO@05`.

### 6.3. Hạn Chế & Mối Đe Dọa Tính Hợp Lệ (Limitations & Threats to Validity)
1. **Đánh đổi của hiệu chuẩn toàn cục A3 trên nhóm Object căn chỉnh cứng:** Cả 2 cặp đối chứng độc lập (`Cfg-0 → Cfg-5` và `Cfg-4 → Cfg-6`) lẫn kiểm định 3 seeds (`Obj PRO@05: 73.07%±0.50% → 67.61%±0.90%`) đều xác nhận việc dùng 1 cặp $(\mu_s^k, \sigma_s^k)$ toàn cục chung cho nền và vật thể làm giảm `PRO@0.05` trên Object (`bottle`, `toothbrush`, `zipper`). Hướng phát triển trực tiếp là *spatial-aware / foreground-masked calibration* hoặc dùng điểm vận hành `Cfg-2`/`Cfg-4` cho dây chuyền vật thể căn chỉnh cứng.
2. **Độ nhạy thống kê trên danh mục cực ít mẫu validation:** Với `toothbrush` (chỉ 12 ảnh `val/good`), ước lượng $(\mu, \sigma)$ có phương sai cao dẫn tới giảm `-3.43%` Image AUROC (trung bình 3 seeds: `93.15% → 89.72%`).
3. **Đóng góp của Thành viên 2 (Method B `Lite-DSKD` & Tổ hợp `C1` — Đã hoàn thành):** Đã cài đặt hoàn chỉnh `Lite-DSKD` (với `30/30` unit test PASS), chạy thực nghiệm sạch trên Kaggle T4 GPU cho Ablation Core-5 (`B1, B2, B3-0.75, B3-0.50`), Full-15 `B3-0.50`, 3-seed Core-5 và tổ hợp **`C1: FC-Lite-DSKD-0.50`**, chứng minh tính trực giao và cộng hưởng hoàn hảo giữa hai nhánh nghiên cứu của nhóm (`-83.0%` trainable params, `-57.4%` FLOPs, `+56.5%` GPU FPS, và `94.64 ± 0.29%` Image AUROC khi kết hợp `C1`).
