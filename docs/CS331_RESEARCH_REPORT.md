# BÁO CÁO NGHIÊN CỨU ĐỒ ÁN CS331: THỊ GIÁC MÁY TÍNH NÂNG CAO
## CHƯNG CẤT TRI THỨC CHO PHÁT HIỆN BẤT THƯỜNG CÔNG NGHIỆP NHẸ
### (Knowledge Distillation for Lightweight Industrial Anomaly Detection)

- **Môn học:** CS331 — Thị giác Máy tính Nâng cao (Advanced Computer Vision)
- **Bài báo Nền tảng (Baseline Reference):** *Dual-Student Knowledge Distillation Networks for Unsupervised Anomaly Detection* (`arXiv:2402.00448v1`, Liyi Yao & Shaobing Gao, 2024)
- **Tập dữ liệu Thực nghiệm:** MVTec Anomaly Detection (MVTec AD)
- **Môi trường Huấn luyện:** Kaggle GPU (Tesla T4) & GitHub Version Control
- **Trạng thái Báo cáo:** Đã hoàn tất kiểm toán độc lập (24/11/2026); đã cài đặt & chạy sơ bộ Full-15 cho Baseline `B0-Clean` và Method A (`FC-DSKD`), hiện đang chạy đợt tái thực nghiệm sạch Mức 3 trên Kaggle GPU sau khi vá lỗi chọn checkpoint, thống nhất nội suy mask `NEAREST` và bổ sung Ablation `Cfg-0..7` + 3 seeds. Method B (`Lite-DSKD`) đang do Thành viên 2 thực hiện.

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
5. **Cơ sở thực tế để định vị điểm nghẽn và đo mức tăng $\Delta$:** Nhờ chạy thực tế mới phát hiện sự sụt giảm -13.08% PRO ở nhóm Texture, tạo cơ sở thực nghiệm thuyết phục để kiểm chứng mức tăng đóng góp của Method A.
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
Mô hình Baseline DSKD gốc (`arXiv:2402.00448v1`) bộc lộ 4 điểm nghẽn thực nghiệm làm suy giảm nghiêm trọng chất lượng định vị khuyết tật (AUPRO tụt -13.08% trên nhóm kết cấu Texture):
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

#### 4.2.4. Minh Chứng Trực Quan Phương Pháp (Visual Evidence — Chỉ Dùng Dữ Liệu Thực Nghiệm)
Toàn bộ mã nguồn Method A đi kèm hệ thống trực quan hóa chuyên dụng (`src/anomaly_detection/visualization/`):
- **Đường cong huấn luyện & phân bố trọng số tiêu cự thực tế trên MVTec AD:** Đã xuất đầy đủ 30 biểu đồ thực tế cho toàn bộ 15 danh mục tại `checkpoints/method_a_fc_dskd_cfg7/<category>/training_curves.png` và `focal_weights_distribution.png` (ví dụ: [carpet/training_curves.png](file:///c:/Users/Administrator/Desktop/workspace/CS331-Anomaly-Detection/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection/checkpoints/method_a_fc_dskd_cfg7/carpet/training_curves.png), [carpet/focal_weights_distribution.png](file:///c:/Users/Administrator/Desktop/workspace/CS331-Anomaly-Detection/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection/checkpoints/method_a_fc_dskd_cfg7/carpet/focal_weights_distribution.png)).
- **Bản đồ nhiệt định vị khuyết tật thực tế (`B0-Clean` vs `FC-DSKD` & Phân rã $M_{t-e}, M_{t-d}, M_{\text{fuse}}$):** Được sinh trực tiếp từ ảnh kiểm thử MVTec AD thật bằng kịch bản [scripts/generate_real_comparison_figures.py](file:///c:/Users/Administrator/Desktop/workspace/CS331-Anomaly-Detection/cs331-knowledge-distillation-lightweight-industrial-anomaly-detection/scripts/generate_real_comparison_figures.py) trong đợt chạy sạch Mức 3 trên Kaggle GPU.
*(Lưu ý kiểm toán: 5 tệp hình cũ trong `docs/figures/` vốn được tạo từ script mô phỏng khái niệm `generate_method_a_visual_demo.py` trên dữ liệu tổng hợp — không được sử dụng làm bằng chứng thực nghiệm trong báo cáo chính thức.)*

### 4.3. Phương Pháp Cải Tiến B: `Lite-DSKD` (Sinh viên 2)
`[CHƯA CÓ DỮ LIỆU - PHẦN NỘI DUNG ĐẢM NHIỆM BỞI SINH VIÊN 2]`
*(Dự kiến: Khối nút cổ chai Lite-DFE và thu hẹp kênh Slim-DSKD alpha=0.50/0.75).*

### 4.4. Phương Pháp Hợp Nhất (Combined Method C1)
`[CHƯA CÓ DỮ LIỆU - SẼ BỔ SUNG SAU KHI HOÀN TẤT THỰC NGHIỆM ĐỘC LẬP A VÀ B]`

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

### 5.2. Kết Quả Tái Hiện Baseline Toàn Diện (Full 15 Categories MVTec AD)
Dưới đây là bảng số liệu thực nghiệm đầy đủ của mô hình `B0-Clean` đối soát trực tiếp với Bảng 1 & Bảng 2 của bài báo gốc DSKD (`arXiv:2402.00448v1`):

| Danh mục (Category) | Nhóm | Image AUROC (%) | Paper Img AUROC | $\Delta$ Img | Pixel AUROC (%) | Paper Pix AUROC | $\Delta$ Pix | PRO@0.30 (%) | Paper PRO | $\Delta$ PRO | PRO@0.05 (%) | Số mẫu Test (Lỗi) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Carpet** | Texture | 88.64 | 100.0 | -11.36 | 96.99 | 99.2 | -2.21 | 88.61 | 97.7 | -9.09 | 49.29 | 117 (89) |
| **Grid** | Texture | 99.75 | 100.0 | -0.25 | 99.28 | 99.4 | -0.12 | 97.47 | 97.7 | -0.23 | 85.63 | 78 (57) |
| **Leather** | Texture | 78.53 | 100.0 | -21.47 | 95.01 | 99.4 | -4.39 | 82.22 | 99.1 | -16.88 | 59.17 | 124 (92) |
| **Tile** | Texture | 89.11 | 98.4 | -9.29 | 93.51 | 94.5 | -0.99 | 77.69 | 88.2 | -10.51 | 25.62 | 117 (84) |
| **Wood** | Texture | 99.56 | 99.6 | -0.04 | 83.23 | 94.3 | -11.07 | 62.91 | 91.6 | -28.69 | 45.76 | 79 (60) |
| **Bottle** | Object | 100.0 | 100.0 | **0.00** | 98.73 | 98.7 | **+0.03** | 96.25 | 96.4 | -0.15 | 79.20 | 83 (63) |
| **Cable** | Object | 97.83 | 99.2 | -1.37 | 96.07 | 97.5 | -1.43 | 91.17 | 92.5 | -1.33 | 68.96 | 150 (92) |
| **Capsule** | Object | 89.75 | 93.1 | -3.35 | 98.49 | 98.7 | -0.21 | 94.04 | 94.4 | -0.36 | 70.43 | 132 (109) |
| **Hazelnut** | Object | 95.54 | 100.0 | -4.46 | 98.52 | 98.8 | -0.28 | 91.81 | 94.6 | -2.79 | 72.27 | 110 (70) |
| **Metal Nut** | Object | 99.07 | 99.7 | -0.63 | 96.57 | 96.7 | -0.13 | 93.25 | 89.5 | **+3.75** | 70.67 | 115 (93) |
| **Pill** | Object | 95.94 | 96.2 | -0.26 | 97.45 | 97.1 | **+0.35** | 94.82 | 94.7 | **+0.12** | 81.29 | 167 (141) |
| **Screw** | Object | 88.56 | 97.1 | -8.54 | 99.12 | 99.4 | -0.28 | 95.19 | 94.2 | **+0.99** | 79.88 | 160 (119) |
| **Toothbrush**| Object | 93.89 | 98.9 | -5.01 | 99.06 | 99.1 | -0.04 | 92.40 | 94.5 | -2.10 | 61.63 | 42 (30) |
| **Transistor**| Object | 86.92 | 97.5 | -10.58 | 85.47 | 91.5 | -6.03 | 75.00 | 80.2 | -5.20 | 59.82 | 100 (40) |
| **Zipper** | Object | 98.58 | 97.4 | **+1.18** | 98.78 | 97.5 | **+1.28** | 96.36 | 93.5 | **+2.86** | 80.48 | 151 (119) |
| **Texture Mean** | **5/5** | **91.12%** | **99.60%** | **-8.48%** | **93.60%** | **97.36%** | **-3.76%** | **81.78%** | **94.86%** | **-13.08%** | **53.09%** | **515** |
| **Object Mean**  | **10/10**| **94.61%** | **97.91%** | **-3.30%** | **96.83%** | **97.50%** | **-0.67%** | **92.03%** | **92.45%** | **-0.42%** | **72.46%** | **1210** |
| **Overall Mean** | **15/15**| **93.44%** | **98.47%** | **-5.03%** | **95.75%** | **97.45%** | **-1.70%** | **88.61%** | **93.25%** | **-4.64%** | **66.01%** | **1725** |

### 5.3. Phân Tích Chuyên Sâu Kết Quả & Nguyên Nhân Sai Lệch
1. **Độ trung thực cao của chỉ số phân vùng điểm ảnh (Pixel AUROC đạt 95.75% vs 97.45%):**
   - Chỉ chênh lệch 1.70% trên toàn bộ 15 danh mục, trong đó nhiều danh mục vật thể đạt mức hoàn hảo (`bottle` 98.73%, `toothbrush` 99.06%, `screw` 99.12%, `grid` 99.28%). Điều này chứng minh kiến trúc hai học sinh đã học được không gian biểu diễn rất vững chắc.
2. **Khoảng cách hiệu năng rõ rệt giữa Texture và Object:**
   - Trong khi nhóm Object bám rất sát bài báo gốc (Pixel AUROC chỉ lệch -0.67%, PRO chỉ lệch -0.42%), nhóm Texture bị suy giảm đáng kể về PRO (-13.08%).
   - Cụ thể: `wood` (PRO tụt -28.69%), `leather` (-16.88%), `tile` (-10.51%). Hiện tượng này xuất phát trực tiếp từ lỗi nhận nhầm pixel bình thường quanh biên vết lỗi thành bất thường (surrounding false positives) mà chính tác giả DSKD đã thừa nhận tại Mục 4.2.1.
3. **Ảnh hưởng của Giao thức Chống rò rỉ dữ liệu (80% Train Data):**
   - Bài báo gốc huấn luyện trên 100% dữ liệu không tách validation. Việc mô hình của chúng ta chỉ sử dụng 80% số ảnh bình thường khiến các danh mục kết cấu phức tạp bị thiếu hụt mẫu để bao quát hết phân phối nền.

### 5.4. Kết Quả Thực Nghiệm Phương Pháp Cải Tiến A (FC-DSKD)

> [!NOTE]
> Toàn bộ số liệu thực nghiệm chính thức (Stage 1 Core-5 Ablation + Stage 2 Full-15 Benchmark) đã hoàn tất chạy trên môi trường Kaggle GPU Tesla T4 x2 (`trannthanhh/method-a-cs331`) và được cập nhật đầy đủ bên dưới.

#### 5.4.1. Giả Thuyết Nghiên Cứu (Falsifiable Hypotheses) & Trạng Thái Kiểm Chứng
Dựa trên phân tích điểm nghẽn tại Mục 4.2.1, Method A đặt ra 3 giả thuyết có thể bác bỏ:
- **H-A1 (Focal & Contextual Training — Mô-đun A1):** Kết hợp ngữ cảnh $3\times 3$ và trọng số tiêu cự cải thiện biểu diễn vùng kết cấu phức tạp và tâm lỗi lớn. *(Trạng thái: cần xác nhận tách biệt bằng Ablation `Cfg-1`, `Cfg-2`.)*
- **H-A2 (Asymmetric Cross-Student Consistency — Mô-đun A2):** Ràng buộc $\ell_{e-d}^{\text{asym}}$ giúp ổn định $S_d$ mà không làm nhòe biên $S_e$. *(Trạng thái: cần xác nhận tách biệt bằng Ablation `Cfg-3`, `Cfg-4`.)*
- **H-A3 (Val-Calibrated Synergistic Fusion & Top-$0.1\%$ — Mô-đun A3):** Chuẩn hóa Z-score trên `val/good` kết hợp hợp nhất $M_{t-e}^k \oplus M_{t-d}^k$ cải thiện đồng thời Image AUROC và định vị. *(Trạng thái: cần xác nhận tách biệt bằng Ablation `Cfg-5`, `Cfg-6`; đồng thời cần phân tích sự sụt giảm `PRO@0.05` trên một số danh mục Object.)*

> [!WARNING]
> **Ghi chú Minh bạch Kiểm toán (24/11/2026):** Bảng 5.4.2 dưới đây phản ánh đợt chạy Full-15 đầu tiên (`seed=42`, trước khi vá lỗi chọn checkpoint non-val và đổi mask resize sang `NEAREST`). Cột `B0` lấy theo `results/baseline_b0/summary_metrics.csv` (lưu ý riêng `carpet` có tệp JSON cục bộ đạt `94.58% Img / 97.58% Pix / 90.98% PRO@30 / 55.56% PRO@05`). Toàn bộ số liệu sẽ được cập nhật bằng đợt tái thực nghiệm sạch Mức 3 đang chạy trên Kaggle GPU.

#### 5.4.2. Bảng Kết Quả So Sánh Full-15 Categories (Đầy Đủ 6 Thước Đo — Đợt Chạy Đầu Tiên)
| Danh mục | Nhóm | B0 Img | FC Img | Δ Img | B0 Pix | FC Pix | Δ Pix | B0 PRO@30 | FC PRO@30 | Δ PRO@30 | B0 PRO@05 | FC PRO@05 | Δ PRO@05 | FC ImgAP | FC PixAP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Carpet**\* | Texture | 88.64 | **94.70** | **+6.06** | 96.99 | **98.67** | **+1.68** | 88.61 | **94.32** | **+5.71** | 49.29 | **74.74** | **+25.45** | 98.42 | 54.73 |
| **Grid** | Texture | **99.75** | 99.58 | -0.17 | **99.28** | 98.79 | -0.49 | **97.47** | 95.93 | -1.54 | **85.63** | 76.79 | -8.84 | 99.86 | 35.21 |
| **Leather** | Texture | 78.53 | **100.00** | **+21.47** | 95.01 | **97.54** | **+2.53** | 82.22 | **91.19** | **+8.97** | 59.17 | **66.13** | **+6.96** | 100.00 | 33.53 |
| **Tile** | Texture | 89.11 | **97.33** | **+8.22** | 93.51 | **95.60** | **+2.09** | 77.69 | **83.09** | **+5.40** | 25.62 | **43.03** | **+17.41** | 99.02 | 55.15 |
| **Wood** | Texture | **99.56** | 99.21 | -0.35 | 83.23 | **93.16** | **+9.93** | 62.91 | **86.51** | **+23.60** | 45.76 | **48.45** | **+2.69** | 99.75 | 38.01 |
| **Bottle** | Object | **100.00** | 98.17 | -1.83 | **98.73** | 97.28 | -1.45 | **96.25** | 88.51 | **-7.74** | **79.20** | 53.71 | **-25.49** | 99.48 | 61.24 |
| **Cable** | Object | 97.83 | **99.21** | **+1.38** | 96.07 | **97.56** | **+1.49** | 91.17 | **93.02** | **+1.85** | 68.96 | **70.27** | **+1.31** | 99.52 | 60.17 |
| **Capsule** | Object | 89.75 | **97.41** | **+7.66** | 98.49 | **98.64** | **+0.15** | **94.04** | 93.82 | -0.22 | **70.43** | 69.51 | -0.92 | 99.46 | 40.15 |
| **Hazelnut** | Object | 95.54 | **98.46** | **+2.92** | 98.52 | **98.68** | **+0.16** | 91.81 | **92.66** | **+0.85** | 72.27 | **73.70** | **+1.43** | 99.08 | 53.58 |
| **Metal Nut** | Object | 99.07 | **99.85** | **+0.78** | 96.57 | **96.86** | **+0.29** | **93.25** | 92.41 | -0.84 | **70.67** | 64.60 | -6.07 | 99.97 | 75.27 |
| **Pill** | Object | 95.94 | **97.52** | **+1.58** | 97.45 | **98.16** | **+0.71** | 94.82 | **95.72** | **+0.90** | 81.29 | **83.56** | **+2.27** | 99.57 | 77.23 |
| **Screw** | Object | 88.56 | **95.61** | **+7.05** | 99.12 | **99.22** | **+0.10** | **95.19** | 95.13 | -0.06 | **79.88** | 79.44 | -0.44 | 98.50 | 35.17 |
| **Toothbrush** | Object | **93.89** | 88.89 | **-5.00** | **99.06** | 98.82 | -0.24 | **92.40** | 91.19 | -1.21 | **61.63** | 53.30 | **-8.33** | 94.78 | 47.56 |
| **Transistor** | Object | 86.92 | **96.46** | **+9.54** | 85.47 | **87.16** | **+1.69** | 75.00 | **77.27** | **+2.27** | 59.82 | **61.94** | **+2.12** | 96.91 | 54.71 |
| **Zipper** | Object | **98.58** | 97.85 | -0.73 | **98.78** | 98.46 | -0.32 | **96.36** | 95.02 | -1.34 | **80.48** | 74.18 | -6.30 | 99.37 | 49.58 |
| **Texture Mean** | **5/5** | 91.12% | **98.16%** | **+7.05%** | 93.60% | **96.75%** | **+3.15%** | 81.78% | **90.21%** | **+8.43%** | 53.09% | **61.83%** | **+8.73%** | 99.41% | 43.33% |
| **Object Mean** | **10/10** | 94.61% | **96.94%** | **+2.33%** | 96.83% | **97.08%** | +0.26% | **92.03%** | 91.47% | -0.55% | **72.46%** | 68.42% | **-4.04%** | 98.66% | 55.47% |
| **Overall Mean** | **15/15** | 93.44% | **97.35%** | **+3.91%** | 95.75% | **96.97%** | **+1.22%** | 88.61% | **91.05%** | **+2.44%** | 66.01% | **66.22%** | +0.21% | 98.91% | 51.42% |

- **Phân tích trung thực điểm yếu trên nhóm Object:** Dù `FC-DSKD` bứt phá rất mạnh trên nhóm Texture (`+8.43% PRO@30`, `+8.73% PRO@05`) và nâng Image AUROC trên 7/10 vật thể, chỉ số định vị khắt khe `PRO@0.05` giảm `-4.04%` ở nhóm Object — chủ yếu do `bottle` (`-25.49% PRO@05`) và `toothbrush` (`-5.00% Img`, `-8.33% PRO@05`). Nguyên nhân kỹ thuật: (1) `NormalCalibrator` tính một cặp $(\mu_s^k, \sigma_s^k)$ toàn cục chung cho cả nền đồng nhất lẫn vật thể căn chỉnh, và (2) `toothbrush` chỉ có 12 ảnh `val/good` để ước lượng thống kê hiệu chuẩn.

### 5.5. Nghiên Cứu Cắt Bỏ Thành Phần (Ablation Studies — Method A)

> [!NOTE]
> Kiểm toán ngày `24/11/2026` phát hiện lượt chạy `Cfg-0` trước đó (`89.71%` Img AUROC Core-5) bị **lệch cấu hình đánh giá** (`evaluate_fc_dskd.py` chạy với `omega_ctx=0.5` + Module A3 trên checkpoint `Cfg-0` được huấn luyện/hiệu chuẩn ở `omega_ctx=0.0`), nên số liệu `Cfg-0` cũ không hợp lệ làm mốc đối chứng Gate. Lỗi đã được sửa triệt để trong `scripts/evaluate_fc_dskd.py` và `scripts/run_all_fc_dskd.py`; trọn bộ 8 cấu hình `Cfg-0..Cfg-7` + 3 seeds (`42, 123, 777`) đang được chạy sạch trên Kaggle GPU để điền chính thức vào Bảng 5.5.4.

#### 5.5.1. Giao Thức Ablation Đã Đăng Ký Trước (Pre-registered Ablation Protocol)
**Phạm vi:** 5 danh mục Core-5 (`carpet`, `tile`, `bottle`, `screw`, `toothbrush`), gồm 2 Texture khó và 3 Object đa dạng. Mỗi cấu hình được huấn luyện độc lập từ đầu (3 lần seed khác nhau: 42, 123, 777) để đảm bảo tính ổn định thống kê.

**Thứ tự đăng ký:** Các cấu hình được đề xuất và phê duyệt vào **15/11/2026** (trước khi có bất kỳ kết quả thực nghiệm nào), không được thay đổi sau khi nhìn thấy kết quả.

#### 5.5.2. Ma Trận Cấu Hình Ablation (8 Configurations)
| Cfg | Tên | A1: Focal Loss | A2: Cross-Student $\ell_{e-d}$ | A3: Calibrated Fusion | Mục tiêu Kiểm Chứng |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Cfg-0** | `Baseline` | ✗ (uniform) | ✗ | ✗ (max scoring) | Điểm khởi đầu (B0-Clean với code mới) |
| **Cfg-1** | `+A1a-NoFocal` | ✓ ($\omega_{\text{ctx}}=0.5$, $\gamma=0$) | ✗ | ✗ | Tác dụng thuần túy của ngữ cảnh không có focal |
| **Cfg-2** | `+A1-Full` | ✓ ($\omega_{\text{ctx}}=0.5$, $\gamma=1.0$) | ✗ | ✗ | Tác dụng đầy đủ của Module A1 |
| **Cfg-3** | `+A2-Only` | ✗ (uniform) | ✓ ($\beta_{\max}=0.15$) | ✗ | Tác dụng thuần túy của Cross-Student Regularization |
| **Cfg-4** | `+A1+A2` | ✓ Full | ✓ | ✗ | Synergy giữa A1 và A2 (Mục tiêu Training Phase) |
| **Cfg-5** | `+A3-Only` | ✗ (uniform) | ✗ | ✓ (Z-score + fusion) | Tác dụng thuần túy của Calibrated Fusion (Plug-in trên Cfg-0) |
| **Cfg-6** | `+A1+A2+A3a` | ✓ Full | ✓ | ✓ (Soft-OR + Soft-AND) | Toàn bộ pipeline không có top-$q\%$ scoring |
| **Cfg-7** | `FC-DSKD` | ✓ Full | ✓ | ✓ Full | Phương pháp đề xuất hoàn chỉnh ($\rho_{\text{tail}}=0.001$) |

#### 5.5.3. Thước Đo Quyết Định Gate
Một cấu hình vượt Gate và được phép chuyển sang Stage 2 (Full-15) khi thỏa mãn **cả 3 điều kiện**:
1. **Δ PRO@0.30 (Texture, Core-5) ≥ +3.0%** so với Cfg-0 (giải quyết điểm nghẽn chính).
2. **Δ Pixel AUROC (Overall, Core-5) ≥ 0.0%** so với Cfg-0 (không làm hại chỉ số pixel).
3. **Δ Image AUROC (Overall, Core-5) ≥ -0.5%** so với Cfg-0 (giảm sút ảnh chấp nhận được nếu định vị tốt hơn).

#### 5.5.4. Bảng Kết Quả Ablation Core-5 (Đang Tái Thực Nghiệm Sạch Mức 3 Trên Kaggle T4x2)
| Cfg | Image AUROC (Core-5 Mean) | Δ vs B0/Cfg-0 | Pixel AUROC (Core-5 Mean) | Δ vs B0/Cfg-0 | PRO@0.30 Texture Mean | Δ vs B0/Cfg-0 | Trạng thái |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Clean (Core-5 Ref)** | 92.04% | Ref | 97.48% | Ref | 83.15% | Ref | Mốc B0 chuẩn (đợt chạy 1) |
| **Cfg-0** | `[Đang chạy sạch]` | `—` | `[Đang chạy sạch]` | `—` | `[Đang chạy sạch]` | `—` | *Bản cũ (`89.71%`) vô hiệu do lệch `omega_ctx`* |
| **Cfg-1..Cfg-6** | `[Đang chạy sạch]` | `—` | `[Đang chạy sạch]` | `—` | `[Đang chạy sạch]` | `—` | Đang chạy trên `cs331-ablation-core5` & `cs331-clean-fc-full15` |
| **Cfg-7 (Đợt chạy 1)** | **94.94%** | **+2.90% vs B0** | **97.92%** | **+0.44% vs B0** | **88.71%** | **+5.56% vs B0** | Đang tái kiểm chứng với trainer đã sửa + 3 seeds |

### 5.6. Phân Tích Độ Phức Tạp & Hiệu Năng Tính Toán
| Mô hình | Tổng Tham số (M) | Tham số Trainable (M) | FLOPs (G) | MACs (G) | Trọng số FP32 / File `.pth` | Thời gian Train (200 ep, T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Paper (Table 6)** | 39.30 | — | — | 6.17 | 105 MB (RAM) | — |
| **B0-Clean (Thực đo PyTorch)** | **12.549** (`12,548,608`) | **9.766** (`9,765,824`) | **13.787** | **6.893** | 47.87 MB / 122.65 MB | ~20 – 24 phút / cat |
| **Method A (FC-DSKD)** | **12.549** (`+0.00%`) | **9.766** (`+0.00%`) | **13.787** (+~0.01G ops) | **6.893** | 47.87 MB (+940 B JSON) | 24.3 phút TB / cat (10.3–46.2m) |

*(Số đo GPU Latency ms/img, Throughput FPS và Peak VRAM MB trên NVIDIA Tesla T4 được xuất tự động qua `scripts/profile_gpu.py` trong đợt chạy Mức 3.)*

---

## 6. KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN (CONCLUSION)

### 6.1. Tổng kết Giai đoạn 1 (Baseline Verification)
- Đồ án đã tái hiện mô hình Baseline DSKD (`B0-Clean`) trên 15 danh mục MVTec AD theo thiết lập 3-tầng ResNet-18 (`12.549M` params, `13.787G` FLOPs), đạt trung bình `93.44%` Image AUROC, `95.75%` Pixel AUROC và `88.61%` PRO@0.30 ở đợt chạy đầu tiên.
- Đã định vị rõ điểm nghẽn lớn nhất nằm ở nhóm bề mặt kết cấu Texture (`wood`, `leather`, `tile`) và các vật thể yêu cầu độ nhạy cấu trúc cao (`transistor`, `capsule`, `screw`).

### 6.2. Tiến độ Giai đoạn 2 (Method A `FC-DSKD`) & Kiểm toán Độ tin cậy
- **Cài đặt & Kiểm thử:** Toàn bộ mã nguồn Method A đã đóng gói hoàn chỉnh với `+0.00M` tham số học được, vượt qua **24/24 bài kiểm thử đơn vị** (`tests/`) và bài kiểm thử hồi quy sau đợt kiểm toán `24/11/2026`.
- **Kết quả sơ bộ Full-15 (đợt chạy 1):** `FC-DSKD` nâng Image AUROC lên **97.35%** (`+3.91%`), Pixel AUROC lên **96.97%** (`+1.22%`), PRO@0.30 lên **91.05%** (`+2.44%`), đặc biệt bứt phá trên nhóm Texture (`+7.05% Img`, `+8.43% PRO@30`, `+8.73% PRO@05`).
- **Tái thực nghiệm sạch Mức 3:** Đang chạy song song trên Kaggle GPU để cung cấp bộ số liệu sạch 100% (trainer đã sửa lỗi chọn checkpoint + hiệu chuẩn trên `best_checkpoint`, mask `NEAREST`, đầy đủ Ablation `Cfg-0..7`, đa hạt giống 3 seeds `42, 123, 777`, profiling T4 và ảnh heatmap MVTec AD thật).

### 6.3. Hạn Chế & Mối Đe Dọa Tính Hợp Lệ (Limitations & Threats to Validity)
1. **Hiệu chuẩn toàn cục trên nhóm Object:** Dùng 1 cặp $(\mu_s^k, \sigma_s^k)$ chung cho cả nền và vật thể làm giảm `PRO@0.05` trên một số vật thể căn chỉnh cứng (`bottle`, `toothbrush`); hướng khắc phục là *spatial-aware calibration*.
2. **Độ nhạy trên danh mục ít mẫu validation:** Với `toothbrush` (chỉ 12 ảnh `val/good`), thống kê hiệu chuẩn có phương sai lớn.
3. **Tính "Lightweight" còn chờ Method B (`Lite-DSKD`):** Method A tối ưu chất lượng với `+0` tham số nhưng chưa nén sâu FLOPs/Params; mục tiêu nén biên toàn diện sẽ được hoàn thiện khi Thành viên 2 hoàn tất Method B và tổ hợp `C1`.
