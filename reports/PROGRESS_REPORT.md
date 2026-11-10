# BÁO CÁO TIẾN ĐỘ ĐỒ ÁN MÔN HỌC KHAI PHÁ DỮ LIỆU (DATA MINING)
**Trường**: Đại học Nông Lâm TP. Hồ Chí Minh (NLU)  
**Khoa**: Công nghệ Thông tin  
**Đề tài**: Nhận diện hoạt động con người từ cảm biến quán tính (DSADS) – Khảo sát kỹ thuật giảm chiều UMAP và so sánh Machine Learning, CNN, Transformer  
**Tập dữ liệu**: Daily and Sports Activities Dataset (UCI DSADS)  
**Thời gian cập nhật**: Tháng 11 Năm 2026  
**Mã nguồn**: [https://github.com/VuPhm/data-mining-project](https://github.com/VuPhm/data-mining-project)  

---

## 1. TỔNG QUAN ĐỀ TÀI & BÀI TOÁN NGHIÊN CỨU

### 1.1. Mục tiêu và Định hướng Đồ án
- **Bài toán**: Phân loại 19 hoạt động sinh hoạt hằng ngày và thể thao dựa trên chuỗi thời gian đa kênh thu thập từ 5 cụm cảm biến quán tính (Inertial Measurement Units - IMU) gắn tại 5 vị trí cơ thể người (Thân, Cánh tay phải, Cánh tay trái, Đùi phải, Đùi trái).
- **Quy mô dữ liệu**:
  - **8 đối tượng** tình nguyện viên (`p1` đến `p8`).
  - **19 hoạt động** (`a01` đến `a19`), mỗi hoạt động gồm 60 phân đoạn (mỗi phân đoạn kéo dài 5 giây tại tần số 25 Hz $\rightarrow$ **125 bước thời gian**).
  - **45 kênh tín hiệu cảm biến** (5 vị trí $\times$ [3 trục gia tốc kế $\text{acc}$ + 3 trục con quay hồi chuyển $\text{gyro}$ + 3 trục từ kế $\text{mag}$]).
  - **9.120 mẫu chuẩn hóa** ($125 \times 45$), gồm $51.300.000$ điểm dữ liệu sạch 100%, không chứa giá trị NaN hay Inf.
  - **Phân phối nhãn**: Hoàn toàn cân bằng (Balanced dataset) với đúng 480 mẫu cho mỗi hoạt động (60 phân đoạn $\times$ 8 người). Do đó, Macro-F1 và Accuracy đều là những thước đo tin cậy, trong đó Macro-F1 được chọn làm chỉ số đánh giá chính để phản ánh đồng đều hiệu năng trên toàn bộ 19 lớp.
- **Ba họ mô hình nghiên cứu theo đề tài đã đăng ký**:
  1. **Machine Learning truyền thống**: Support Vector Machine (SVM) với kernel RBF trên vector đặc trưng thống kê miền thời gian 315 chiều. Khảo sát nhánh giảm chiều phi tuyến **UMAP (20 chiều) + SVM** như một kỹ thuật Data Mining trọng tâm.
  2. **Convolutional Neural Networks (CNN)**: **InceptionTime** (tích chập 1D đa tỷ lệ với các kernel 9, 19, 39 và đường tắt thặng dư Residual Shortcut) tiếp nhận trực tiếp tensor $(45, 125)$.
  3. **Transformer**: **Time Series Transformer (TST)** (cơ chế Self-Attention đa đầu Multi-Head Attention, mã hóa vị trí Sinusoidal Positional Encoding) tiếp nhận chuỗi token $(125, 45)$.

### 1.2. Thiết kế Thực nghiệm & Chống Rò rỉ Dữ liệu (Subject-wise Split)
- **Phân chia theo đối tượng (Subject-wise Split)**:
  - Tập Huấn luyện (Train): Đối tượng `p1`, `p2`, `p3`, `p4`, `p5` ($5.700$ mẫu - 62.5%).
  - Tập Kiểm định (Validation): Đối tượng `p6` ($1.140$ mẫu - 12.5%).
  - Tập Kiểm tra (Test): Đối tượng `p7`, `p8` ($2.280$ mẫu - 25.0%).
- **Nguyên tắc tiền xử lý**: Toàn bộ các bộ chuẩn hóa (`StandardScaler`, `channel-wise standardization`) và bộ giảm chiều (`UMAP`) chỉ được `fit` duy nhất trên tập Train (`p1`–`p5`) hoặc trong từng fold nội bộ của kiểm chứng chéo (GroupKFold CV).
- **Tính minh bạch về tập Test**: Theo quy định liêm chính học thuật của đề tài, các mô hình được tinh chỉnh và lựa chọn dựa trên tập Validation (`p6`). Cần lưu ý rằng trong các bước thăm dò sơ bộ trước đây của nhóm, kết quả kiểm thử baseline từng được quan sát tham khảo (với độ chính xác khoảng 81.80% cho baseline và 71.58% cho UMAP); số liệu kiểm thử chính thức hiện tại được đánh giá trực tiếp từ checkpoint đã đóng băng.

---

## 2. KẾT QUẢ THỰC NGHIỆM ĐÃ XÁC MINH TỪ ARTIFACTS

### 2.1. Bảng Tổng hợp Hiệu năng 4 Pipeline Thí nghiệm
*(Đánh giá trên tập Validation độc lập `p6` và tập Test `p7`–`p8` từ checkpoints đã lưu trong thư mục `models/`)*

| Họ mô hình | Pipeline / Thuật toán | Dạng đầu vào | Số tham số / SVs | Val Acc (`p6`) | Val Macro-F1 (`p6`) | Test Acc (`p7`–`p8`) | Test Macro-F1 (`p7`–`p8`) | Thời gian huấn luyện |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Machine Learning** | **SVM Baseline (RBF)** | Thống kê 315D | 2.110 SVs | **88.68%** | **0.8586** | **87.15%** | **0.8571** | 10.2s |
| **Machine Learning** | **UMAP (20D) + SVM** | Chiếu phi tuyến 20D | 1.219 SVs | **68.33%** | **0.6662** | **72.72%** | **0.7302** | 15.6s |
| **Deep Learning (CNN)** | **InceptionTime** | Chuỗi $(45, 125)$ | 465.491 | **92.63%** | **0.9261** | **81.45%** | **0.7995** | 459.6s (15 ep) |
| **Deep Learning (Trans)**| **Time Series Transformer** | Chuỗi $(125, 45)$ | 75.283 | **92.11%** | **0.9212** | **76.67%** | **0.7536** | 241.4s (15 ep) |

### 2.2. Kết quả Kiểm chứng chéo 5-Fold GroupKFold trên tập Train (`p1`–`p5`) của SVM
- **Accuracy trung bình**: $90.58\% \pm 5.69\%$ (độ lệch chuẩn thực tế: $\sigma = 0.0569$).
- **Macro-F1 trung bình**: $0.8905 \pm 0.0676$ (độ lệch chuẩn thực tế: $\sigma = 0.0676$).
- **Phân tích Support Vectors thực tế**:
  - Mô hình SVM Baseline RBF lưu tại `models/svm_baseline.joblib` sử dụng **2.110 support vectors** (chiếm 37.0% trên tổng số 5.700 mẫu huấn luyện).
  - Mô hình SVM UMAP lưu tại `models/svm_umap.joblib` sử dụng **1.219 support vectors** (chiếm 21.4% mẫu huấn luyện).
  - *Ghi chú sửa lỗi*: Số liệu ~45.000 và ~25.000 SVs xuất hiện trong bản thảo trước là do nhầm lẫn tính toán; số liệu 2.110 và 1.219 SVs đã được kiểm chứng trực tiếp qua thuộc tính `n_support_` của mô hình.

---

## 3. PHÂN TÍCH HỌC THUẬT & PHÂN BIỆT QUAN SÁT THỰC NGHIỆM VỚI GIẢ THUYẾT

Để đảm bảo tính khách quan và chuẩn mực nghiên cứu khoa học, các kết luận được phân tách rõ ràng giữa hiện tượng quan sát được và giả thuyết giải thích:

### 3.1. Hiện tượng 312.927 giá trị 0.000 trong dữ liệu gốc DSADS
- **Quan sát thực nghiệm**:
  - Quét toàn bộ 51.300.000 điểm dữ liệu phát hiện 312.927 giá trị mang giá trị tuyệt đối bằng đúng `0.000` (chiếm 0.610%).
  - 312.750 giá trị (99.943% số giá trị 0) nằm ở 25 mẫu cuối (từ index 100 đến 124, tương đương 1.0 giây cuối) ở đúng 278 phân đoạn thuộc 3 hoạt động: thang máy đi lên (`a05`), thang máy đi xuống (`a06`), và nhảy bật cóc (`a18`).
  - 177 giá trị 0 còn lại phân bổ rải rác ở các điểm cắt không tự nhiên (Physical Zero-Crossings) khi gia tốc đổi chiều.
  - Độ lệch chuẩn tối thiểu trên tất cả 45 kênh là $\sigma_{min} = 0.000503 > 0$, chứng minh không có kênh nào bị triệt tiêu phương sai, đảm bảo an toàn cho các bước chuẩn hóa z-score.
- **Giả thuyết nghiên cứu**:
  - Hiện tượng tập trung giá trị 0 ở 1.0 giây cuối phù hợp với giả thuyết về kỹ thuật *Tail Zero-Padding* nhằm đệm các chuỗi chuyển động kết thúc trước 5 giây cho vừa vặn với kích thước ma trận cố định $125 \times 45$. Giả thuyết này cần được đối chiếu thêm với tài liệu công bố gốc của Barshan & Yüksek (2014) hoặc kiểm tra thực tế trên mã nguồn thu thập dữ liệu của tác giả.

### 3.2. Ảnh hưởng của Kỹ thuật Giảm Chiều UMAP lên SVM
- **Quan sát thực nghiệm**:
  - Khi giảm chiều đặc trưng từ 315 chiều xuống 20 chiều bằng UMAP, hiệu năng SVM trên tập Validation (`p6`) giảm từ 88.68% xuống 68.33% (giảm khoảng 20 điểm phần trăm Macro-F1).
  - Trên tập Test (`p7`–`p8`), SVM UMAP đạt 72.72% Accuracy (thấp hơn 14.43 điểm phần trăm so với 87.15% của SVM Baseline).
- **Giả thuyết giải thích**:
  1. *Tính chất không giám sát (Unsupervised Dimensionality Reduction)*: UMAP tối ưu hóa đồ thị lân cận mờ thuần túy dựa trên khoảng cách hình học giữa các mẫu mà không sử dụng thông tin nhãn. Trong không gian 315 chiều, ranh giới giữa các hoạt động có cơ sinh học tương tự (như đi bộ bằng phẳng `a10` vs đi bộ dốc `a11`) có thể bị nén gộp, gây khó khăn cho việc tìm siêu phẳng phân tách tối ưu của SVM.
  2. *Mất mát thông tin biên độ cực trị*: Việc nén giảm 94% số chiều có thể đã làm suy giảm các đặc trưng biên độ xung (`max`, `min`) và độ nhọn (`kurtosis`) - vốn là các dấu hiệu phân biệt quan trọng trong dữ liệu gia tốc.
- **Phương án kiểm chứng tiếp theo**: Thử nghiệm UMAP có giám sát (Supervised UMAP) hoặc khảo sát dải số chiều rộng hơn ($d \in [50, 100]$) để đánh giá ngưỡng cân bằng giữa kích thước đặc trưng và độ chính xác.

### 3.3. So sánh Động học Huấn luyện: InceptionTime vs Time Series Transformer
- **Quan sát thực nghiệm**:
  - InceptionTime đạt Macro-F1 trên 88.90% ngay từ Epoch 1 và đạt đỉnh ở Epoch 2 (92.61%).
  - Time Series Transformer (TST) khởi đầu ở 76.25% tại Epoch 1 và cần đến Epoch 5 để đạt đỉnh 92.12%.
  - Trên tập Test (`p7`–`p8`), InceptionTime đạt 81.45% Accuracy, cao hơn so với 76.67% của TST.
- **Giả thuyết giải thích**:
  - *Inductive Bias của CNN 1D*: Tích chập 1D mang sẵn hai giả định cấu trúc mạnh mẽ: **Tính cục bộ thời gian (Temporal Locality)** và **Tính bất biến tịnh tiến (Translation Equivariance)**. Với chuỗi dao động cơ học của bước chân và nhịp tim, các bộ lọc kích thước 9, 19, 39 ($0.36\text{s} - 1.56\text{s}$) nắm bắt trực tiếp các dạng sóng tuần hoàn.
  - *Hiệu quả mẫu (Sample Efficiency) của Transformer*: Cơ chế tự chú ý (Self-Attention) không có thiên kiến cục bộ mà phải tự học tương quan giữa tất cả các vị trí thời gian $(125 \times 125)$. Do đó, trên tập dữ liệu kích thước vừa phải ($5.700$ mẫu train), Transformer cần nhiều chu kỳ huấn luyện hơn để hội tụ và có xu hướng nhạy cảm hơn khi kiểm thử trên người dùng mới.
- **Giới hạn**: Chưa thể kết luận Transformer kém hơn CNN trên chuỗi thời gian nói chung nếu chưa thực nghiệm trên các tập dữ liệu quy mô lớn hơn hoặc áp dụng tiền huấn luyện tự giám sát (Self-supervised pre-training).

---

## 4. TỔNG HỢP TÀI SẢN DỰ ÁN & TIẾN ĐỘ THỰC HIỆN

| Hạng mục | Trạng thái | Đường dẫn lưu trữ | Ghi chú kỹ thuật |
|---|:---:|---|---|
| **Notebook 01 (EDA)** | Hoàn thành | `notebooks/01_dsads_exploration.ipynb` | Pre-rendered outputs, kiểm tra 51.3M điểm, phân tích số 0 |
| **Notebook 02 (SVM/UMAP)** | Hoàn thành | `notebooks/02_svm_umap_baseline.ipynb` | Trích xuất 315D, 5-Fold GroupKFold CV, UMAP 2D |
| **Notebook 03 (Deep Learning)**| Hoàn thành | `notebooks/03_deep_learning_models.ipynb` | InceptionTime & TST, Loss/F1 curves, phân tích học máy |
| **Checkpoints Mô hình** | Sẵn sàng | `models/` | Đầy đủ `.joblib`, `.pt`, `.onnx` và `channel_scaler.npz` |
| **Báo cáo Tiến độ PDF** | Sẵn sàng | `reports/BaoCao_TienDo_DSADS.pdf` | 10 trang A4 học thuật, chuẩn hóa số liệu và nguồn gốc |
| **Web Demo Tương tác** | Nguyên mẫu | `demo/app.py` | Streamlit: Vẽ sóng, nạp checkpoint thực tế, chiếu UMAP 2D |
| **Kiểm thử tự động (pytest)** | 9/9 Pass | `tests/` | Kiểm tra loader, split, features, sơ đồ |

---

## 5. KẾ HOẠCH HÀNH ĐỘNG TIẾP THEO
1. **Hoàn thiện Web Demo**: Tinh chỉnh giao diện Streamlit với biểu đồ tương tác Plotly, bổ sung hiển thị xác suất Softmax và độ trễ suy luận (latency).
2. **Hỗ trợ nhóm nhánh LaTeX**: Bàn giao bảng số liệu đã xác minh và sơ đồ kiến trúc chuẩn hóa để nhóm đưa vào bài báo khoa học trong quy trình riêng.
3. **Báo cáo Tiến độ với Giảng viên**: Trình bày báo cáo dựa trên file PDF [reports/BaoCao_TienDo_DSADS.pdf](file:///Users/vup/Documents/edu/data-mining/data-mining-project/reports/BaoCao_TienDo_DSADS.pdf).
