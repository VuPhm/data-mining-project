# Bàn giao công việc
Cập nhật 02/12/2026.

## Đọc trước
1. PROJECT_CONTEXT.md: đề tài, quyết định, nguồn và số liệu lịch sử.
2. IMPLEMENTATION_PLAN.md: thứ tự triển khai.
3. AGENTS.md ở gốc: nguyên tắc làm việc.
4. reports/PROGRESS_REPORT.md: báo cáo tiến độ chi tiết phục vụ báo cáo giảng viên.
5. reports/BaoCao_TienDo_DSADS.pdf: bản in báo cáo tiến độ 8 trang A4 học thuật.

## Đã hoàn thành (Rà soát, Sửa lỗi và Chuẩn hóa Học thuật Toàn diện)
- Workspace: /Users/vup/Documents/edu/data-mining/data-mining-project/
- Đã sửa đổi và chuẩn hóa nhận diện đơn vị: **Trường Đại học Nông Lâm TP. Hồ Chí Minh (NLU) - Khoa Công nghệ Thông tin** (loại bỏ hoàn toàn thông tin nhầm lẫn ĐHQG TP.HCM trước đây).
- Đã cập nhật thời gian báo cáo: **Tháng 11 Năm 2026**.
- **Đã rà soát và khắc phục triệt để các sai lệch số liệu thực nghiệm**:
  1. *README.md*: Cập nhật kết quả InceptionTime (Val Acc 92.63%, Test Acc 81.45%) và TST (Val Acc 92.11%, Test Acc 76.67%) đồng bộ 100% với `reports/dl_results.json` và `reports/model_comparison.json`.
  2. *Độ lệch chuẩn 5-fold CV*: Sửa từ $\pm 5.09\%$ thành $\mathbf{\pm 5.69\%}$ (Accuracy $\sigma = 0.0569$) và từ $\pm 0.0605$ thành $\mathbf{\pm 0.0676}$ (Macro-F1 $\sigma = 0.0676$).
  3. *Số Support Vectors của SVM*: Sửa sai lệch ~45.000 và ~25.000 SVs thành số liệu thực tế đo trực tiếp từ checkpoints: **2.110 SVs** cho SVM Baseline (37.0% tập train 5.700 mẫu) và **1.219 SVs** cho UMAP (20D) + SVM (21.4% tập train).
  4. *Kết quả kiểm thử trên Test (p7-p8)*: Đánh giá trực tiếp từ checkpoint đã lưu: SVM Baseline đạt **87.15% Accuracy, 0.8571 Macro-F1**; UMAP+SVM đạt **72.72% Accuracy, 0.7302 Macro-F1**. Đồng thời ghi chú minh bạch các chỉ số tham chiếu lịch sử cũ (81.80% và 71.58%).
  5. *Đồng bộ JSON*: Chuẩn hóa cấu trúc và số liệu trong `reports/svm_results.json` và `reports/model_comparison.json`.
- **Chuẩn hóa diễn giải nghiên cứu theo chuẩn mực khoa học**:
  - Phân tách rõ ràng giữa *Kết quả quan sát thực nghiệm* và *Giả thuyết giải thích*.
  - Không khẳng định zero-padding do tác giả gốc cố ý thực hiện mà trình bày dưới dạng giả thuyết đệm chuỗi dựa trên đặc trưng hình học của 278 phân đoạn thuộc `a05`, `a06`, `a18`.
  - Không khẳng định UMAP làm méo ranh giới như một định lý, mà giải thích tính chất không giám sát của UMAP làm mờ ranh giới giữa các lớp tương đồng và đề xuất giải pháp kiểm chứng tiếp theo (Supervised UMAP).
  - Không khẳng định Transformer yếu hơn vì thiếu dữ liệu, mà giải thích dựa trên Inductive Bias (tính cục bộ và bất biến tịnh tiến của CNN 1D giúp học nhanh hình sóng ở cỡ mẫu vừa phải) và hiệu quả mẫu (data efficiency).
  - Ghi nhận minh bạch việc tập Test baseline từng được quan sát trong các bước thăm dò sơ bộ.
- **Tái cấu trúc báo cáo tiến độ và Quy trình xuất bản PDF**:
  - File `scripts/generate_progress_pdf.py` được tối ưu hóa: đọc dữ liệu động từ `model_comparison.json` và `svm_results.json`.
  - **TUYỆT ĐỐI LOẠI BỎ việc ghi đè hoặc can thiệp vào `reports/latex/main.tex`**, bảo toàn 100% tiến độ bài báo IEEE Conference đang được nhóm thực hiện thủ công trong quy trình riêng.
  - Biên dịch thành công bản in [reports/BaoCao_TienDo_DSADS.pdf](file:///Users/vup/Documents/edu/data-mining/data-mining-project/reports/BaoCao_TienDo_DSADS.pdf) (8 trang A4 chuẩn học thuật, tích hợp trang bìa, mục lục, bảng biểu và 5 hình vẽ kiến trúc độ phân giải cao).
- **Kiểm thử tự động**: 9/9 tests trong `tests/` pass 100%.

## Bảng Tổng hợp Hiệu năng Đã Xác Minh

| Pipeline | Dạng đầu vào | Số tham số / SVs | Val Acc (`p6`) | Val Macro-F1 | Test Acc (`p7`–`p8`) | Test Macro-F1 | Train Time |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **SVM Baseline (RBF)** | Thống kê 315D | 2.110 SVs | 88.68% | 0.8586 | 87.15% | 0.8571 | 10.2s |
| **UMAP (20D) + SVM** | Chiếu phi tuyến 20D | 1.219 SVs | 68.33% | 0.6662 | 72.72% | 0.7302 | 15.6s |
| **InceptionTime (1D CNN)** | Chuỗi $(45, 125)$ | 465.491 params | 92.63% | 0.9261 | 81.45% | 0.7995 | 459.6s |
| **Time Series Transformer**| Chuỗi $(125, 45)$ | 75.283 params | 92.11% | 0.9212 | 76.67% | 0.7536 | 241.4s |

## Bước tiếp theo
1. Nhánh Web Demo (`demo/app.py`) đã hoàn thiện đủ 4 pipeline (SVM Baseline, UMAP+SVM, InceptionTime, TST), đồng bộ preprocessing `src/features.py`, ánh xạ nhãn theo `colab/DSADS_HAR_Colab.ipynb`, giải thích độ tin cậy (Softmax vs SVM decision_function) và biểu đồ UMAP 2D; đã cập nhật `requirements.txt` (`pyarrow<18`, `streamlit`).
2. Đã bổ sung `src/paper_export.py` và khung thư mục `paper/` (`IEEEtran.cls`, `figures/`, `sections/`, `tables/`) phục vụ xuất hình/bảng LaTeX; tiếp tục hoàn thiện bài báo IEEE Conference theo quy trình riêng của nhóm.
3. **Cập nhật `colab/DSADS_HAR_Colab.ipynb` (02/12/2026 — cần Run All lại trên Colab T4 GPU):**
   - Sửa phần Fine-tune / Freeze đúng tinh thần học thuật & kỹ thuật PyTorch: đối chiếu **From Scratch** (`MAX_EPOCHS=20`, `patience=6`) với **Self-Supervised Pretraining (Masked Time-Series Reconstruction không nhãn trên `X_train` `p1–p5`) → Linear Probing (khóa thật cả `requires_grad=False` lẫn `BatchNorm1d`/`Dropout` `.eval()`) → Full Fine-tuning (Discriminative LR)**; chọn checkpoint thắng CHỈ theo Val `p6`.
   - Bổ sung lưu đầy đủ tham số & artifact contract: `dl_norm_stats.npz`, checkpoint DL trọn gói (`inception_time_best.pt`, `tst_best.pt` kèm `model_config`, `norm_mean`/`norm_std`, `label_mapping`, `seed`, `stage`), `scaler_ml.joblib`, `svm_baseline.joblib`, `umap_svm_20d.joblib`, `umap_2d.joblib`, `split_manifest.csv`, `run_config.json`, `environment.txt`, và bước **CPU Reload Verification** trước khi nén `outputs_dsads.zip`.
   - Đã xóa sạch outputs cũ của các cell đã sửa để không giữ số liệu cũ cho code mới.
