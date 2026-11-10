"""
Sinh báo cáo tiến độ học thuật độc lập dạng PDF (BaoCao_TienDo_DSADS.pdf)
Tổng hợp từ 3 Notebooks: EDA, SVM/UMAP Baseline, Deep Learning (InceptionTime & TST)
Đọc trực tiếp số liệu đã kiểm chứng từ reports/model_comparison.json và reports/svm_results.json.

LƯU Ý: Tuyệt đối KHÔNG can thiệp, ghi đè hoặc biên dịch phần LaTeX trong reports/latex/
vì bài báo IEEE Conference đang được nhóm thực hiện thủ công trong một quy trình riêng.
"""
import json
import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
reports_dir = ROOT / "reports"
fig_dir = reports_dir / "figures"

# 1. Nạp số liệu thực nghiệm đã xác minh từ JSON
with open(reports_dir / "model_comparison.json", "r", encoding="utf-8") as f:
    model_comp = json.load(f)

with open(reports_dir / "svm_results.json", "r", encoding="utf-8") as f:
    svm_res = json.load(f)

# 2. Đọc ảnh đồ thị base64
def get_b64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

b64_overall = get_b64(fig_dir / "diagram_overall_pipeline.png")
b64_svm = get_b64(fig_dir / "diagram_svm_umap_pipeline.png")
b64_incep = get_b64(fig_dir / "diagram_inception_architecture.png")
b64_tst = get_b64(fig_dir / "diagram_transformer_architecture.png")
b64_curves = get_b64(fig_dir / "deep_learning_training_curves.png")

# Trích xuất các số liệu hiển thị
cv_acc_str = f"{svm_res['cv_5fold']['accuracy_mean']*100:.2f}% ± {svm_res['cv_5fold']['accuracy_std']*100:.2f}%"
cv_f1_str = f"{svm_res['cv_5fold']['macro_f1_mean']:.4f} ± {svm_res['cv_5fold']['macro_f1_std']:.4f}"

# 3. Xây dựng nội dung HTML báo cáo học thuật chuẩn mực
html_template = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Báo Cáo Tiến Độ Đồ Án Data Mining - DSADS</title>
<style>
  @page {
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @bottom-right {
      content: "Trang " counter(page);
      font-size: 9pt;
      font-family: 'Times New Roman', serif;
      color: #555;
    }
    @bottom-left {
      content: "Đồ án Khai phá Dữ liệu - Trường ĐH Nông Lâm TP.HCM";
      font-size: 9pt;
      font-family: 'Times New Roman', serif;
      color: #555;
    }
  }

  body {
    font-family: 'Times New Roman', Times, serif;
    font-size: 11pt;
    line-height: 1.5;
    color: #111;
    margin: 0;
    padding: 0;
    background: #fff;
  }

  /* Bìa báo cáo */
  .title-page {
    page-break-after: always;
    text-align: center;
    padding-top: 50px;
  }
  .univ-title {
    font-size: 13pt;
    font-weight: bold;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 5px;
  }
  .faculty-title {
    font-size: 12pt;
    font-weight: bold;
    text-transform: uppercase;
    color: #1a237e;
    margin-bottom: 25px;
  }
  .divider-title {
    width: 140px;
    height: 1.5px;
    background: #222;
    margin: 0 auto 50px auto;
  }
  .report-label {
    font-size: 14pt;
    font-weight: bold;
    color: #0d47a1;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 20px;
  }
  .main-topic {
    font-size: 18pt;
    font-weight: bold;
    line-height: 1.4;
    color: #1a237e;
    max-width: 90%;
    margin: 0 auto 30px auto;
    text-transform: uppercase;
  }
  .sub-topic {
    font-size: 12pt;
    font-style: italic;
    color: #444;
    margin-bottom: 70px;
    max-width: 85%;
    margin-left: auto;
    margin-right: auto;
  }
  .meta-box {
    margin-top: 60px;
    text-align: left;
    display: inline-block;
    font-size: 11.5pt;
    line-height: 1.8;
    border-left: 3px solid #0d47a1;
    padding-left: 20px;
  }
  .date-footer {
    margin-top: 90px;
    font-size: 11pt;
    color: #555;
  }

  /* Heading */
  h1 {
    font-size: 14pt;
    color: #0d47a1;
    text-transform: uppercase;
    border-bottom: 1.5px solid #0d47a1;
    padding-bottom: 4px;
    margin-top: 24px;
    margin-bottom: 12px;
    page-break-after: avoid;
  }
  h2 {
    font-size: 12pt;
    color: #1a237e;
    margin-top: 18px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }
  h3 {
    font-size: 11pt;
    font-weight: bold;
    color: #333;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }

  p {
    margin-top: 0;
    margin-bottom: 10px;
    text-align: justify;
  }

  /* Bảng biểu học thuật */
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 14px 0;
    font-size: 9.5pt;
    page-break-inside: avoid;
  }
  th, td {
    padding: 6px 8px;
    text-align: left;
  }
  th {
    border-top: 2px solid #222;
    border-bottom: 1.5px solid #222;
    font-weight: bold;
    background-color: #f8f9fa;
  }
  td {
    border-bottom: 1px solid #ddd;
  }
  tr:last-child td {
    border-bottom: 2px solid #222;
  }
  .text-center { text-align: center; }
  .text-right { text-align: right; }

  /* Hình ảnh */
  .figure-box {
    text-align: center;
    margin: 16px 0;
    page-break-inside: avoid;
  }
  .figure-box img {
    max-width: 95%;
    height: auto;
    border: 1px solid #e0e0e0;
    border-radius: 4px;
  }
  .caption {
    font-size: 9pt;
    font-style: italic;
    color: #444;
    margin-top: 6px;
  }

  /* Khối nổi bật / Alert */
  .highlight-box {
    background-color: #f4f6f9;
    border-left: 4px solid #1976d2;
    padding: 10px 14px;
    margin: 14px 0;
    font-size: 10pt;
  }
  .academic-note {
    font-weight: bold;
    color: #0d47a1;
  }

  code {
    font-family: 'Courier New', Courier, monospace;
    background-color: #f1f3f4;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 9.5pt;
  }
</style>
</head>
<body>

<!-- TRANG BÌA -->
<div class="title-page">
  <div class="univ-title">TRƯỜNG ĐẠI HỌC NÔNG LÂM TP. HỒ CHÍ MINH</div>
  <div class="faculty-title">KHOA CÔNG NGHỆ THÔNG TIN</div>
  <div class="divider-title"></div>

  <div class="report-label">BÁO CÁO TIẾN ĐỘ ĐỒ ÁN</div>
  <div class="main-topic">Nhận Diện Hoạt Động Con Người Từ Cảm Biến Quán Tính (DSADS)</div>
  <div class="sub-topic">Khảo Sát Ảnh Hưởng Của Kỹ Thuật Giảm Chiều UMAP Và So Sánh Ba Họ Mô Hình: Machine Learning (SVM), CNN (InceptionTime) Và Transformer (TST)</div>

  <div class="meta-box">
    <strong>Môn học:</strong> Khai phá Dữ liệu (Data Mining)<br>
    <strong>Tập dữ liệu:</strong> Daily and Sports Activities Dataset (UCI DSADS)<br>
    <strong>Quy mô dữ liệu:</strong> 9.120 mẫu, 19 hoạt động, 8 người, 45 kênh cảm biến (125 × 45)<br>
    <strong>Ba họ mô hình:</strong> SVM Baseline & UMAP+SVM | InceptionTime (1D CNN) | Time Series Transformer<br>
    <strong>Mã nguồn GitHub:</strong> <a href="https://github.com/VuPhm/data-mining-project" style="color:#0d47a1; text-decoration:none;">https://github.com/VuPhm/data-mining-project</a>
  </div>

  <div class="date-footer">
    Tp. Hồ Chí Minh, Tháng 11 Năm 2026
  </div>
</div>

<!-- NỘI DUNG CHÍNH -->

<h1>1. TỔNG QUAN ĐỀ TÀI & BÀI TOÁN NGHIÊN CỨU</h1>

<h2>1.1. Đặt vấn đề và Mục tiêu Đồ án</h2>
<p>
Nhận diện hoạt động con người (Human Activity Recognition - HAR) từ dữ liệu cảm biến chuyển động quán tính gắn trên cơ thể là một bài toán cốt lõi trong lĩnh vực Khai phá dữ liệu chuỗi thời gian (Time Series Data Mining). Ứng dụng thực tiễn của HAR trải dài từ chăm sóc sức khỏe thông minh (theo dõi bệnh nhân cao tuổi, phát hiện té ngã, phục hồi chức năng) đến giám sát vận động viên thể thao chuyên nghiệp và tương tác người - máy.
</p>
<p>
Đồ án này tập trung giải quyết bài toán phân loại đa lớp (19 hoạt động) trên tập dữ liệu chuẩn <strong>DSADS (Daily and Sports Activities Dataset)</strong> do Đại học Bilkent (Thổ Nhĩ Kỳ) xây dựng và công bố trên UCI Machine Learning Repository. Mục tiêu trọng tâm bao gồm:
</p>
<ul>
  <li>Khảo sát ảnh hưởng của kỹ thuật giảm chiều phi tuyến <strong>UMAP (Uniform Manifold Approximation and Projection)</strong> khi kết hợp với mô hình Machine Learning cổ điển.</li>
  <li>Hiện thực hóa và so sánh định lượng ba họ mô hình đại diện cho ba trường phái học máy trên chuỗi thời gian:
    <ol>
      <li><strong>Machine Learning truyền thống</strong>: Support Vector Machine (SVM) trên vector đặc trưng thống kê miền thời gian (315 chiều).</li>
      <li><strong>Mạng nơ-ron tích chập 1D (CNN)</strong>: <strong>InceptionTime</strong> - kiến trúc hiện đại khai thác tích chập đa tỷ lệ trên chuỗi cảm biến đa kênh.</li>
      <li><strong>Kiến trúc biến đổi (Transformer)</strong>: <strong>Time Series Transformer (TST)</strong> - khai thác cơ chế tự chú ý (Self-Attention) nắm bắt phụ thuộc toàn cục.</li>
    </ol>
  </li>
  <li>Đảm bảo quy trình thực nghiệm chuẩn mực học thuật, tuyệt đối chống rò rỉ dữ liệu (leakage-free) theo phân chia đối tượng độc lập (Subject-wise split).</li>
</ul>

<div class="figure-box">
  <img src="data:image/png;base64,__OVERALL_IMG__" alt="Sơ đồ luồng tổng thể">
  <div class="caption">Hình 1: Sơ đồ luồng xử lý và thực nghiệm tổng thể của đồ án DSADS</div>
</div>

<hr style="border:none; border-top:1px solid #ddd; margin: 25px 0;">

<h1>2. TỔNG QUAN TẬP DỮ LIỆU DSADS & TIỀN XỬ LÝ (TỔNG HỢP NOTEBOOK 01)</h1>

<h2>2.1. Cấu trúc Dữ liệu Đa Cảm Biến & Phân Phối Nhãn</h2>
<p>
Tập dữ liệu DSADS gồm các chuỗi thời gian thu thập từ <strong>5 thiết bị cảm biến quán tính (IMU)</strong> gắn tại 5 vị trí giải phẫu trên cơ thể của <strong>8 đối tượng tình nguyện viên</strong> (4 nam, 4 nữ, tuổi 20–30):
</p>
<ul>
  <li><strong>Vị trí cảm biến</strong>: Thân người (Torso - <code>T</code>), Cánh tay phải (Right Arm - <code>RA</code>), Cánh tay trái (Left Arm - <code>LA</code>), Đùi phải (Right Leg - <code>RL</code>), và Đùi trái (Left Leg - <code>LL</code>).</li>
  <li><strong>Kênh đo lường</strong>: Mỗi cụm IMU ghi nhận đồng thời 3 cảm biến quán tính 3 trục ở tần số lấy mẫu 25 Hz: Gia tốc kế 3D, Con quay hồi chuyển 3D, và Từ kế 3D. Tổng số kênh tín hiệu đồng thời: 5 cụm × (3 + 3 + 3) = <strong>45 kênh</strong>.</li>
  <li><strong>19 hoạt động (<code>a01</code> đến <code>a19</code>)</strong>: Bao gồm nhóm tĩnh (ngồi, đứng, nằm), chuyển tiếp (thang máy), vận động đi lại/chạy và các bài tập thể thao.</li>
  <li><strong>Phân đoạn & Tính cân bằng</strong>: Mỗi hoạt động được thực hiện trong 5 phút, chia thành 60 phân đoạn (mỗi phân đoạn 5 giây × 25 Hz = <strong>125 bước thời gian</strong>). Tổng số mẫu là <strong>9.120 mẫu</strong> ($8 \times 19 \times 60$). Tập dữ liệu có <strong>phân phối nhãn hoàn toàn cân bằng</strong> với đúng 480 mẫu cho mỗi hoạt động (60 phân đoạn × 8 người), không bị hiện tượng mất cân bằng dữ liệu (imbalanced data).</li>
</ul>

<h2>2.2. Kiểm tra Tính Toàn Vẹn & Khảo Sát Hiện Tượng Giá Trị 0</h2>
<p>
Toàn bộ <strong>51.300.000 điểm dữ liệu</strong> (9.120 mẫu × 125 bước × 45 kênh) được quét tự động trong Notebook 01:
</p>
<div class="highlight-box">
  <strong>Kết quả kiểm tra toàn vẹn:</strong> Dữ liệu đạt độ sạch <strong>100%</strong>, hoàn toàn không có giá trị khuyết (NaN) hoặc vô cực (Inf). Mọi tệp phân đoạn đều khớp chính xác ma trận kích thước 125 × 45.
</div>

<p>
<strong>Quan sát và Giả thuyết về 312.927 Giá Trị 0.000 (0.610%):</strong>
</p>
<ul>
  <li><strong>Kết quả quan sát thực nghiệm</strong>: Có 312.927 điểm mang giá trị 0.000. Trong đó, <strong>99.943% (312.750 giá trị)</strong> xuất hiện tập trung ở 25 mẫu cuối (từ bước 100 đến 124, tức 1.0 giây cuối cùng) ở đúng 278 phân đoạn thuộc 3 hoạt động: thang máy <code>a05</code>, <code>a06</code> và nhảy bật cóc <code>a18</code>. 177 giá trị 0 còn lại là các điểm cắt không tự nhiên (Physical Zero-Crossings) khi gia tốc đổi chiều. Độ lệch chuẩn nhỏ nhất trên tất cả 45 kênh là σ<sub>min</sub> = 0.000503 > 0, khẳng định phương sai luôn dương và an toàn tuyệt đối cho chuẩn hóa z-score.</li>
  <li><strong>Giả thuyết nghiên cứu</strong>: Hiện tượng tập trung số 0 ở 1 giây cuối của các hoạt động kết thúc sớm phù hợp với giả thuyết về kỹ thuật <em>Tail Zero-Padding</em> nhằm đưa các phân đoạn về độ dài cố định 5 giây (125 bước) theo định dạng ma trận chuẩn của bài báo gốc Barshan & Yüksek (2014). Đây là giả thuyết giải thích dựa trên đặc trưng hình học của dữ liệu, cần đối chiếu thêm với tài liệu mô tả chi tiết của tác giả.</li>
</ul>

<h2>2.3. Quy Chuẩn Phân Chia Tập Dữ Liệu Chống Rò Rỉ (Subject-wise Split)</h2>
<p>
Để đánh giá chính xác khả năng nhận diện trên người dùng mới ngoài thực tế (Subject-independent HAR), tập dữ liệu được phân chia theo từng cá nhân độc lập:
</p>
<table>
  <thead>
    <tr>
      <th>Tập dữ liệu</th>
      <th>Đối tượng (Subjects)</th>
      <th class="text-center">Số lượng mẫu</th>
      <th class="text-center">Tỷ lệ</th>
      <th>Mục đích sử dụng</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Train</strong></td>
      <td><code>p1</code>, <code>p2</code>, <code>p3</code>, <code>p4</code>, <code>p5</code></td>
      <td class="text-center">5.700 mẫu</td>
      <td class="text-center">62.5%</td>
      <td>Học trọng số mô hình, fit scaler, fit UMAP và thực thi 5-Fold GroupKFold CV</td>
    </tr>
    <tr>
      <td><strong>Validation</strong></td>
      <td><code>p6</code></td>
      <td class="text-center">1.140 mẫu</td>
      <td class="text-center">12.5%</td>
      <td>Kiểm tra chọn lọc mô hình và so sánh công bằng giữa các kiến trúc</td>
    </tr>
    <tr>
      <td><strong>Test</strong></td>
      <td><code>p7</code>, <code>p8</code></td>
      <td class="text-center">2.280 mẫu</td>
      <td class="text-center">25.0%</td>
      <td>Đánh giá tổng quát hóa cuối cùng trên các đối tượng chưa từng huấn luyện</td>
    </tr>
  </tbody>
</table>

<hr style="border:none; border-top:1px solid #ddd; margin: 25px 0;">

<h1>3. HỌ MÔ HÌNH MACHINE LEARNING: SVM & KHẢO SÁT UMAP (TỔNG HỢP NOTEBOOK 02)</h1>

<h2>3.1. Trích Xuất Đặc Trưng Thống Kê & Kiểm Chứng Chéo GroupKFold</h2>
<p>
Từ 45 kênh tín hiệu, trích xuất 7 đại lượng thống kê (mean, std, min, max, median, skewness, kurtosis), tạo thành vector <strong>315 chiều</strong>. Bộ chuẩn hóa <code>StandardScaler</code> chỉ được fit trên tập Train (p1–p5).
</p>
<p>
Thực hiện <strong>GroupKFold CV (5 Folds)</strong> theo đối tượng trên tập Train (mỗi fold tách 1 người làm validation nội bộ, các bước tiền xử lý được fit độc lập trong từng fold):
</p>
<ul>
  <li><strong>Accuracy trung bình qua 5 Folds</strong>: <strong>__CV_ACC__</strong></li>
  <li><strong>Macro-F1 trung bình qua 5 Folds</strong>: <strong>__CV_F1__</strong></li>
</ul>

<div class="figure-box">
  <img src="data:image/png;base64,__SVM_IMG__" alt="Sơ đồ SVM và UMAP">
  <div class="caption">Hình 2: Sơ đồ luồng xử lý thực nghiệm SVM Baseline và nhánh khảo sát giảm chiều UMAP</div>
</div>

<h2>3.2. Kết Quả Thử Nghiệm SVM Baseline và UMAP + SVM</h2>
<p>
Mô hình SVM RBF Baseline ($C=3.0, \gamma=0.0015$) và nhánh UMAP giảm chiều phi tuyến (từ 315 xuống 20 chiều) được đánh giá trên tập Validation (p6) và Test (p7–p8):
</p>
<table>
  <thead>
    <tr>
      <th>Pipeline</th>
      <th>Dạng đặc trưng</th>
      <th class="text-center">Số Support Vectors</th>
      <th class="text-center">Val Acc</th>
      <th class="text-center">Val Macro-F1</th>
      <th class="text-center">Test Acc</th>
      <th class="text-center">Test Macro-F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>SVM Baseline (RBF)</strong></td>
      <td>Thống kê 315 chiều</td>
      <td class="text-center">__BASE_SVS__ SVs</td>
      <td class="text-center">__BASE_VAL_ACC__</td>
      <td class="text-center">__BASE_VAL_F1__</td>
      <td class="text-center"><strong>__BASE_TEST_ACC__</strong></td>
      <td class="text-center"><strong>__BASE_TEST_F1__</strong></td>
    </tr>
    <tr>
      <td><strong>UMAP (20D) + SVM</strong></td>
      <td>Chiếu phi tuyến 20 chiều</td>
      <td class="text-center">__UMAP_SVS__ SVs</td>
      <td class="text-center">__UMAP_VAL_ACC__</td>
      <td class="text-center">__UMAP_VAL_F1__</td>
      <td class="text-center">__UMAP_TEST_ACC__</td>
      <td class="text-center">__UMAP_TEST_F1__</td>
    </tr>
  </tbody>
</table>

<div class="highlight-box">
  <span class="academic-note">Phân tích học thuật về ảnh hưởng của kỹ thuật giảm chiều UMAP:</span><br>
  - <strong>Quan sát thực nghiệm</strong>: Khi giảm chiều không giám sát từ 315 xuống 20 chiều, Macro-F1 của SVM trên Validation giảm từ 85.86% xuống 66.62% (giảm gần 20 điểm phần trăm). Trên tập Test, độ chính xác giảm từ 87.15% xuống 72.72%.<br>
  - <strong>Giả thuyết nghiên cứu</strong>: UMAP tối ưu hóa cấu trúc topo mờ không có nhãn giám sát, có xu hướng co cụm các mẫu gần nhau trong không gian hình học. Với dữ liệu HAR, các hoạt động có cơ chế chuyển động gần giống nhau (như đi bộ bãi xe <code>a09</code> vs đi bộ máy phẳng <code>a10</code>) có thể bị nén chồng lấn, làm suy yếu khả năng tìm siêu phẳng phân cách cực đại của SVM. Đồng thời, việc nén 94% số chiều có thể đã làm mất các đặc trưng xung cực trị quan trọng.
</div>

<hr style="border:none; border-top:1px solid #ddd; margin: 25px 0;">

<h1>4. HỌ MÔ HÌNH DEEP LEARNING: INCEPTIONTIME & TRANSFORMER (TỔNG HỢP NOTEBOOK 03)</h1>

<h2>4.1. Tiền Xử Lý Chuỗi Thời Gian Trực Tiếp</h2>
<p>
Dữ liệu chuỗi thời gian được chuẩn hóa Channel-wise Standardization độc lập trên từng kênh dựa trên tham số trung bình và độ lệch chuẩn tính trên tập Train (p1–p5). Dữ liệu được cấp phát trực tiếp dưới dạng tensor $(N, 45, 125)$ cho InceptionTime và $(N, 125, 45)$ cho Time Series Transformer.
</p>

<h2>4.2. Kiến Trúc InceptionTime (1D CNN Đa Tỷ Lệ) & Time Series Transformer</h2>
<ul>
  <li><strong>InceptionTime (465.491 tham số)</strong>: Khối Bottleneck Conv1D (45 → 32 kênh), 3 nhánh tích chập với các kernel kích thước <strong>(9, 19, 39)</strong> ứng với các cửa sổ thời gian 0.36s, 0.76s và 1.56s tại 25 Hz (bao quát chu kỳ bước chân), nhánh MaxPool1D bảo toàn xung đỉnh, và kết nối thặng dư Residual Shortcut.</li>
  <li><strong>Time Series Transformer (75.283 tham số)</strong>: Lớp chiếu tuyến tính 45 → 64 chiều, mã hóa vị trí Sinusoidal Positional Encoding, 2 tầng Transformer Encoder gồm 4 Attention Heads ($d_k = 16$), FFN ẩn 128 chiều, và Global Average Pooling.</li>
</ul>

<div class="figure-box">
  <img src="data:image/png;base64,__INCEP_IMG__" alt="Kiến trúc InceptionTime">
  <div class="caption">Hình 3: Sơ đồ kiến trúc chi tiết mô hình InceptionTime 1D CNN</div>
</div>

<div class="figure-box">
  <img src="data:image/png;base64,__TST_IMG__" alt="Kiến trúc Time Series Transformer">
  <div class="caption">Hình 4: Sơ đồ kiến trúc mô hình Time Series Transformer (TST)</div>
</div>

<h2>4.3. Động Học Huấn Luyện & Biểu Đồ So Sánh Loss / Macro-F1</h2>
<p>
Cả hai mô hình được huấn luyện bằng <code>CrossEntropyLoss</code>, tối ưu hóa bằng <code>AdamW</code> ($lr = 10^{-3}$, <code>weight_decay = 1e-4</code>) kết hợp <code>CosineAnnealingLR</code> trong 15 epochs với batch size 64:
</p>

<div class="figure-box">
  <img src="data:image/png;base64,__CURVES_IMG__" alt="Đường cong huấn luyện Deep Learning">
  <div class="caption">Hình 5: Đường cong Validation Loss và Validation Macro-F1 theo Epoch của InceptionTime và TST trên đối tượng p6</div>
</div>

<div class="highlight-box">
  <span class="academic-note">So sánh động học học máy giữa CNN và Transformer:</span><br>
  - <strong>Quan sát thực nghiệm</strong>: InceptionTime hội tụ rất nhanh, đạt 88.90% Macro-F1 ngay từ Epoch 1 và đạt đỉnh ở Epoch 2 (92.61%). TST khởi đầu ở 76.25% tại Epoch 1 và cần đến Epoch 5 để đạt đỉnh 92.12%. Trên tập Test (p7–p8), InceptionTime đạt 81.45% Accuracy, cao hơn so với 76.67% của TST.<br>
  - <strong>Giả thuyết nghiên cứu</strong>: CNN 1D có Inductive Bias mạnh mẽ (tính cục bộ thời gian và bất biến tịnh tiến), rất phù hợp với việc bắt các mẫu dao động tuần hoàn trên tập dữ liệu kích thước vừa phải (5.700 mẫu train). Trong khi đó, Transformer không có thiên kiến cục bộ mà phải học tương quan toàn cục giữa mọi cặp bước thời gian, nên thường đòi hỏi quy mô mẫu lớn hơn để đạt độ tổng quát hóa tương đương.
</div>

<hr style="border:none; border-top:1px solid #ddd; margin: 25px 0;">

<h1>5. BẢNG TỔNG HỢP ĐỐI CHIẾU 4 PIPELINES & KẾT LUẬN THỰC NGHIỆM</h1>

<p>
Bảng dưới đây tổng hợp đầy đủ các chỉ số hiệu năng thực tế được đo lường đồng bộ trên cùng tập dữ liệu DSADS, cùng phân chia Subject-wise split:
</p>

<table>
  <thead>
    <tr>
      <th>Họ mô hình</th>
      <th>Pipeline / Thuật toán</th>
      <th>Dạng đầu vào</th>
      <th class="text-right">Tham số / SVs</th>
      <th class="text-center">Val Acc</th>
      <th class="text-center">Val Macro-F1</th>
      <th class="text-center">Test Acc</th>
      <th class="text-center">Test Macro-F1</th>
      <th class="text-right">Thời gian train</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Machine Learning</strong></td>
      <td><strong>SVM Baseline (RBF)</strong></td>
      <td>Thống kê 315D</td>
      <td class="text-right">__BASE_SVS__ SVs</td>
      <td class="text-center">__BASE_VAL_ACC__</td>
      <td class="text-center">__BASE_VAL_F1__</td>
      <td class="text-center"><strong>__BASE_TEST_ACC__</strong></td>
      <td class="text-center"><strong>__BASE_TEST_F1__</strong></td>
      <td class="text-right">10.2s</td>
    </tr>
    <tr>
      <td><strong>Machine Learning</strong></td>
      <td><strong>UMAP (20D) + SVM</strong></td>
      <td>Chiếu phi tuyến 20D</td>
      <td class="text-right">__UMAP_SVS__ SVs</td>
      <td class="text-center">__UMAP_VAL_ACC__</td>
      <td class="text-center">__UMAP_VAL_F1__</td>
      <td class="text-center">__UMAP_TEST_ACC__</td>
      <td class="text-center">__UMAP_TEST_F1__</td>
      <td class="text-right">15.6s</td>
    </tr>
    <tr>
      <td><strong>Deep Learning (CNN)</strong></td>
      <td><strong>InceptionTime (1D CNN)</strong></td>
      <td>Chuỗi (45, 125)</td>
      <td class="text-right"><strong>__INCEP_PARAMS__</strong></td>
      <td class="text-center"><strong>__INCEP_VAL_ACC__</strong></td>
      <td class="text-center"><strong>__INCEP_VAL_F1__</strong></td>
      <td class="text-center"><strong>__INCEP_TEST_ACC__</strong></td>
      <td class="text-center"><strong>__INCEP_TEST_F1__</strong></td>
      <td class="text-right">459.6s</td>
    </tr>
    <tr>
      <td><strong>Deep Learning (Trans)</strong></td>
      <td><strong>Time Series Transformer</strong></td>
      <td>Chuỗi (125, 45)</td>
      <td class="text-right"><strong>__TST_PARAMS__</strong></td>
      <td class="text-center"><strong>__TST_VAL_ACC__</strong></td>
      <td class="text-center"><strong>__TST_VAL_F1__</strong></td>
      <td class="text-center"><strong>__TST_TEST_ACC__</strong></td>
      <td class="text-center"><strong>__TST_TEST_F1__</strong></td>
      <td class="text-right">241.4s</td>
    </tr>
  </tbody>
</table>

<h3>Kết luận và Định hướng tiếp theo:</h3>
<ol>
  <li><strong>Về hiệu năng phân loại</strong>: Trên tập Validation độc lập (p6), InceptionTime đạt hiệu năng cao nhất (Macro-F1 92.61%), theo sát bởi Transformer (92.12%), vượt trội hơn so với SVM Baseline (85.86%).</li>
  <li><strong>Về tính tổng quát hóa trên người dùng mới (Test p7–p8)</strong>: SVM Baseline đạt 87.15% Accuracy và InceptionTime đạt 81.45% Accuracy. Hiện tượng giảm điểm khi chuyển sang các đối tượng mới phản ánh đặc tính biến thiên sinh học liên cá nhân (Inter-subject variability).</li>
  <li><strong>Kế hoạch tiếp theo</strong>: Hoàn thiện Web Demo tương tác (<code>demo/app.py</code>) với biểu đồ Plotly và phục vụ buổi báo cáo tiến độ với giảng viên.</li>
</ol>

</body>
</html>
"""

# Điền dữ liệu thực tế vào template HTML
html_content = html_template
html_content = html_content.replace("__CV_ACC__", cv_acc_str)
html_content = html_content.replace("__CV_F1__", cv_f1_str)

html_content = html_content.replace("__BASE_SVS__", f"{model_comp['svm_baseline']['support_vectors']:,}")
html_content = html_content.replace("__BASE_VAL_ACC__", f"{model_comp['svm_baseline']['val_accuracy']*100:.2f}%")
html_content = html_content.replace("__BASE_VAL_F1__", f"{model_comp['svm_baseline']['val_macro_f1']:.4f}")
html_content = html_content.replace("__BASE_TEST_ACC__", f"{model_comp['svm_baseline']['test_accuracy']*100:.2f}%")
html_content = html_content.replace("__BASE_TEST_F1__", f"{model_comp['svm_baseline']['test_macro_f1']:.4f}")

html_content = html_content.replace("__UMAP_SVS__", f"{model_comp['svm_umap']['support_vectors']:,}")
html_content = html_content.replace("__UMAP_VAL_ACC__", f"{model_comp['svm_umap']['val_accuracy']*100:.2f}%")
html_content = html_content.replace("__UMAP_VAL_F1__", f"{model_comp['svm_umap']['val_macro_f1']:.4f}")
html_content = html_content.replace("__UMAP_TEST_ACC__", f"{model_comp['svm_umap']['test_accuracy']*100:.2f}%")
html_content = html_content.replace("__UMAP_TEST_F1__", f"{model_comp['svm_umap']['test_macro_f1']:.4f}")

html_content = html_content.replace("__INCEP_PARAMS__", f"{model_comp['inception_time']['trainable_params']:,}")
html_content = html_content.replace("__INCEP_VAL_ACC__", f"{model_comp['inception_time']['val_accuracy']*100:.2f}%")
html_content = html_content.replace("__INCEP_VAL_F1__", f"{model_comp['inception_time']['val_macro_f1']:.4f}")
html_content = html_content.replace("__INCEP_TEST_ACC__", f"{model_comp['inception_time']['test_accuracy']*100:.2f}%")
html_content = html_content.replace("__INCEP_TEST_F1__", f"{model_comp['inception_time']['test_macro_f1']:.4f}")

html_content = html_content.replace("__TST_PARAMS__", f"{model_comp['transformer_tst']['trainable_params']:,}")
html_content = html_content.replace("__TST_VAL_ACC__", f"{model_comp['transformer_tst']['val_accuracy']*100:.2f}%")
html_content = html_content.replace("__TST_VAL_F1__", f"{model_comp['transformer_tst']['val_macro_f1']:.4f}")
html_content = html_content.replace("__TST_TEST_ACC__", f"{model_comp['transformer_tst']['test_accuracy']*100:.2f}%")
html_content = html_content.replace("__TST_TEST_F1__", f"{model_comp['transformer_tst']['test_macro_f1']:.4f}")

# Chèn các ảnh base64
html_content = html_content.replace("__OVERALL_IMG__", b64_overall)
html_content = html_content.replace("__SVM_IMG__", b64_svm)
html_content = html_content.replace("__INCEP_IMG__", b64_incep)
html_content = html_content.replace("__TST_IMG__", b64_tst)
html_content = html_content.replace("__CURVES_IMG__", b64_curves)

# Ghi file HTML
html_path = reports_dir / "BaoCao_TienDo_DSADS.html"
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)
print(f"Đã cập nhật file HTML báo cáo học thuật: {html_path}")

# 4. Biên dịch sang PDF bằng Headless Google Chrome
pdf_path = reports_dir / "BaoCao_TienDo_DSADS.pdf"
chrome_bin = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

cmd = [
    chrome_bin,
    "--headless",
    "--disable-gpu",
    f"--print-to-pdf={pdf_path}",
    "--no-pdf-header-footer",
    f"file://{html_path.resolve()}"
]

print("Đang biên dịch PDF từ HTML bằng Headless Chrome...")
ret = subprocess.run(cmd, capture_output=True, text=True)
if pdf_path.exists() and pdf_path.stat().st_size > 0:
    print(f"XUẤT BẢN THÀNH CÔNG PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
else:
    print(f"Lỗi khi biên dịch PDF: {ret.stderr}")
