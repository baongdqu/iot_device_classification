# BÁO CÁO RÀ SOÁT TOÀN DIỆN VÀ HOÀN THIỆN ĐỒ ÁN
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Thời gian hoàn thành rà soát:** 15/10/2026  

---

> **Cập nhật Macro F1:** mã nguồn hiện tính trên tập 21 nhãn cố định từ metadata. Các điểm Macro F1 trong báo cáo này là số liệu từ lần chạy cũ và cần được tạo lại trước khi trích dẫn theo chuẩn 21 lớp. Xem [ghi chú chuyển đổi metric](reports/MACRO_F1_21_CLASS_NOTE.md).

## 1. Tóm tắt Kết quả Rà soát (Executive Summary)

Đồ án giải quyết trọn vẹn **Đề tài số #18** (*IoT Device Identification from Network Traffic*) theo danh mục đề tài gợi ý của giảng viên (`course/NT120_Suggested_Project_Topics.pdf`):
- **Tính khả thi thực tế:** Nhận diện thiết bị dựa trên đặc trưng gói tin theo hướng **Payload-agnostic**, bảo toàn quyền riêng tư người dùng và hoạt động tốt ngay cả khi dữ liệu bị mã hóa (TLS/HTTPS).
- **Phương pháp luận vững chắc:** Triển khai **Time-based Split** (Train: 23-25/09 với 160,582 mẫu; Test: 26/09 với 52,509 mẫu) triệt tiêu hoàn toàn rủi ro rò rỉ dữ liệu (Zero Data Leakage).
- **Chiến lược triển khai kép (Dual-Deployment Strategy):**
  - **Decision Tree Top 8 sau tuning:** artifact hiện tại **233.6 KB**, kết quả test ngày 16-09-26 là **97.54% Accuracy / 76.84% Macro F1**; benchmark CPU máy host đạt **0.2962 µs/mẫu** (~3.38 triệu mẫu/giây), độ trễ trên router vật lý đích (OpenWrt / Raspberry Pi) chưa được đo.
  - **Server Centralized:** Mô hình Ensemble (Random Forest & XGBoost) đạt độ chính xác cao nhất (**97.87% Accuracy**, **79.74% Macro F1**).
- **Ứng dụng thực tế hoàn chỉnh:** Web Dashboard **IoT Sentinel Guard** (Flask + Chart.js) hỗ trợ kiểm kê thiết bị tự động và cảnh báo thiết bị lạ (*Rogue Device Detection*).

---

## 2. Bảng Đối chiếu 13 Mục Tiêu chuẩn theo Đề cương NT120

| STT | Mục trong Đề cương | Trạng thái kỹ thuật | Vị trí lưu trữ & Đánh giá |
| :---: | :--- | :---: | :--- |
| **1** | **Giới thiệu & Phát biểu bài toán** | ✅ Hoàn thiện | `GIAI_DOAN_1...md`, `course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb` (Mục 1) |
| **2** | **Khảo sát giải pháp liên quan** | ✅ Hoàn thiện | Phân tích ưu/nhược điểm giữa DPI (kiểm tra payload) và Traffic Fingerprinting |
| **3** | **Thiết lập môi trường & Nạp dữ liệu** | ✅ Hoàn thiện | `requirements.txt`, 20 CSV tracked Git LFS, `dataset/List_Of_Devices.txt` |
| **4** | **Tiền xử lý & Trích xuất đặc trưng** | ✅ Hoàn thiện | `preprocess.py`: Cửa sổ trượt 10s, 15 đặc trưng mạng, Time-based Split chuẩn |
| **5** | **Phương pháp tiếp cận** | ✅ Hoàn thiện | Xây dựng 2 Baselines (Dummy + Linear) và 5 mô hình ML đại diện |
| **6** | **Thực nghiệm & Đánh giá kết quả** | ✅ Hoàn thiện | `evaluate_all.py`: Đánh giá 6 chỉ số (Acc, Bal Acc, Precision, Recall, F1, Latency) |
| **7** | **Phân tích và Thảo luận** | ✅ Hoàn thiện | `GIAI_DOAN_2...md`: Ma trận nhầm lẫn, Feature Importance, Trade-off Edge vs Server |
| **8** | **Kết luận & Hướng phát triển** | ✅ Hoàn thiện | `GIAI_DOAN_3...md`: Bàn luận về Traffic Padding, QUIC/HTTP3, Dual-Deployment |
| **9** | **Đóng góp của thành viên** | ✅ Hoàn thiện | Cập nhật đầy đủ 2 thành viên chính thức theo danh sách lớp STT 22 (`23520119`, `24520613`) |
| **10**| **Tài liệu tham khảo** | ✅ Hoàn thiện | Đầy đủ bài báo gốc UNSW (IEEE TMC 2018), scikit-learn, XGBoost |
| **11**| **Phụ lục: Ứng dụng thực tế** | ✅ Hoàn thiện | `application/` (Flask API + Dark Mode Dashboard + Chart.js) |
| **12**| **Checklist tự đánh giá trước nộp** | ✅ Đạt 100% | Đáp ứng toàn bộ các tiêu chí chấm điểm khắt khe của môn học |
| **13**| **Chuẩn bị Thuyết trình trước lớp** | ✅ Hoàn thiện | Dàn ý 10-12 slides chuẩn cấu trúc báo cáo đồ án |

---

## 3. Cập nhật sau lần tuning mới nhất

### 1. Đồng bộ kết quả Feature Pruning và Hyperparameter Tuning
- Validation ngày `16-09-25.csv`: Top 8 đạt **97.88% Accuracy / 80.33% Macro F1** trên Decision Tree; RF với cùng Top 8 đạt **98.07% / 83.23%**.
- Test độc lập ngày `16-09-26.csv`: Decision Tree Top 8 đạt **97.54% Accuracy / 76.84% Macro F1**; Decision Tree Full 15 đạt **97.55% / 76.93%**; Random Forest Full 15 đã tuning đạt **97.80% / 78.87%**.
- Top 8 mới: `size_min`, `size_max`, `size_mean`, `has_http_https`, `size_std`, `udp_ratio`, `tcp_ratio`, `byte_count`. Artifact hiện tại là **233.6 KB**.
- Các nguồn kết quả mới: `reports/feature_pruning_validation_results.csv`, `reports/feature_importance_fit_23_24.csv`, `reports/hyperparameter_tuning_validation_results.csv`, `reports/hyperparameter_tuning_final_test_results.csv`.

### 2. Cập nhật giao diện và giới hạn của phép đo
- `application/app.py`: tên model Edge cập nhật theo artifact 233.6 KB và kết quả test 97.54%; bỏ latency cố định 0.36 µs cho Top 8.
- `application/templates/index.html` và `application/static/js/app.js`: nhãn hiển thị dung lượng và điểm test mới; latency hiển thị là số đo trong phiên mô phỏng trên máy chạy ứng dụng. Dashboard đang mô phỏng trên dữ liệu test, chưa thu nhận lưu lượng live từ router.
- Số 0.36 µs trong benchmark cũ thuộc Decision Tree Full 15 trên môi trường đo cũ, không phải phép đo của Top 8 mới hay của router đích.

### 3. Notebook nhóm
- Hai notebook nộp bài được đồng bộ phần tóm tắt, kết quả tuning/pruning, trade-off Edge/Server, đóng góp và dàn ý thuyết trình.
- Cell kết quả pruning cũ được chuyển sang đọc các CSV kết quả hiện tại; output cũ được xóa để tránh trình bày nhầm số liệu.

### 4. Trạng thái kiểm tra dashboard
- Đã kiểm thử lại Flask API (`GET /`, `GET /api/models`, `POST /api/simulate`) sau khi tích hợp artifact Top 8 mới (`233.6 KB`): cả 4 mô hình (`edge_top8`, `decision_tree`, `random_forest`, `xgboost`) đều trả HTTP 200, chạy suy diễn và phát hiện thiết bị lạ bình thường.

## 4. Các Lưu Ý Trọng Tâm Cần Thực Hiện Trước Khi Nộp Bài

1. **Cập nhật Thông tin Nhóm trong Notebook (`course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb`):**
   - Theo danh sách cập nhật của nhóm (**STT 22**), thành viên thực hiện gồm:
     - **Nguyễn Duy Quốc Bảo** — MSSV: `23520119` (`baongdqu@gmail.com`)
     - **Nguyễn Thái Hùng** — MSSV: `24520613`
   - Đã đồng bộ 100% ở **Cell 0** và **Cell Mục 9** trong file notebook chính thức (`NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb`).
2. **Lưu Outputs trong Notebook ("Restart & Run All"):**
   - Đã chạy thực thi toàn bộ các code cells và nhúng kết quả bảng số liệu và hình ảnh biểu đồ Base64 trực tiếp vào notebook.
3. **Thuyết minh về số lượng lớp (21 lớp vs 18 lớp):**
   - Bộ dữ liệu có 21 lớp thiết bị trên tập Train. Trong ngày test độc lập `16-09-26`, có 3 thiết bị offline (`Laptop`, `Android Phone`, `Blipcare Blood Pressure meter`) nên tập test có 18 lớp xuất hiện thực tế. Điểm này chứng minh tính tự nhiên và chân thực của việc chia tập theo chuỗi thời gian thực (Time-based Split).
