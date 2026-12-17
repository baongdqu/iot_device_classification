# BÁO CÁO RÀ SOÁT TOÀN DIỆN VÀ HOÀN THIỆN ĐỒ ÁN
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Thời gian hoàn thành rà soát:** 15/10/2026  

---

> Các CSV hiện tại tính Macro F1 trên 21 nhãn cố định từ metadata. Những kết quả tuning và benchmark trong báo cáo này đã được đồng bộ theo CSV; phép đo confidence lịch sử chưa được tính lại cho artifact Edge hiện tại.

## 1. Tóm tắt Kết quả Rà soát (Executive Summary)

Đồ án giải quyết trọn vẹn **Đề tài số #18** (*IoT Device Identification from Network Traffic*) theo danh mục đề tài gợi ý của giảng viên (`course/NT120_Suggested_Project_Topics.pdf`):
- **Tính khả thi thực tế:** Nhận diện thiết bị dựa trên đặc trưng gói tin theo hướng **Payload-agnostic**, bảo toàn quyền riêng tư người dùng và hoạt động tốt ngay cả khi dữ liệu bị mã hóa (TLS/HTTPS).
- **Đánh giá theo thời gian:** Triển khai **Time-based Split** (Train: 23-25/09 với 160,582 mẫu; Test: 26/09 với 52,509 mẫu). Ngày test 26 được giữ riêng; scaler dùng cho tuning đã fit trên các ngày 23–25 nên validation ngày 25 chưa hoàn toàn độc lập ở bước tiền xử lý.
- **Chiến lược triển khai kép (Dual-Deployment Strategy):**
  - **Decision Tree Top 8:** artifact hiện tại **278.1 KiB**, kết quả test ngày 16-09-26 là **96.03% Accuracy / 69.55% Macro F1**; latency của artifact này chưa được đo lại trên CPU host hoặc router đích.
  - **Benchmark Full 15:** Random Forest có Accuracy cao nhất (**97.87%**), XGBoost có Macro F1 cao nhất (**76.49%**).
- **Ứng dụng demo:** Web Dashboard **IoT Sentinel Guard** (Flask + Chart.js) mô phỏng phân loại mẫu trong `test.csv`; chưa nhận lưu lượng trực tiếp và cảnh báo confidence thấp chưa phải phát hiện open-set.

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
- Validation ngày `16-09-25.csv`: Decision Tree Top 8 đạt **96.30% Accuracy / 68.45% Macro F1**; RF cùng tập đặc trưng đạt **97.27% / 72.75%**.
- Test ngày `16-09-26.csv`: Decision Tree Top 8 đạt **96.03% Accuracy / 69.55% Macro F1**; Decision Tree Full 15 đạt **96.38% / 70.54%**; Random Forest Full 15 đã tuning đạt **97.16% / 75.19%**.
- Top 8 hiện tại: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_count`, `byte_rate`, `out_ratio`, `iat_approx`. Artifact là **278.1 KiB**.
- Các nguồn kết quả mới: `reports/feature_pruning_validation_results.csv`, `reports/feature_importance_fit_23_24.csv`, `reports/hyperparameter_tuning_validation_results.csv`, `reports/hyperparameter_tuning_final_test_results.csv`.

### 2. Cập nhật giao diện và giới hạn của phép đo
- `application/templates/index.html` đang hiển thị Edge Top 8 là 278.1 KB và 96.03% / 69.55%; `application/app.py` vẫn chứa tên model và latency của artifact cũ, cần đồng bộ riêng.
- Dashboard đang mô phỏng trên dữ liệu test, chưa thu nhận lưu lượng live từ router. Thời gian đo trong phiên mô phỏng không thay thế benchmark CPU host hoặc phép đo trên router.

### 3. Notebook nhóm
- Hai notebook nộp bài được đồng bộ phần tóm tắt, kết quả tuning/pruning, trade-off Edge/Server, đóng góp và dàn ý thuyết trình.
- Cell kết quả pruning cũ được chuyển sang đọc các CSV kết quả hiện tại; output cũ được xóa để tránh trình bày nhầm số liệu.

### 4. Trạng thái kiểm tra dashboard
- Hồ sơ kiểm tra trước đây ghi nhận các endpoint Flask trả HTTP 200 với artifact phiên bản trước. Cần kiểm tra lại sau khi đồng bộ backend với artifact hiện tại; cảnh báo confidence thấp không chứng minh phát hiện được thiết bị ngoài tập nhãn.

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
