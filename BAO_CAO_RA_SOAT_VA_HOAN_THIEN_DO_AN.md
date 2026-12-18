# BÁO CÁO RÀ SOÁT TOÀN DIỆN VÀ HOÀN THIỆN ĐỒ ÁN
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Cập nhật rà soát:** 18/12/2026

---

> Các CSV hiện tại tính Macro F1 trên 21 nhãn cố định từ metadata. Những kết quả tuning và benchmark trong báo cáo này đã được đồng bộ theo CSV; phép đo confidence lịch sử chưa được tính lại cho artifact Edge hiện tại.

## 1. Tóm tắt Kết quả Rà soát (Executive Summary)

Đồ án thực hiện **Đề tài số #18** (*IoT Device Identification from Network Traffic*) trong danh mục gợi ý (`course/NT120_Suggested_Project_Topics.pdf`); nhóm xác nhận giảng viên đã duyệt riêng đề tài này:
- **Tính khả thi thực tế:** Nhận diện thiết bị dựa trên đặc trưng gói tin, không đọc payload nên giảm thu thập nội dung và vẫn có thể dùng với lưu lượng mã hóa (TLS/HTTPS). Metadata lưu lượng vẫn có thể tiết lộ một phần hành vi.
- **Đánh giá theo thời gian:** Benchmark ban đầu train ngày 23–25 (160.582 mẫu) và test ngày 26 (52.509 mẫu). Scaler dùng cho tuning đã fit trên ngày 25 nên validation ngày 25 chưa hoàn toàn độc lập ở bước tiền xử lý. Recheck ứng viên Edge sau đó fit trên ngày 23–26 và dùng ngày 27 để chọn; ngày 28 được giữ cho test cuối.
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
| **9** | **Đóng góp của thành viên** | ✅ Hoàn thiện | Giảng viên xác nhận nhóm gồm 2 thành viên; rubric cho phép mỗi người ghi 100% |
| **10**| **Tài liệu tham khảo** | ✅ Hoàn thiện | Đầy đủ bài báo gốc UNSW (IEEE TMC 2019), scikit-learn, XGBoost |
| **11**| **Phụ lục: Ứng dụng thực tế** | ✅ Hoàn thiện | `application/` (Flask API + Dark Mode Dashboard + Chart.js) |
| **12**| **Checklist tự đánh giá trước nộp** | ⚠️ Còn việc | Cần chốt Edge, đánh giá trên ngày 28, chạy lại notebook và rà soát chéo tài liệu |
| **13**| **Chuẩn bị Thuyết trình trước lớp** | ✅ Hoàn thiện | Dàn ý 10-12 slides chuẩn cấu trúc báo cáo đồ án |

---

## 3. Cập nhật sau lần tuning mới nhất

### 1. Đồng bộ kết quả Feature Pruning và Hyperparameter Tuning
- Validation ngày `16-09-25.csv`: Decision Tree Top 8 đạt **96.30% Accuracy / 68.45% Macro F1**; RF cùng tập đặc trưng đạt **97.27% / 72.75%**.
- Test ngày `16-09-26.csv`: Decision Tree Top 8 đạt **96.03% Accuracy / 69.55% Macro F1**; Decision Tree Full 15 đạt **96.38% / 70.54%**; Random Forest Full 15 đã tuning đạt **97.16% / 75.19%**.
- Top 8 hiện tại: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_count`, `byte_rate`, `out_ratio`, `iat_approx`. Artifact là **278.1 KiB**.
- Các nguồn kết quả mới: `reports/feature_pruning_validation_results.csv`, `reports/feature_importance_fit_23_24.csv`, `reports/hyperparameter_tuning_validation_results.csv`, `reports/hyperparameter_tuning_final_test_results.csv`.

### 1.1 So sánh lại ứng viên Edge trên ngày 27/09
Để không chọn Top 5/Top 8 bằng kết quả test ngày 26, hai ứng viên được fit trên các ngày 23–26 và so sánh trên ngày 27. Scaler chỉ fit trên train; thứ hạng đặc trưng và siêu tham số giữ nguyên từ search trước. Ngày 27 có 51.733 mẫu và 17/21 lớp xuất hiện.

| Ứng viên | Accuracy | Macro F1 (21 lớp) | Macro F1 (17 lớp có mặt) | Balanced Accuracy | Đặc trưng | Dung lượng artifact mới |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 5 | 97.07% | 69.02% | 85.25% | 92.66% | 5 | 288.0 KiB |
| Top 8 | 96.87% | 69.79% | 86.21% | 94.06% | 8 | 336.1 KiB |

Trên ngày chọn 27, Top 8 cao hơn **0.77 điểm Macro F1 cố định 21 lớp** và **1.40 điểm Balanced Accuracy**; Top 5 cao hơn **0.20 điểm Accuracy** và nhỏ hơn **48.1 KiB**. Đây là kết quả dùng để chọn ứng viên, chưa phải điểm test cuối. Sau khi nhóm chốt tiêu chí, cần giữ một ngày sau đó (ví dụ ngày 28) làm test cuối. Chi tiết nằm trong `reports/edge_candidate_recheck_day27.csv`; cách chạy được lưu ở `recheck_edge_candidates.py`.

### 2. Cập nhật giao diện và giới hạn của phép đo
- `application/app.py`, `application/templates/index.html` và JavaScript đã được đồng bộ để dùng thuật ngữ confidence thấp, đúng metric/artifact; latency của Edge Top 8 được ghi là chưa đo lại.
- Dashboard mô phỏng trên dữ liệu test, chưa thu nhận lưu lượng live từ router. Thời gian đo trong phiên mô phỏng không thay thế benchmark CPU host hoặc phép đo trên router.

### 3. Notebook nhóm
- Notebook chính đã được cập nhật phần tóm tắt, kết quả tuning/pruning, trade-off Edge/Server và giới hạn dashboard. Chưa xác nhận lần chạy toàn bộ từ đầu sau các chỉnh sửa.
- Cần rà soát chéo slide và các tài liệu Markdown lần cuối để chắc chắn số liệu, cách gọi metric và lựa chọn Edge thống nhất.

### 4. Trạng thái kiểm tra dashboard
- Hồ sơ trước đây ghi nhận endpoint Flask trả HTTP 200 với artifact phiên bản trước. Chưa kiểm tra lại endpoint sau các chỉnh sửa hiện tại; cảnh báo confidence thấp không chứng minh phát hiện được thiết bị ngoài tập nhãn.

## 4. Các Lưu Ý Trọng Tâm Cần Thực Hiện Trước Khi Nộp Bài

1. **Đối chiếu hồ sơ đăng ký cũ:** Nhóm xác nhận giảng viên đã duyệt đề tài #18 và danh sách 2 người. PDF xác nhận đang lưu trong `course/` là bản ngày 27/09, liệt kê 3 người và ghi đề tài tạm; nếu đưa PDF này vào bộ nộp cuối, cần ghi rõ đây là bản cũ hoặc thay bằng xác nhận cập nhật.
2. **Chốt lựa chọn Edge:** Nhóm xác nhận chưa chốt. Ngày chọn 27 cho thấy Top 8 cao hơn về Macro F1/Balanced Accuracy; Top 5 có Accuracy cao hơn nhẹ và artifact nhỏ hơn. Cần thống nhất ưu tiên giữa điểm cân bằng lớp và kích thước/Accuracy, rồi đánh giá ứng viên đã chọn trên ngày 28.
3. **Kiểm tra phương pháp validation:** Scaler hiện fit trên ngày 23–25, trong khi ngày 25 được dùng để validation. Báo cáo đã nêu giới hạn này; muốn có validation tách biệt hơn cần fit scaler trên 23–24 rồi chạy lại quy trình.
4. **Chạy lại notebook từ đầu:** Notebook có outputs lưu sẵn, nhưng chưa xác minh chạy hết thành công từ đầu sau các cập nhật hiện tại. Giữ mục này mở cho đến khi nhóm chạy và lưu lại.
5. **Rà soát chéo tài liệu và dashboard:** Một phần README, báo cáo Markdown, slide HTML và dashboard đã đồng bộ trong đợt này. Cần rà soát toàn bộ lần cuối; endpoint dashboard cũng chưa được kiểm tra lại sau thay đổi.
6. **Thuyết minh 21 lớp và 18 lớp xuất hiện:** Test ngày `16-09-26` có 18/21 lớp; ba lớp không xuất hiện là `Laptop`, `Android Phone` và `Blipcare Blood Pressure meter`. Trình bày đây là giới hạn/phân bố của ngày test, không coi riêng kết quả này là bằng chứng dữ liệu đại diện cho mọi ngày.
