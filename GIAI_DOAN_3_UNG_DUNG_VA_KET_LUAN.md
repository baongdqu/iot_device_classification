# BÁO CÁO GIAI ĐOẠN 3: TỐI ƯU HÓA, XÂY DỰNG ỨNG DỤNG THỰC TẾ & KẾT LUẬN
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Sản phẩm:** Ứng viên mô hình Edge và Web Dashboard mô phỏng phân loại lưu lượng IoT

> Các Macro F1 dưới đây được tính trên 21 nhãn cố định theo metadata. Ngày test 26 được giữ riêng; scaler được fit trên toàn bộ train ngày 23–25 nên validation ngày 25 chưa hoàn toàn độc lập ở bước tiền xử lý.

---

## 1. Tối ưu hóa Mô hình & Rút gọn Đặc trưng (Feature Pruning)

### 1.1 Mục tiêu kỹ thuật
Để đưa mô hình Machine Learning xuống chạy trực tiếp trên các Router gia đình hoặc thiết bị Gateway (Raspberry Pi, OpenWrt Router) với phần cứng hạn chế (CPU đơn nhân 500MHz, RAM 128MB), ta cần trả lời câu hỏi:
> *Có thể cắt giảm bao nhiêu đặc trưng mà vẫn duy trì được độ chính xác >95%?*

### 1.2 Kết quả tuning và rút gọn đặc trưng
Kết quả validation ngày `16-09-25.csv` được lưu tại [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv). Mô hình fit trên ngày 23–24; ngày 25 dùng để so sánh bộ đặc trưng và cấu hình.

| Bộ đặc trưng | Số lượng | RF Acc | RF Macro F1 | DT Acc | DT Macro F1 | Thời gian fit DT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 15 | 15 | 97.57% | 74.81% | 97.05% | 71.23% | 0.236s |
| **Top 8** ⭐ | **8** | **97.27%** | **72.75%** | **96.30%** | **68.45%** | **0.171s** |
| Top 5 | 5 | 97.33% | 72.49% | 96.69% | 70.07% | 0.140s |

Top 8 hiện tại gồm: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_count`, `byte_rate`, `out_ratio`, `iat_approx`.

#### Đánh giá cuối trên tập test độc lập
Ngày `16-09-26.csv` được giữ riêng cho đánh giá cuối. Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv).

| Mô hình đã tuning | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| Random Forest Full 15 | 97.16% | 75.19% |
| Decision Tree Full 15 | 96.38% | 70.54% |
| **Decision Tree Top 8 Edge** | **96.03%** | **69.55%** |

Artifact Edge Top 8 hiện tại có dung lượng **278.1 KiB**. Độ trễ CPU host của artifact này chưa được đo lại; độ trễ trên router đích cũng chưa được đo.


---

## 2. Ứng dụng Thực tế: IoT Sentinel Guard Dashboard

Mã nguồn nằm trong thư mục `application/`; dashboard lấy mẫu ngẫu nhiên từ các cửa sổ đã tiền xử lý trong `test.csv`, chưa đọc lưu lượng trực tiếp từ router:
- `app.py`: Flask API chạy mô phỏng dự đoán trên các mẫu test.
- `templates/index.html`: Giao diện Dashboard giao diện tối (Dark mode) chuẩn công nghiệp.
- `static/css/style.css`: Thiết kế hiệu ứng kính mờ (Glassmorphism), màu sắc tương phản cao.
- `static/js/app.js`: Tích hợp biểu đồ Chart.js và chế độ giả lập luồng gói tin tự động.

### Các tính năng chính của Ứng dụng:
1. **Lựa chọn Chế độ Triển khai Kép (Dual-Deployment Switch):**
   - ⚡ **Ứng viên Edge Top 8:** artifact 278.1 KiB, đạt 96.03% Accuracy / 69.55% Macro F1 trên test. Chưa đo latency trên artifact hiện tại hoặc router.
   - 🌲 **Mô hình máy chủ (Random Forest / XGBoost):** có các điểm benchmark khác nhau; calibration xác suất chưa được đánh giá.
2. **Tự động Lập danh mục Thiết bị (Automatic Device Inventory):**
   - Phân loại các cửa sổ 10 giây lấy từ tập test; đây chưa phải kiểm kê thiết bị đang kết nối trực tiếp.
   - Gán nhãn theo 8 nhóm trong metadata: *Audio/Media, Camera, Health/Wellness, Hub, Non-IoT, Printer, Sensor/Alarm, Smart Plug/Switch*.
   - Hiển thị thanh đo mức độ tin cậy (Confidence score %).
3. **Cảnh báo confidence thấp:**
   - Cho phép người dùng tùy chỉnh ngưỡng tin cậy (mặc định 60%).
    - Mẫu test có confidence dưới ngưỡng được đánh dấu cảnh báo; đây chưa phải đánh giá phát hiện thiết bị ngoài 21 lớp đã biết.
4. **Trực quan hóa dữ liệu mô phỏng:**
   - Biểu đồ Doughnut tỷ lệ các loại thiết bị trong mạng.
   - Biểu đồ Bar chart so sánh lưu lượng Băng thông (Bytes/s) và Tốc độ gói (Pkts/s).
    - Chế độ tự động quét lại mẫu test mỗi 2.5 giây; đây là cập nhật mô phỏng, không phải stream trực tiếp.

---

## 3. Thảo luận & Hướng phát triển (Mục 8 Đề cương NT120)

### 3.1 Đóng góp của Đồ án
1. **Đánh giá theo thời gian:** Áp dụng **Time-based Split**; ngày 26 không được dùng để huấn luyện hoặc chọn cấu hình. Tuy vậy, scaler fit trên train ngày 23–25 nên validation ngày 25 chưa hoàn toàn độc lập ở bước tiền xử lý.
2. **Khung đánh giá đa chiều:** Xây dựng đầy đủ 2 mô hình cơ sở (Floor Baseline + Linear Baseline) và 5 mô hình nâng cao, đo đạc cả chỉ số học thuật (Macro F1) lẫn chỉ số kỹ thuật mạng (Latency, Throughput, RAM).
3. **Sản phẩm hoàn chỉnh:** Không chỉ dừng lại ở file Jupyter Notebook, đồ án đã đóng gói thành **Ứng dụng Web Dashboard thực tế** phục vụ quản trị mạng Smart Home.

### 3.2 Hướng phát triển trong tương lai
- **Hỗ trợ giao thức QUIC / HTTP/3:** Khi lưu lượng chuyển dịch sang UDP-based encrypted protocols, cần bổ sung thêm các đặc trưng về chuỗi thời gian burst traffic.
- **Phát hiện tấn công giả mạo (Adversarial Robustness):** Nghiên cứu cơ chế chống lại kỹ thuật chèn gói tin rác (Traffic Padding) nhằm đánh lừa bộ phân loại IoT.
