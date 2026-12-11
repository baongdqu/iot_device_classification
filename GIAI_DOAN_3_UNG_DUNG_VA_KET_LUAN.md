# BÁO CÁO GIAI ĐOẠN 3: TỐI ƯU HÓA, XÂY DỰNG ỨNG DỤNG THỰC TẾ & KẾT LUẬN
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Sản phẩm hoàn thiện:** Mô hình tối ưu hóa Edge Router & Ứng dụng Web Dashboard Giám sát IoT thời gian thực

> **Cập nhật Macro F1:** mã nguồn hiện tính trên tập 21 nhãn cố định từ metadata. Các điểm Macro F1 trong bảng dưới đây là số liệu từ lần chạy cũ và cần được tạo lại trước khi trích dẫn theo chuẩn 21 lớp. Xem [ghi chú chuyển đổi metric](reports/MACRO_F1_21_CLASS_NOTE.md).

---

## 1. Tối ưu hóa Mô hình & Rút gọn Đặc trưng (Feature Pruning)

### 1.1 Mục tiêu kỹ thuật
Để đưa mô hình Machine Learning xuống chạy trực tiếp trên các Router gia đình hoặc thiết bị Gateway (Raspberry Pi, OpenWrt Router) với phần cứng hạn chế (CPU đơn nhân 500MHz, RAM 128MB), ta cần trả lời câu hỏi:
> *Có thể cắt giảm bao nhiêu đặc trưng mà vẫn duy trì được độ chính xác >95%?*

### 1.2 Kết quả tuning và rút gọn đặc trưng
Kết quả validation ngày `16-09-25.csv` được lưu tại [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv). Mô hình fit trên ngày 23–24; ngày 25 dùng để so sánh bộ đặc trưng và cấu hình.

| Bộ đặc trưng | Số lượng | RF Acc | RF Macro F1 | DT Acc | DT Macro F1 | Thời gian fit DT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 15 | 15 | 97.74% | 82.20% | 97.60% | 71.15% | 0.389s |
| **Top 8** ⭐ | **8** | **98.07%** | **83.23%** | **97.88%** | **80.33%** | **0.156s** |
| Top 5 | 5 | 96.83% | 81.31% | 96.63% | 79.24% | 0.169s |

Top 8 hiện tại gồm: `size_min`, `size_max`, `size_mean`, `has_http_https`, `size_std`, `udp_ratio`, `tcp_ratio`, `byte_count`.

#### Đánh giá cuối trên tập test độc lập
Ngày `16-09-26.csv` được giữ riêng cho đánh giá cuối. Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv).

| Mô hình đã tuning | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| Random Forest Full 15 | 97.80% | 78.87% |
| Decision Tree Full 15 | 97.55% | 76.93% |
| **Decision Tree Top 8 Edge** | **97.54%** | **76.84%** |

Artifact Edge Top 8 hiện tại có dung lượng **233.6 KB**. Kết quả 97.88% / 80.33% là trên validation; số cuối trên test là 97.54% / 76.84%. Chưa đo độ trễ của artifact mới trên router đích.


---

## 2. Ứng dụng Thực tế: IoT Sentinel Guard Dashboard

Mã nguồn nằm trong thư mục `application/`; dashboard hiện mô phỏng dự đoán trên các mẫu của tập test, chưa đọc lưu lượng trực tiếp từ router:
- `app.py`: Máy chủ Flask API phân loại thời gian thực.
- `templates/index.html`: Giao diện Dashboard giao diện tối (Dark mode) chuẩn công nghiệp.
- `static/css/style.css`: Thiết kế hiệu ứng kính mờ (Glassmorphism), màu sắc tương phản cao.
- `static/js/app.js`: Tích hợp biểu đồ Chart.js và chế độ giả lập luồng gói tin tự động.

### Các tính năng chính của Ứng dụng:
1. **Lựa chọn Chế độ Triển khai Kép (Dual-Deployment Switch):**
   - ⚡ **Chế độ Edge Top 8:** dùng artifact 233.6 KB; dashboard đo thời gian dự đoán trên máy đang chạy mô phỏng, chưa đại diện cho độ trễ trên router.
   - 🌲 **Chế độ Server Ensemble (Random Forest / XGBoost):** Độ chính xác tối đa, xác suất tin cậy mượt mà.
2. **Tự động Lập danh mục Thiết bị (Automatic Device Inventory):**
   - Tự động nhận diện thiết bị đang kết nối qua các cửa sổ 10 giây.
   - Gán nhãn phân nhóm danh mục: *Camera, Smart Plug, Sensor, Audio, Non-IoT*.
   - Hiển thị thanh đo mức độ tin cậy (Confidence score %).
3. **Cảnh báo Thiết bị Lạ (Rogue / Unknown Device Detection):**
   - Cho phép người dùng tùy chỉnh ngưỡng tin cậy (mặc định 60%).
   - Khi phát hiện một gói tin có hành vi bất thường hoặc mô hình chỉ dự đoán với độ tin cậy thấp $\rightarrow$ Hệ thống lập tức kích hoạt cảnh báo đỏ **"🚨 Thiết bị Lạ"**.
4. **Trực quan hóa Dòng lưu lượng (Real-time Analytics):**
   - Biểu đồ Doughnut tỷ lệ các loại thiết bị trong mạng.
   - Biểu đồ Bar chart so sánh lưu lượng Băng thông (Bytes/s) và Tốc độ gói (Pkts/s).
   - Chế độ **"Bật Giám sát Thời gian thực"** tự động cập nhật liên tục mỗi 2.5 giây.

---

## 3. Thảo luận & Hướng phát triển (Mục 8 Đề cương NT120)

### 3.1 Đóng góp của Đồ án
1. **Phương pháp luận vững chắc:** Áp dụng chiến lược **Time-based Split** (chia theo ngày thực tế), triệt tiêu hoàn toàn rủi ro rò rỉ dữ liệu (Temporal Data Leakage) so với Random Split.
2. **Khung đánh giá đa chiều:** Xây dựng đầy đủ 2 mô hình cơ sở (Floor Baseline + Linear Baseline) và 5 mô hình nâng cao, đo đạc cả chỉ số học thuật (Macro F1) lẫn chỉ số kỹ thuật mạng (Latency, Throughput, RAM).
3. **Sản phẩm hoàn chỉnh:** Không chỉ dừng lại ở file Jupyter Notebook, đồ án đã đóng gói thành **Ứng dụng Web Dashboard thực tế** phục vụ quản trị mạng Smart Home.

### 3.2 Hướng phát triển trong tương lai
- **Hỗ trợ giao thức QUIC / HTTP/3:** Khi lưu lượng chuyển dịch sang UDP-based encrypted protocols, cần bổ sung thêm các đặc trưng về chuỗi thời gian burst traffic.
- **Phát hiện tấn công giả mạo (Adversarial Robustness):** Nghiên cứu cơ chế chống lại kỹ thuật chèn gói tin rác (Traffic Padding) nhằm đánh lừa bộ phân loại IoT.
