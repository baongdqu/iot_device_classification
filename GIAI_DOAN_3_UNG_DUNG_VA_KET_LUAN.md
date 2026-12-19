# BÁO CÁO GIAI ĐOẠN 3: TỐI ƯU HÓA, XÂY DỰNG ỨNG DỤNG THỰC TẾ & KẾT LUẬN
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Sản phẩm:** Ứng viên mô hình Edge Top 8 và Web Dashboard mô phỏng phân loại lưu lượng IoT

> Các Macro F1 dưới đây được tính trên **27 nhãn cố định** theo metadata của split 20 ngày; trong đó 9 nhãn vắng mặt ở 3 ngày Test nên có F1 = 0%. Báo cáo song song Macro F1 trên **18 nhãn có mặt**. Quy trình: Train 14 ngày (16-09-23 → 16-10-06) → Validation 3 ngày (16-10-07 → 16-10-09) → refit Train+Val 17 ngày → Test 3 ngày cuối (16-10-10 → 16-10-12).

---

## 1. Tối ưu hóa Mô hình & Rút gọn Đặc trưng (Feature Pruning)

### 1.1 Mục tiêu kỹ thuật
Để đưa mô hình Machine Learning xuống chạy trực tiếp trên Router gia đình hoặc thiết bị Gateway (Raspberry Pi, OpenWrt Router) với phần cứng hạn chế, ta cần trả lời:
> *Có thể cắt giảm bao nhiêu đặc trưng và giảm dung lượng artifact mà vẫn giữ độ chính xác cao?*

### 1.2 Quy trình tuning và rút gọn đặc trưng
- Tìm siêu tham số bằng `RandomizedSearchCV` (6 fold mở rộng theo ngày `ForwardDaySplit`) trên mẫu con 150,000 dòng của 14 ngày Train (16-09-23 → 16-10-06).
- Xếp hạng tầm quan trọng đặc trưng từ Random Forest fit trên 14 ngày Train.
- So sánh 3 bộ đặc trưng (Full 15, Top 8, Top 5) trên **3 ngày Validation** (16-10-07 → 16-10-09; 165,478 mẫu), lưu tại [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv).

| Bộ đặc trưng | Số lượng | RF Validation Acc | RF Validation Macro F1 | DT Validation Acc | DT Validation Macro F1 | Thời gian fit DT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 15 | 15 | 96.26% | 66.16% | 96.14% | 65.28% | 4.676s |
| Top 8 (Edge candidate) | 8 | 95.23% | 61.99% | 94.97% | 62.06% | 3.257s |
| Top 5 Minimal | 5 | 94.26% | 62.33% | 93.84% | 57.84% | 2.833s |

Top 8 được chọn cho Edge gồm: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_rate`, `out_ratio`, `byte_count`, `tcp_ratio`.

**Đánh đổi rõ ràng trên Validation:** Top 8 giảm nhẹ Accuracy so với Full 15 (~1.0–1.3 điểm phần trăm) và giảm khá rõ Macro F1 (~3.2–4.2 điểm); Top 5 kém rõ rệt ở DT (57.84% Macro F1). Với mục tiêu Edge tối giản số đặc trưng, nhóm chọn **Top 8** làm artifact Edge hiện tại nhưng ghi nhận đây là đánh đổi về độ chính xác, đặc biệt với các lớp hiếm.

### 1.3 Đánh giá cuối trên 3 ngày Test được giữ riêng (16-10-10 → 16-10-12)

Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv). Các mô hình được refit trên 1,034,229 mẫu (17 ngày Train+Val), test trên 138,942 mẫu.

| Mô hình đã tuning | Accuracy | Macro F1 (27 nhãn) | Macro F1 (18 nhãn có mặt) | Balanced Acc | Kích thước |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Full 15 | 96.66% | 55.52% | 83.29% | 88.70% | 95.31 MB |
| Decision Tree Full 15 | **96.87%** | **55.61%** | **83.41%** | 85.19% | 0.73 MB |
| **Decision Tree Top 8 (Edge)** | **95.56%** | **51.96%** | **77.93%** | 76.42% | **588.5 KiB** |

Artifact Edge Top 8 hiện tại có dung lượng **588.5 KiB**. Độ trễ CPU host của artifact này chưa được đo lại; độ trễ trên router đích (OpenWrt / Raspberry Pi) cũng chưa được đo.

**So với benchmark mặc định trên cùng test set:** Random Forest benchmark (100 cây, mặc định) đạt 97.36% Acc / 59.59% Macro F1 (27) / 89.39% (18) — cao hơn cấu hình RF tuned. Decision Tree benchmark mặc định đạt 96.63% / 56.92% / 85.38%. Điều này cho thấy cấu hình tối ưu trên 3 ngày Validation chưa chắc vượt benchmark mặc định trên 3 ngày Test do temporal drift; báo cáo ghi nhận cả hai.

---

## 2. Ứng dụng Thực tế: IoT Sentinel Guard Dashboard

Mã nguồn nằm trong thư mục `application/`; dashboard lấy mẫu ngẫu nhiên từ các cửa sổ đã tiền xử lý trong `test.csv` (3 ngày cuối), chưa đọc lưu lượng trực tiếp từ router:
- `app.py`: Flask API chạy mô phỏng dự đoán trên các mẫu test.
- `templates/index.html`: Giao diện Dashboard Dark Mode.
- `static/css/style.css`: Thiết kế Glassmorphism, màu sắc tương phản cao.
- `static/js/app.js`: Tích hợp biểu đồ Chart.js và chế độ giả lập quét lại mẫu (mỗi 2.5 giây).

### Các tính năng chính của Ứng dụng:
1. **Lựa chọn Chế độ Triển khai Kép (Dual-Deployment Switch):**
   - 🚀 **Decision Tree Top 8 — Edge candidate:** 588.5 KiB, 95.56% Acc / 51.96% Macro F1 (27 nhãn) / 77.93% (18 nhãn có mặt); latency chưa đo lại.
   - ⚡ **Decision Tree Full 15:** 1.0 MB, 96.63% Acc / 56.92% Macro F1 / 85.38% (18 nhãn); CPU host 0.49 µs/mẫu.
   - 🌲 **Random Forest:** 324 MB, 97.36% Acc / 59.59% Macro F1 / 89.39% (18 nhãn); CPU host 43.04 µs/mẫu.
   - 🏆 **XGBoost:** 7.4 MB, 97.06% Acc / 59.14% Macro F1 / 88.71% (18 nhãn); CPU host 99.04 µs/mẫu.
2. **Tự động Lập danh mục Thiết bị (Automatic Device Inventory):**
   - Phân loại các cửa sổ 10 giây lấy từ tập test; gán nhãn theo **9 nhóm** trong metadata: *Audio/Media, Camera, Health/Wellness, Hub, Non-IoT, Printer, Sensor/Alarm, Smart Light, Smart Plug/Switch*.
   - Hiển thị mức độ tin cậy (Confidence score %) cho từng mẫu.
3. **Cảnh báo confidence thấp:**
   - Cho phép người dùng tùy chỉnh ngưỡng tin cậy (mặc định 60%).
   - Mẫu test có confidence dưới ngưỡng được đánh dấu ⚠️; đây là cảnh báo trên các lớp đã biết, chưa phải bộ phát hiện thiết bị ngoài 27 lớp đã biết (open-set).
4. **Trực quan hóa dữ liệu mô phỏng:**
   - Biểu đồ Doughnut tỷ lệ các nhóm thiết bị.
   - Biểu đồ Bar so sánh lưu lượng Băng thông (Bytes/s) và Tốc độ gói (Pkts/s).
   - Chế độ tự động quét lại mẫu test định kỳ (mô phỏng, không phải stream trực tiếp).

---

## 3. Thảo luận & Hướng phát triển (Mục 8 Đề cương NT120)

### 3.1 Đóng góp của Đồ án
1. **Đánh giá theo thời gian quy mô lớn:** Nâng cấp chiến lược chia dữ liệu lên 20 ngày liên tục (14 ngày Train / 3 ngày Validation / 3 ngày Test), hơn 1 triệu mẫu Train+Val và gần 139 nghìn mẫu Test; toàn bộ 27 thiết bị xuất hiện ở giai đoạn Train+Val, phản ánh độ đa dạng thực tế của bộ UNSW hơn split 4 ngày cũ.
2. **Khung đánh giá đa chiều:** Đầy đủ 2 mô hình cơ sở (Floor Baseline + Linear Baseline) và 5 mô hình nâng cao; đo cả chỉ số học thuật (Macro F1, Balanced Accuracy, per-class F1) lẫn chỉ số kỹ thuật mạng (Latency, kích thước artifact).
3. **Phân tích thẳng thắn giới hạn:** Chỉ ra rõ 9/27 lớp vắng mặt ở 3 ngày Test làm Macro F1 27 nhãn thấp (51.96–59.59%) trong khi Macro F1 trên 18 nhãn có mặt đạt 77.93–89.39%; nêu hiện tượng temporal drift khiến cấu hình tuned không vượt benchmark mặc định ở một số chỉ số.
4. **Sản phẩm hoàn chỉnh:** Không chỉ dừng ở notebook, đồ án đóng gói thành Web Dashboard Flask phục vụ mô phỏng quản trị mạng Smart Home; đã kiểm tra các endpoint `/api/models`, `/api/simulate` với cả 4 chế độ mô hình.

### 3.2 Hướng phát triển trong tương lai
- **Cải thiện lớp hiếm:** `Android Phone` (F1 18.42% với RF), `Belkin wemo motion sensor` (77.41%), `Withings Smart scale` (83.87% / 17 mẫu), `NEST Protect smoke alarm` (85.71% / 8 mẫu) — cần thêm dữ liệu hoặc kỹ thuật sampling/cost-sensitive phù hợp hơn; thí nghiệm class-weight hiện tại được ghi trong `reports/imbalance_experiment_results.csv`.
- **Hỗ trợ giao thức QUIC / HTTP/3:** Khi lưu lượng chuyển sang UDP-based encrypted protocol, cần bổ sung đặc trưng chuỗi thời gian burst traffic.
- **Phát hiện thiết bị lạ (Open-Set / Unknown Device):** Hiện mô hình là closed-world 27 lớp; cần nghiên cứu ngưỡng confidence/calibration hoặc mô hình open-set trước khi dùng như công cụ kiểm kê an ninh.
- **Đo tài nguyên trên phần cứng Edge thực tế:** Latency, RAM, throughput của artifact Top 8 (588.5 KiB) trên OpenWrt/Raspberry Pi chưa được đo.
- **Phát hiện tấn công giả mạo (Adversarial Robustness):** Nghiên cứu cơ chế chống Traffic Padding / Dummy Packet Injection nhằm đánh lừa bộ phân loại.
