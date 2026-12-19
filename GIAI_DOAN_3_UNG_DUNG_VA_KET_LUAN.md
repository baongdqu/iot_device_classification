# BÁO CÁO GIAI ĐOẠN 3: TỐI ƯU HÓA, XÂY DỰNG ỨNG DỤNG THỰC TẾ & KẾT LUẬN
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Sản phẩm:** Ứng viên mô hình Edge Top 8 và Web Dashboard mô phỏng phân loại lưu lượng IoT (20 ngày Time-based Split)

> Các Macro F1 trong bảng CSV được tính trên **28 nhãn cố định** theo `data_preprocessed/dataset_metadata.json`. Trong 2 ngày Test (`16-10-11.csv`, `16-10-12.csv`), chỉ **18/28 lớp** thực sự xuất hiện; 10 lớp vắng mặt nhận F1 = `0.00`.

---

## 1. Tối ưu hóa Mô hình & Rút gọn Đặc trưng (Feature Pruning)

### 1.1 Mục tiêu kỹ thuật
Giảm số lượng đặc trưng đầu vào để mô hình nhẹ hơn, fit/suy diễn nhanh hơn khi hướng tới triển khai trên Router gia đình hoặc Gateway (Raspberry Pi, OpenWrt) nhưng vẫn duy trì độ chính xác cao (`>95%`).

### 1.2 Quy trình tuning & kết quả Validation (`16-10-09`, `16-10-10`)
- **Siêu tham số:** Được tìm bằng RandomizedSearchCV (3-fold ForwardDaySplit, `n_iter=8`) trên **4 ngày cuối tập Train** (`16-10-05` → `16-10-08`, `243,929` mẫu).
  - Best CV Macro F1 **Random Forest Full 15:** `60.02%` (`n_estimators=200`, `max_features=0.8`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`).
  - Best CV Macro F1 **Decision Tree Full 15:** `57.88%` (`criterion='entropy'`, `min_samples_split=20`, `min_samples_leaf=1`, `max_depth=None`).
- **So sánh rút gọn đặc trưng trên tập Validation** (`reports/feature_pruning_validation_results.csv`):

| Bộ đặc trưng | Số lượng | RF Val Acc | RF Val Macro F1 (28) | DT Val Acc | DT Val Macro F1 (28) | RF Fit Time | DT Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 15 Features | 15 | 97.91% | 54.54% | 97.75% | 53.99% | 176.971s | 3.395s |
| **Top 8 Features** | 8 | 97.87% | **54.77%** | 97.72% | 53.35% | 38.375s | 1.523s |
| Top 5 Minimal Features | 5 | 95.58% | 53.08% | 95.42% | 52.70% | 29.405s | 1.013s |

**Top 8 đặc trưng mới:** `size_max`, `size_min`, `size_mean`, `has_http_https`, `size_std`, `byte_rate`, `tcp_ratio`, `udp_ratio`.

### 1.3 Đánh giá cuối trên tập Test (`16-10-11`, `16-10-12`)
Nguồn: `reports/hyperparameter_tuning_final_test_results.csv` và `models/edge_model_metadata.json`.

| Mô hình đã tuning | Accuracy | Macro F1 (28 nhãn) | Macro F1 (18 lớp có mặt) | Final Fit Time | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned Random Forest Full 15** | **97.02%** | 55.37% | 86.13% | 138.451s | 508.39 MB |
| Tuned Decision Tree Full 15 | 96.22% | 53.64% | — | 6.415s | 1.39 MB |
| **Tuned Decision Tree Top 8 Edge** | 95.67% | 54.37% | — | 1.600s | **1.34 MB (1,375.9 KiB)** |

*Ghi chú:* Trên bộ 20 ngày, `Random Forest (Default)` đạt Macro F1 cao hơn nhẹ so với bản Tuned (`56.23%` / `87.46%` vs `55.37%` / `86.13%`) và nhẹ hơn (`333.86 MB` vs `508.39 MB`). Độ trễ CPU host và router đích của artifact Edge Top 8 mới chưa được đo lại.

---

## 2. Ứng dụng Thực tế: IoT Sentinel Guard Dashboard

Mã nguồn nằm trong `application/`; dashboard mô phỏng phân loại trên các cửa sổ đã tiền xử lý từ `test.csv`:
- `application/app.py`: Flask backend API, **đọc động** số lớp từ `dataset_metadata.json`, thông số Edge từ `models/edge_model_metadata.json` và metric benchmark từ `reports/benchmark_results.csv` (không còn hardcode số liệu bản 3 ngày cũ).
- `application/templates/index.html`: Giao diện Dashboard tối (Dark mode), render động `{{ num_classes }}` (**28 lớp thiết bị**) và danh sách mô hình.
- `application/static/css/style.css` & `application/static/js/app.js`: Giao diện Glassmorphism và biểu đồ Chart.js.

### Các tính năng chính:
1. **Chuyển đổi chế độ Edge / Server:** Chọn nhanh giữa `Decision Tree Top 8 (Edge)`, `Decision Tree Full 15`, `Random Forest` và `XGBoost`.
2. **Phân loại & kiểm kê thiết bị mô phỏng:** Gán nhãn **28 lớp thiết bị** và **9 nhóm Category** (Audio/Media, Camera, Health/Wellness, Hub, Non-IoT, Printer, Sensor/Alarm, Smart Light, Smart Plug/Switch).
3. **Cảnh báo confidence thấp:** Ngưỡng tin cậy tùy chỉnh (mặc định 60%) để đánh dấu mẫu cần kiểm tra.
4. **Trực quan hóa:** Biểu đồ Doughnut tỷ lệ nhóm thiết bị và Bar chart so sánh lưu lượng (Bytes/s, Pkts/s).

---

## 3. Thảo luận & Hướng phát triển

### 3.1 Đóng góp của Đồ án
1. **Pipeline chuẩn hóa 20 ngày không rò rỉ dữ liệu:** Tách rõ **Train (16 ngày) / Validation (2 ngày) / Test (2 ngày)**; `StandardScaler` chỉ fit trên Train (`983,062` mẫu).
2. **Đánh giá đa chiều, minh bạch:** So sánh 7 mô hình (2 baselines + 5 ML), phân tích rõ sự khác biệt giữa **Macro F1 (28 nhãn)** và **Macro F1 (18 lớp có mặt trong Test)**, thí nghiệm mất cân bằng lớp và cấp Category (`97.60%` Acc / `94.35%` Macro F1).
3. **Sản phẩm hoàn chỉnh & tự cập nhật:** Web Dashboard đọc động metadata/CSV sau mỗi lần train lại.

### 3.2 Hướng phát triển trong tương lai
- **Đánh giá thực tế trên phần cứng Edge:** Đo RAM, latency và thông lượng của `edge_decision_tree_top8.joblib` (hoặc mô hình cây giới hạn `max_depth` để nhỏ hơn `<300 KB`) trên Raspberry Pi / OpenWrt.
- **Mở rộng tập Test phủ đủ 28 lớp:** Kết hợp đánh giá rolling-window theo nhiều đợt 2 ngày để đảm bảo mọi thiết bị hiếm đều có mẫu test.
- **Hỗ trợ QUIC / HTTP/3 & chống nhiễu (Adversarial Robustness):** Bổ sung đặc trưng burst traffic và đánh giá khả năng chống chèn gói tin rác (Traffic Padding).
