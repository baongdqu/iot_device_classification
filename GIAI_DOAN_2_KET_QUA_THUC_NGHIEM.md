# BÁO CÁO GIAI ĐOẠN 2: THỰC NGHIỆM, ĐÁNH GIÁ & SO SÁNH MÔ HÌNH
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Chiến lược kiểm thử:** Time-based Split (Train trên 3 ngày đầu, Test trên ngày tiếp theo chưa từng xuất hiện)

---

> Macro F1, Macro Precision và Macro Recall dưới đây được tính trên toàn bộ 21 nhãn cố định từ metadata. Các chỉ số lấy từ `reports/benchmark_results.csv`; latency là phép đo CPU host, không phải router đích.

## 1. Tổng quan Thực nghiệm Giai đoạn 2

- **Tập Train (3 ngày đầu):** 160,582 mẫu cửa sổ 10s (tương ứng 1,877,610 gói tin).
- **Tập Test (Ngày tiếp theo):** 52,509 mẫu cửa sổ 10s (tương ứng 449,646 gói tin).
- **Số nhãn phân loại:** 21 nhãn trong metadata, gồm 17 thiết bị IoT và 4 thiết bị Non-IoT.
- **Số mô hình thử nghiệm:** 7 mô hình (gồm 2 Baselines và 5 giải thuật ML đại diện).
- **Cố định ngẫu nhiên:** `RANDOM_STATE = 42`.

---

## 2. Bảng Tổng kết Kết quả Benchmark Toàn diện

Số liệu được trích xuất từ file `reports/benchmark_results.csv`:

| Nhóm | Mô hình | Accuracy (%) | Balanced Acc (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Weighted F1 (%) | Train Time (s) | Độ trễ suy diễn (µs/mẫu) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trivial Baseline** | **Dummy (Majority)** | 16.45% | 5.56% | 0.78% | 4.76% | 1.35% | 4.65% | 0.35s | 0.26 µs |
| **Linear Baseline** | **Logistic Regression** | 87.06% | 53.82% | 54.86% | 46.14% | 48.60% | 85.73% | 32.38s | 0.32 µs |
| **Single Tree** | **Decision Tree** | 97.53% | 86.56% | 76.72% | 74.20% | 72.48% | 97.65% | **0.93s** | 0.12 µs |
| **Ensemble (Bagging)**| **Random Forest** ⭐ | **97.87%** | 87.40% | **81.67%** | 74.91% | 75.77% | **97.89%** | 1.72s | 5.54 µs |
| **Ensemble (Boosting)**| **XGBoost** 🏆 | 97.78% | **89.17%** | 77.87% | **76.43%** | **76.49%** | 97.81% | 9.33s | 5.76 µs |
| **Instance-based** | **KNN (k=5)** | 83.02% | 77.86% | 72.86% | 66.73% | 65.69% | 84.44% | 0.74s | 127.94 µs |
| **Neural Network** | **MLP (Deep Net)** | 97.06% | 85.80% | 74.99% | 73.54% | 73.97% | 97.21% | 59.58s | 2.47 µs |

---

## 3. Phân tích Khoa học & Thảo luận Kết quả (Mục 7 Đề cương)

### 3.1 Ý nghĩa của 2 Mô hình Baseline
1. **DummyClassifier (Floor Baseline = 16.45% Acc, 1.35% Macro F1):**
   - Chỉ ra rằng nếu chỉ đoán mò theo lớp chiếm đa số (`most_frequent`), mô hình hoàn toàn thất bại trên các lớp thiểu số.
2. **Logistic Regression (Linear Baseline = 87.06% Acc, 48.60% Macro F1):**
   - Chứng minh các đặc trưng thống kê cửa sổ 10s có khả năng phân tách tuyến tính khá tốt (đạt 87%).
   - Tuy nhiên, **Macro F1 đạt 48.60%**, thấp hơn Accuracy do các lớp được tính trọng số ngang nhau và một số lớp khó nhận diện.
3. **So sánh với các mô hình cây:**
   - Random Forest đạt **75.77% Macro F1**, XGBoost đạt **76.49%**, cao hơn Logistic Regression lần lượt **27.17** và **27.89 điểm phần trăm** trên tập test này.

---

### 3.2 So sánh giữa Random Forest và XGBoost
- **Về điểm số:** Random Forest đạt **97.87% Accuracy / 75.77% Macro F1**; XGBoost đạt **97.78% / 76.49%**. XGBoost có Balanced Accuracy cao hơn (**89.17% so với 87.40%**).
- **Về thời gian trong lần benchmark:** Random Forest fit trong **1.72 giây**, XGBoost trong **9.33 giây**. Đây là thời gian đo trên máy chạy thí nghiệm.
- **Về latency:** CPU host đo được **5.54 µs/mẫu** cho Random Forest và **5.76 µs/mẫu** cho XGBoost; chưa đo trên router đích.
- **Kết luận:** XGBoost nhỉnh hơn về Macro F1 và Balanced Accuracy; Random Forest đạt Accuracy cao hơn. Lựa chọn phụ thuộc chỉ số ưu tiên và tài nguyên triển khai.

---

### 3.3 Phân tích Đánh đổi Kỹ thuật (Engineering Trade-off): Tại sao không chỉ chọn Decision Tree?

Trong benchmark trên CPU host, **Decision Tree Full 15** có latency trung bình **0.12 µs/mẫu** và artifact khoảng **294 KB**. Đây là phép đo theo lô trên máy thí nghiệm; chưa chứng minh khả năng xử lý line-rate trên router.

#### Bảng so sánh Đánh đổi Kỹ thuật (Trade-off Matrix)

| Tiêu chí kỹ thuật | Decision Tree (Single Tree) | Random Forest / XGBoost (Ensemble) |
| :--- | :---: | :---: |
| **Độ trễ suy diễn (CPU host)** | **0.12 µs / mẫu** | 5.54–5.76 µs / mẫu |
| **Dung lượng artifact** | **294 KB** | 4.5 MB – 62.0 MB |
| **RAM trên router đích** | Chưa đo | Chưa đo |
| **Khả năng triển khai biên** | Ứng viên gọn nhẹ; cần đo trên thiết bị đích | Cần đo trên cấu hình triển khai cụ thể |
| **Độ bền vững (Variance)** | **Kém (High Variance):** Dễ bị rẽ sai nhánh khi thiết bị cập nhật firmware hoặc đổi cổng mạng. | **Rất cao (Low Variance):** Nhờ cơ chế biểu quyết tổ hợp (Bagging/Boosting). |
| **Macro F1 trên 21 nhãn** | **72.48%** | **75.77–76.49%** |
| **Calibration xác suất** | Chưa đánh giá | Chưa đánh giá; xác suất đầu ra không tự chứng minh khả năng phát hiện thiết bị lạ |

#### Kết luận Chiến lược Triển khai Thực tế (Dual-Deployment Strategy)
Trong thực tế hệ thống mạng Smart Home, không có một mô hình nào là tốt nhất cho mọi ngữ cảnh, mà cần áp dụng **chiến lược triển khai kép (Dual-Deployment)**:
1. **Kịch bản 1 — Ultra-Edge Deployment (Trực tiếp trên Router LAN Gateway):**
   - **Ứng viên cần đánh giá: Decision Tree Top 8.**
   - Top 8 đạt **96.03% Accuracy / 69.55% Macro F1** trên ngày test và artifact khoảng **278.1 KiB**. Chưa đo latency, RAM hoặc thông lượng trên router, nên chưa thể kết luận mô hình đạt line-rate.
2. **Kịch bản 2 — Centralized / Cloud Monitoring (Tại máy chủ quản trị mạng tập trung):**
   - **Lựa chọn hàng đầu: Random Forest / XGBoost.**
   - Trên benchmark hiện tại, XGBoost có Macro F1 cao hơn Decision Tree Full 15 **4.01 điểm phần trăm**; calibration của xác suất chưa được đánh giá.

---

### 3.4 Phân tích một số lớp hiếm (thí nghiệm mất cân bằng)

Các F1 dưới đây lấy từ `reports/imbalance_per_class_comparison.csv`; chúng là F1 one-vs-rest của các mô hình default trên ngày test:

| Thiết bị | Train/Test | DT F1 | RF F1 | XGBoost F1 |
| :--- | :---: | :---: | :---: | :---: |
| `IPhone` | 14 / 26 | 7.41% | 7.41% | 16.67% |
| `NEST Protect smoke alarm` | 13 / 5 | 6.25% | 75.00% | 75.00% |
| `Withings Smart scale` | 21 / 8 | 93.33% | 85.71% | 94.12% |
| `Belkin Wemo switch` | 2,903 / 818 | 74.93% | 75.18% | 80.10% |
| `Belkin wemo motion sensor` | 3,077 / 969 | 79.20% | 82.11% | 77.80% |

Kết quả cho thấy lớp hiếm không đồng nghĩa lúc nào cũng có F1 thấp; cần xem cả số mẫu và kết quả theo từng lớp thay vì suy luận chỉ từ Macro F1.

---

### 3.5 Độ quan trọng và tập đặc trưng Top 8
Theo `reports/feature_importance_fit_23_24.csv`, các đặc trưng quan trọng nhất lần lượt gồm `size_max`, `size_mean`, `size_std`, `size_min`, `byte_count`, `byte_rate`, `out_ratio` và `iat_approx`. Đây cũng là tập Top 8 được dùng cho artifact Edge hiện tại. Mức quan trọng mô tả đóng góp trong lần fit này, không chứng minh quan hệ nhân quả.

---

## 4. Các Tệp Artifacts đã xuất ra

1. **Bảng dữ liệu kết quả:** [reports/benchmark_results.csv](reports/benchmark_results.csv)
2. **Biểu đồ so sánh mô hình:** `reports/figures/model_comparison.png`
3. **Biểu đồ Feature Importance:** `reports/figures/feature_importance.png`
4. **Biểu đồ Ma trận nhầm lẫn chuẩn hóa:** `reports/figures/confusion_matrix_best.png`
5. **Mô hình tốt nhất được lưu:** `models/best_model.joblib`
