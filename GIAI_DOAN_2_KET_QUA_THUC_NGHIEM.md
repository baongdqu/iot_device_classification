# BÁO CÁO GIAI ĐOẠN 2: THỰC NGHIỆM, ĐÁNH GIÁ & SO SÁNH MÔ HÌNH
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Chiến lược kiểm thử:** Time-based Split 20 ngày (16 ngày Train / 2 ngày Validation / 2 ngày Test)

---

> **Quy ước Macro F1:** Macro F1, Macro Precision và Macro Recall trong `reports/benchmark_results.csv` được tính trên **toàn bộ 28 nhãn cố định** từ metadata. Trong 2 ngày Test (`16-10-11.csv`, `16-10-12.csv`), chỉ **18/28 lớp** có mẫu (`support > 0`); 10 lớp vắng mặt nhận F1 = `0.00`. Vì vậy báo cáo trình bày song song cả **Macro F1 (28 nhãn)** và **Macro F1 (18 lớp có mặt)**. Latency là phép đo CPU host, không phải router đích.

## 1. Tổng quan Thực nghiệm Giai đoạn 2

- **Tập Train (16 ngày: `16-09-23` → `16-10-08`):** `983,062` mẫu cửa sổ 10s (`13,544,056` gói tin).
- **Tập Validation (2 ngày: `16-10-09`, `16-10-10`):** `103,386` mẫu cửa sổ 10s (`901,179` gói tin).
- **Tập Test (2 ngày: `16-10-11`, `16-10-12`):** `86,930` mẫu cửa sổ 10s (`6,615,819` gói tin).
- **Số nhãn phân loại:** **28 nhãn** thiết bị (`18` lớp có mặt trong Test) và **9 nhóm Category** (`8` nhóm có mặt trong Test).
- **Số mô hình thử nghiệm:** 7 mô hình (2 Baselines + 5 giải thuật ML đại diện).
- **Tổng thời gian chạy `evaluate_all.py`:** `594.22 giây`.

---

## 2. Bảng Tổng kết Kết quả Benchmark Toàn diện

Nguồn: `reports/benchmark_results.csv` và kiểm tra trực tiếp trên 18 lớp có mặt trong Test.

| Nhóm | Mô hình | Accuracy | Balanced Acc | Macro Prec (28) | Macro Rec (28) | Macro F1 (28) | Macro F1 (18 có mặt) | Weighted F1 | Train Time | Latency (µs/mẫu) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trivial Baseline** | Dummy (Majority) | 15.94% | 5.56% | 0.57% | 3.57% | 0.98% | — | 4.38% | 0.07s | 0.12 µs |
| **Linear Baseline** | Logistic Regression | 76.96% | 54.15% | 39.00% | 34.81% | 35.65% | — | 76.81% | 138.14s | 0.17 µs |
| **Single Tree** | Decision Tree | 96.41% | 85.73% | 56.71% | 55.11% | 54.99% | 85.54% | 96.78% | **1.67s** | 0.22 µs |
| **Ensemble (Bagging)** | **Random Forest** ⭐ | **96.97%** | 86.80% | **59.05%** | 55.80% | **56.23%** | **87.46%** | **97.22%** | 13.26s | 4.44 µs |
| **Ensemble (Boosting)** | XGBoost | 96.72% | **86.99%** | 57.24% | **55.92%** | 55.59% | 86.47% | 97.05% | 69.88s | 8.07 µs |
| **Instance-based** | KNN (k=5) | 94.16% | 83.12% | 54.79% | 53.43% | 52.34% | — | 94.33% | 2.97s | 418.71 µs |
| **Neural Network** | MLP (Neural Net) | 96.28% | 84.71% | 55.31% | 54.46% | 53.33% | — | 96.53% | 324.08s | 1.37 µs |

---

## 3. Phân tích Khoa học & Thảo luận Kết quả

### 3.1 Ý nghĩa của 2 Mô hình Baseline
1. **DummyClassifier (`15.94%` Acc, `0.98%` Macro F1):** Xác nhận việc đoán theo lớp đa số hoàn toàn thất bại trên không gian 28 lớp mất cân bằng.
2. **Logistic Regression (`76.96%` Acc, `35.65%` Macro F1):** Lưu lượng 20 ngày phức tạp hơn hẳn bản 3 ngày, khiến mô hình tuyến tính giảm mạnh hiệu quả so với các mô hình cây phi tuyến (`+20.58` điểm Macro F1 ở Random Forest).

### 3.2 So sánh giữa Random Forest và XGBoost
- **Random Forest (Default):** Dẫn đầu về Accuracy (**96.97%**), Macro F1 (**56.23%** trên 28 nhãn / **87.46%** trên 18 lớp có mặt), Weighted F1 (**97.22%**), train nhanh hơn (`13.26s` vs `69.88s`) và latency thấp hơn (`4.44 µs` vs `8.07 µs`).
- **XGBoost (Default):** Nhỉnh hơn nhẹ về Balanced Accuracy (**86.99%** vs `86.80%`) và dung lượng file gọn hơn rất nhiều (**7.32 MB** vs `333.86 MB`). Đây là lựa chọn đáng cân nhắc khi cần deploy gọn nhẹ trên server hoặc chia sẻ qua GitHub.

### 3.3 Phân tích Đánh đổi Kỹ thuật (Engineering Trade-off)

| Tiêu chí kỹ thuật | Decision Tree (Full 15) | Random Forest | XGBoost |
| :--- | :---: | :---: | :---: |
| **Độ trễ suy diễn (CPU host)** | **0.22 µs / mẫu** | 4.44 µs / mẫu | 8.07 µs / mẫu |
| **Dung lượng artifact** | **1.14 MB** | 333.86 MB | **7.32 MB** |
| **Accuracy / Macro F1 (28)** | 96.41% / 54.99% | **96.97% / 56.23%** | 96.72% / 55.59% |
| **Macro F1 (18 lớp có mặt)** | 85.54% | **87.46%** | 86.47% |
| **RAM / Latency trên router đích** | Chưa đo | Chưa đo | Chưa đo |

*(Lưu ý: `knn_k5.joblib` nặng **257.01 MB** và chậm nhất với `418.71 µs/mẫu`, không phù hợp triển khai thực tế.)*

### 3.4 Phân tích một số lớp hiếm (thí nghiệm mất cân bằng)
Nguồn: `reports/imbalance_per_class_comparison.csv` và `reports/imbalance_experiment_results.csv`.

| Thiết bị | Train / Test | DT Default | DT Balanced | RF Default | RF Balanced | XGB Default | XGB Balanced |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IPhone` | 55 / 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| `NEST Protect smoke alarm` | 73 / 4 | 50.00% | 4.20% | **66.67%** | 4.26% | 50.00% | 4.23% |
| `Withings Smart scale` | 115 / 13 | 63.64% | 6.75% | **72.73%** | 66.67% | 72.00% | 68.75% |
| `Belkin Wemo switch` | 14,304 / 1,576 | 82.47% | 71.01% | 82.77% | **83.49%** | 82.76% | 73.15% |
| `Belkin wemo motion sensor` | 16,545 / 1,651 | 76.96% | 52.46% | 77.18% | **78.00%** | 76.04% | 47.74% |

- Sử dụng `class_weight="balanced"` / `sample_weight` làm giảm Accuracy và Macro F1 tổng thể (`DT`: `54.99% → 49.26%`, `RF`: `56.23% → 54.15%`, `XGB`: `55.59% → 52.93%`). Riêng **Random Forest (Balanced)** tăng nhẹ Balanced Accuracy (`86.80% → 87.75%`).
- Ở cấp **Category (8 nhóm có mặt trong Test)**, Random Forest đạt **97.60% Accuracy**, **95.55% Balanced Accuracy** và **94.35% Macro F1**.

### 3.5 Độ quan trọng đặc trưng (Feature Importance trên 16 ngày Train)
Nguồn: `reports/feature_importance_train.csv`. Top 8 đặc trưng quan trọng nhất lần lượt là:
1. `size_max` (`0.2318`)
2. `size_min` (`0.1743`)
3. `size_mean` (`0.1101`)
4. `has_http_https` (`0.0925`)
5. `size_std` (`0.0724`)
6. `byte_rate` (`0.0554`)
7. `tcp_ratio` (`0.0544`)
8. `udp_ratio` (`0.0531`)

---

## 4. Các Tệp Artifacts đã xuất ra
1. **Bảng dữ liệu kết quả:** `reports/benchmark_results.csv`
2. **Thí nghiệm mất cân bằng:** `reports/imbalance_experiment_results.csv`, `reports/imbalance_per_class_comparison.csv`
3. **Biểu đồ:** `reports/figures/model_comparison.png`, `reports/figures/feature_importance.png`, `reports/figures/confusion_matrix_best.png`
4. **Mô hình tốt nhất (local):** `models/best_model.joblib` (Random Forest, 333.86 MB — loại khỏi Git qua `.gitignore`)
