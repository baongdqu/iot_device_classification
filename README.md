# Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
### Đồ án môn học: NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính & An toàn thông tin

---

## 📌 Tổng quan dự án (Project Overview)
Dự án tập trung vào bài toán **nhận diện và phân loại thiết bị IoT** trong hệ thống mạng Smart Home dựa trên các đặc trưng thống kê lưu lượng mạng (Packet Metadata & Traffic Statistics) mà **không cần giải mã nội dung gói tin (Payload-agnostic)**, bảo toàn tính riêng tư và hoạt động hiệu quả ngay cả khi lưu lượng được mã hóa TLS/HTTPS.

- **Dữ liệu thực nghiệm:** Bộ dữ liệu đo kiểm thực tế [UNSW Smart Home IoT Traffic Dataset (IEEE TMC 2019)](https://iotanalytics.unsw.edu.au/iottraces) thu thập qua **20 ngày liên tục** (`16-09-23.csv` → `16-10-12.csv`).
- **Chiến lược phân chia theo thời gian (Time-based Split — 16 / 2 / 2 ngày):**
  - **Train (16 ngày):** `16-09-23.csv` → `16-10-08.csv` (`983,062` mẫu từ `13,544,056` gói tin). `StandardScaler` và `LabelEncoder` chỉ được fit trên tập Train.
  - **Validation (2 ngày):** `16-10-09.csv`, `16-10-10.csv` (`103,386` mẫu từ `901,179` gói tin) — dùng để chọn siêu tham số và rút gọn đặc trưng.
  - **Test cuối (2 ngày):** `16-10-11.csv`, `16-10-12.csv` (`86,930` mẫu từ `6,615,819` gói tin) — chỉ mở khi chấm điểm cuối.
- **Không gian nhãn:** **28 lớp thiết bị** (`device_classes`) và **9 nhóm thiết bị** (`category_classes`). Trong 2 ngày Test có **18/28 lớp** thực tế xuất hiện (`support > 0`) và **8/9 nhóm** Category.
- **Ứng dụng:** Dashboard **IoT Sentinel Guard** (Flask + JavaScript + Chart.js) tự động đọc số lớp và chỉ số mô hình từ `data_preprocessed/dataset_metadata.json`, `models/edge_model_metadata.json` và `reports/benchmark_results.csv`.

> **Lưu ý về Macro F1 (28 nhãn):** Các script đánh giá cố định tính Macro F1 trên **đủ 28 nhãn** từ metadata (10 lớp không xuất hiện trong 2 ngày Test bị tính F1 = `0.00`). Vì vậy báo cáo này trình bày song song cả **Macro F1 (28 nhãn)** và **Macro F1 (18 lớp có mặt)**. Xem thêm [ghi chú chuẩn hóa Macro F1](reports/MACRO_F1_21_CLASS_NOTE.md).

---

## 📊 Tóm tắt kết quả thực nghiệm (20 ngày Time-based Split)

### 1. Benchmark các mô hình Machine Learning (Full 15 Features)
Nguồn: [reports/benchmark_results.csv](reports/benchmark_results.csv).

| Mô hình | Accuracy | Macro F1 (28 nhãn) | Macro F1 (18 lớp có mặt) | Weighted F1 | Train Time | Infer Latency | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | **96.97%** | **56.23%** | **87.46%** | **97.22%** | 13.26s | 4.44 µs | 333.86 MB |
| **XGBoost** | 96.72% | 55.59% | 86.47% | 97.05% | 69.88s | 8.07 µs | 7.32 MB |
| **Decision Tree** | 96.41% | 54.99% | 85.54% | 96.78% | 1.67s | 0.22 µs | 1.14 MB |
| **MLP (Neural Net)** | 96.28% | 53.33% | — | 96.53% | 324.08s | 1.37 µs | 0.29 MB |
| **KNN (k=5)** | 94.16% | 52.34% | — | 94.33% | 2.97s | 418.71 µs | 257.01 MB |
| **Logistic Regression** | 76.96% | 35.65% | — | 76.81% | 138.14s | 0.17 µs | 4.5 KB |
| **Dummy (Majority)** | 15.94% | 0.98% | — | 4.38% | 0.07s | 0.12 µs | 1.0 KB |

### 2. Tuning và rút gọn đặc trưng (Validation: `16-10-09`, `16-10-10`)
Nguồn: [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv). Độ quan trọng đặc trưng được trích xuất trên toàn bộ tập Train 16 ngày ([reports/feature_importance_train.csv](reports/feature_importance_train.csv)), siêu tham số tìm qua CV 3-fold trên 4 ngày cuối tập Train (`16-10-05` → `16-10-08`).

| Bộ đặc trưng | Số lượng | RF Val Acc | RF Val Macro F1 (28) | DT Val Acc | DT Val Macro F1 (28) | RF Fit Time | DT Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 15 Features | 15 | 97.91% | 54.54% | 97.75% | 53.99% | 176.971s | 3.395s |
| **Top 8 Features (Edge)** | 8 | 97.87% | **54.77%** | 97.72% | 53.35% | 38.375s | 1.523s |
| Top 5 Minimal Features | 5 | 95.58% | 53.08% | 95.42% | 52.70% | 29.405s | 1.013s |

**Top 8 đặc trưng mới:** `size_max`, `size_min`, `size_mean`, `has_http_https`, `size_std`, `byte_rate`, `tcp_ratio`, `udp_ratio`.

### 3. Kết quả cuối trên tập Test (`16-10-11`, `16-10-12`)
Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv).

| Mô hình đã tuning | Accuracy | Macro F1 (28 nhãn) | Macro F1 (18 lớp có mặt) | Final fit time | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned Random Forest Full 15** | **97.02%** | 55.37% | 86.13% | 138.451s | 508.39 MB |
| Tuned Decision Tree Full 15 | 96.22% | 53.64% | — | 6.415s | 1.39 MB |
| **Tuned Decision Tree Top 8 (Edge)** | 95.67% | 54.37% | — | 1.600s | **1.34 MB (1,375.9 KiB)** |

*Lưu ý:* Độ trễ CPU host và router đích (OpenWrt / Raspberry Pi) của artifact Edge Top 8 mới chưa được đo lại.

### 4. Thực nghiệm xử lý mất cân bằng lớp & phân loại cấp Category
Nguồn: [reports/imbalance_experiment_results.csv](reports/imbalance_experiment_results.csv) và [reports/imbalance_per_class_comparison.csv](reports/imbalance_per_class_comparison.csv).

- **`class_weight="balanced"` / `sample_weight`:** Không cải thiện Macro F1 tổng thể trên bộ 20 ngày (`DT`: `54.99% → 49.26%`, `RF`: `56.23% → 54.15%`, `XGB`: `55.59% → 52.93%`). Riêng **Random Forest (Balanced)** tăng nhẹ Balanced Accuracy (`86.80% → 87.75%`) và cải thiện F1 cho `Belkin Wemo switch` (`82.77% → 83.49%`) và `Belkin wemo motion sensor` (`77.18% → 78.00%`).
- **Phân loại theo Category (8 nhóm có mặt trong Test, Random Forest):** Đạt **97.60% Accuracy**, **95.55% Balanced Accuracy** và **94.35% Macro F1**.

---

## 📁 Cấu trúc thư mục (Directory Structure)

```
├── application/                         # Mã nguồn Web Dashboard IoT Sentinel Guard
│   ├── app.py                           # Flask backend API (đọc động metric & số lớp)
│   ├── static/                          # CSS giao diện & JS xử lý biểu đồ Chart.js
│   └── templates/index.html             # Giao diện HTML Dashboard (động Jinja2)
├── course/                              # Tài liệu môn học & Notebook phân tích
├── dataset/                             # Danh sách thiết bị & 20 file CSV/ZIP gốc
├── data_preprocessed/                   # Dữ liệu train/val/test & scaler/encoder (28 classes)
│   ├── train.csv                        # Train (16 ngày: 23/09–08/10, 983,062 mẫu)
│   ├── val.csv                          # Validation (2 ngày: 09–10/10, 103,386 mẫu)
│   ├── test.csv                         # Test (2 ngày: 11–12/10, 86,930 mẫu)
│   ├── dataset_metadata.json            # Metadata phân chia & danh sách 28 lớp
│   ├── scaler.joblib                    # StandardScaler fit chỉ trên tập Train
│   ├── label_encoder.joblib             # LabelEncoder (28 classes)
│   └── category_encoder.joblib          # Category Encoder (9 classes)
├── models/                              # Các mô hình đã huấn luyện (.joblib)
│   ├── edge_decision_tree_top8.joblib   # Edge Top 8 (1.34 MB)
│   ├── edge_model_metadata.json         # Metadata mô hình Edge Top 8
│   ├── xgboost.joblib                   # XGBoost Full 15 (7.32 MB)
│   ├── decision_tree.joblib             # Decision Tree Full 15 (1.14 MB)
│   └── ...                              # Các file >100 MB được loại khỏi Git
├── reports/                             # Biểu đồ đánh giá & kết quả CSV
│   ├── benchmark_results.csv            # Kết quả benchmark 7 mô hình
│   ├── feature_importance_train.csv     # Feature importance trên 16 ngày Train
│   ├── feature_pruning_validation_results.csv
│   ├── hyperparameter_tuning_final_test_results.csv
│   ├── imbalance_experiment_results.csv
│   ├── imbalance_per_class_comparison.csv
│   ├── MACRO_F1_21_CLASS_NOTE.md        # Ghi chú quy ước Macro F1 (cập nhật 28 lớp)
│   └── figures/                         # Biểu đồ PNG trực quan hóa
├── preprocess.py                        # Pipeline tiền xử lý 20 ngày (16/2/2)
├── evaluate_all.py                      # Huấn luyện & đánh giá benchmark
├── tune_and_prune.py                    # Tuning (CV 4 ngày cuối) & Feature Pruning
├── experiment_imbalance.py              # Thực nghiệm mất cân bằng & Category-level
├── requirements.txt                     # Danh sách thư viện Python cần thiết
└── README.md                            # Hướng dẫn dự án
```

---

## 🚀 Hướng dẫn cài đặt và sử dụng (Getting Started)

### 1. Cài đặt môi trường
Khuyến nghị sử dụng Python 3.9+:

```bash
git clone https://github.com/baongdqu/iot_device_classification.git
cd iot_device_classification
pip install -r requirements.txt
```

### 2. Tiền xử lý & huấn luyện lại (20 ngày Time-based Split)
```bash
python preprocess.py
python evaluate_all.py
python tune_and_prune.py
python experiment_imbalance.py
```

### 3. Khởi chạy Web Dashboard
```bash
cd application
python app.py
```
Truy cập vào trình duyệt tại: `http://localhost:5000`

---

## 🛡️ License
Dự án được thực hiện phục vụ mục đích học tập và nghiên cứu trong khuôn khổ môn học NT120.
