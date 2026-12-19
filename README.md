# Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
### Đồ án môn học: NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính & An toàn thông tin

---

## 📌 Tổng quan dự án (Project Overview)
Dự án tập trung vào bài toán **nhận diện và phân loại thiết bị IoT** trong hệ thống mạng Smart Home dựa trên các đặc trưng thống kê lưu lượng mạng (Packet Metadata & Traffic Statistics) mà **không cần giải mã nội dung gói tin (Payload-agnostic)**, bảo toàn tính riêng tư và hoạt động hiệu quả ngay cả khi lưu lượng được mã hóa TLS/HTTPS.

- **Dữ liệu thực nghiệm:** Bộ dữ liệu đo kiểm thực tế [UNSW Smart Home IoT Traffic Dataset (IEEE TMC 2019)](https://iotanalytics.unsw.edu.au/iottraces).
- **Chiến lược phân chia (Time-based Split 20 ngày, tỉ lệ 14 / 3 / 3):**
  - **Train (14 ngày đầu):** `16-09-23.csv` → `16-10-06.csv` — **868,751 mẫu** cửa sổ 10 giây (~11.84 triệu gói tin thô).
  - **Validation (3 ngày giữa):** `16-10-07.csv` → `16-10-09.csv` — **165,478 mẫu** (sau khi lọc theo thiết bị xuất hiện ở Train) (~2.15 triệu gói tin thô).
  - **Train + Validation (17 ngày):** **1,034,229 mẫu** (~13.98 triệu gói tin thô), dùng để fit scaler và refit mô hình cuối.
  - **Test (3 ngày cuối, hoàn toàn chưa từng thấy):** `16-10-10.csv` → `16-10-12.csv` — **138,942 mẫu** (~7.08 triệu gói tin thô).
- **Quy ước nhãn:** Tập Train+Validation xuất hiện **27 lớp thiết bị** (mã hóa `0..26`) và **9 nhóm Category** (mã hóa `0..8`). Trong 3 ngày Test chỉ có **18/27 lớp** xuất hiện; 9 lớp vắng mặt trong giai đoạn test gồm: `Blipcare Blood Pressure meter`, `IPhone`, `MacBook`, `MacBook/Iphone`, `PIX-STAR Photo-frame`, `TP-Link Day Night Cloud camera`, `TP-Link Smart plug`, `Withings Smart Baby Monitor`, `iHome`.
- **Tuning và rút gọn đặc trưng:** Tìm kiếm siêu tham số và xếp hạng tầm quan trọng đặc trưng thực hiện trên **14 ngày Train**; chọn cấu hình/bộ đặc trưng trên **3 ngày Validation**; sau khi chốt mới refit trên **17 ngày Train+Validation** và đánh giá một lần duy nhất trên **3 ngày Test cuối**. Top 8 đặc trưng mới: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_rate`, `out_ratio`, `byte_count`, `tcp_ratio`. Artifact Edge **588.5 KiB**; latency của artifact này chưa được đo lại trên CPU host hoặc router.
- **Ứng dụng:** Dashboard **IoT Sentinel Guard** (Flask + JavaScript + Chart.js) mô phỏng kiểm kê và phân loại các mẫu lưu lượng từ tập test cuối.

> **Quan trọng về Macro F1:** Macro F1 trong các báo cáo/CSV chính được tính trên **toàn bộ 27 nhãn cố định** từ `dataset_metadata.json` (`zero_division=0`), nên 9 nhãn vắng mặt ở tập test đóng góp F1 = 0%. Để thuận tiện diễn giải, [reports/model_metrics_27_vs_18_classes.csv](reports/model_metrics_27_vs_18_classes.csv) báo cáo song song Macro F1 trên **27 nhãn** và trên **18 nhãn có mặt** ở tập test. Xem [ghi chú metric](reports/MACRO_F1_27_CLASS_NOTE.md).

---

## 📊 Tóm tắt kết quả thực nghiệm (Benchmark Summary)

### 1. Benchmark các mô hình Machine Learning (Full 15 Features, train 17 ngày, test 3 ngày)
Nguồn: [reports/benchmark_results.csv](reports/benchmark_results.csv). Các mô hình được fit trên `train.csv` (17 ngày, 1,034,229 mẫu) và đánh giá trên `test.csv` (3 ngày cuối, 138,942 mẫu). Riêng KNN được fit trên **100,000 mẫu con** của tập train (rút ngẫu nhiên, `random_state=42`) do giới hạn bộ nhớ khi lưu/tính toán trên 1 triệu mẫu; đây là điểm khác biệt phạm vi fit so với các mô hình còn lại.

| Mô hình | Accuracy | Balanced Acc | Macro F1 (27 nhãn) | Macro F1 (18 nhãn có mặt) | Weighted F1 | Training Time | Infer Latency (CPU host) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | **97.36%** | 87.58% | **59.59%** | **89.39%** | **97.60%** | 145.13s | 43.04 µs/mẫu |
| **XGBoost** 🏆 | 97.06% | 87.39% | 59.14% | 88.71% | 97.37% | 499.65s | 99.04 µs/mẫu |
| **Decision Tree** | 96.63% | 84.71% | 56.92% | 85.38% | 96.93% | 7.62s | 0.49 µs/mẫu |
| **MLP (Neural Net)** | 96.29% | 83.65% | 55.00% | 82.49% | 96.55% | 1383.09s | 9.75 µs/mẫu |
| **k-NN (k=5, 100k mẫu con)** | 95.26% | 75.76% | 51.58% | 77.38% | 95.68% | 0.89s | 468.93 µs/mẫu |
| **Logistic Regression** | 77.85% | 54.87% | 37.73% | 56.59% | 77.88% | 430.72s | 1.44 µs/mẫu |
| **Dummy (Majority)** | 16.19% | 5.56% | 1.03% | 1.55% | 4.51% | 0.42s | 0.02 µs/mẫu |

> Lưu ý: Logistic Regression không hội tụ sau `max_iter=300` trên 1,034,229 mẫu; MLP chạm `max_iter=40`. Đây là kết quả của cấu hình benchmark hiện tại và được báo cáo trung thực.

### 2. Tuning và rút gọn đặc trưng (chọn cấu hình trên 3 ngày Validation)
Nguồn: [reports/hyperparameter_tuning_validation_results.csv](reports/hyperparameter_tuning_validation_results.csv) và [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv). Quá trình `RandomizedSearchCV` dùng mẫu con 150,000 dòng của 14 ngày Train với 6 fold chronological mở rộng (`ForwardDaySplit`: train các ngày trước, validate khối ngày kế tiếp); cấu hình tốt nhất sau đó được đánh giá trên 3 ngày Validation tách riêng.

| Bộ đặc trưng | Số lượng | RF Validation Acc | RF Validation Macro F1 | DT Validation Acc | DT Validation Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full 15 | 15 | 96.26% | 66.16% | 96.14% | 65.28% |
| Top 8 (Edge candidate được chọn) | 8 | 95.23% | 61.99% | 94.97% | 62.06% |
| Top 5 Minimal | 5 | 94.26% | 62.33% | 93.84% | 57.84% |

Cấu hình tốt nhất:
- **Random Forest:** `n_estimators=50, max_depth=20, min_samples_split=5, min_samples_leaf=1, max_features=0.8, class_weight='balanced_subsample'` (Validation: **96.08% Acc / 66.47% Macro F1 / 27 nhãn**).
- **Decision Tree:** `max_depth=12, min_samples_split=2, min_samples_leaf=2, max_features=0.8, criterion='entropy'` (Validation: **95.63% Acc / 64.06% Macro F1 / 27 nhãn**).

Thứ hạng tầm quan trọng đặc trưng trên 14 ngày Train ([CSV](reports/feature_importance_fit_23_24.csv)): `size_max` (0.2247), `size_mean` (0.1480), `size_std` (0.1289), `size_min` (0.1156), `byte_rate` (0.0721), `out_ratio` (0.0686), `byte_count` (0.0653), `tcp_ratio` (0.0352) — chính là **Top 8** được dùng cho artifact Edge. Các đặc trưng còn lại: `has_http_https` (0.0351), `udp_ratio` (0.0351), `iat_approx` (0.0235), `pkt_rate` (0.0183), `pkt_count` (0.0178), `has_dns` (0.0074), `has_ntp` (0.0044).

### 3. Kết quả cuối trên 3 ngày Test được giữ riêng (16-10-10 → 16-10-12)
Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv); cấu hình đã chọn được refit trên 1,034,229 mẫu (17 ngày) rồi đánh giá trên 138,942 mẫu test.

| Mô hình đã tuning (refit 17 ngày) | Accuracy | Macro F1 (27 nhãn) | Macro F1 (18 nhãn có mặt) | Balanced Acc | Kích thước artifact |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Full 15 | 96.66% | 55.52% | 83.29% | 88.70% | 95.31 MB |
| Decision Tree Full 15 | **96.87%** | **55.61%** | **83.41%** | 85.19% | 0.73 MB |
| **Decision Tree Top 8 (Edge)** | 95.56% | 51.96% | 77.93% | 76.42% | **588.5 KiB** |

Artifact Top 8 hiện tại là **588.5 KiB** (`models/edge_decision_tree_top8.joblib`). Độ trễ CPU host của artifact hiện tại **chưa được đo lại**; độ trễ trên router đích (OpenWrt / Raspberry Pi) cũng chưa được đo. Kích thước Top 8 tăng từ 278.1 KiB (artifact cũ) lên 588.5 KiB do cây quyết định học trên 1,034,229 mẫu với 27 lớp thay vì 1.6 triệu mẫu/21 lớp trước đây.

### 4. Thực nghiệm xử lý mất cân bằng lớp & phân loại cấp Category
Nguồn: [reports/imbalance_experiment_results.csv](reports/imbalance_experiment_results.csv) và [reports/imbalance_per_class_comparison.csv](reports/imbalance_per_class_comparison.csv) (train 17 ngày: 1,034,229 mẫu; test 3 ngày cuối: 138,942 mẫu; cùng quy ước 27 nhãn).

| Thí nghiệm | Accuracy | Balanced Acc | Macro F1 (27 nhãn) | Weighted F1 | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Default) | 96.63% | 84.71% | 56.92% | 96.93% | 5.83s |
| Decision Tree (Balanced) | 94.68% | **87.40%** | 52.69% | 95.79% | 7.61s |
| Random Forest (Default) | 97.36% | 87.58% | 59.59% | 97.60% | 151.54s |
| Random Forest (Balanced) | 96.52% | **88.17%** | 55.79% | 97.05% | 233.90s |
| XGBoost (Default) | 97.03% | 87.34% | 59.11% | 97.34% | 255.11s |
| XGBoost (Balanced sample_weight) | 95.98% | **89.03%** | 55.17% | 96.72% | 223.53s |
| **Random Forest — Category (9 classes)** | **97.76%** | **95.81%** | **94.71%** | 97.80% | 163.32s |

- **Cân bằng lớp (`class_weight='balanced'` / `sample_weight`):** Giúp tăng Balanced Accuracy (DT +2.69 điểm, RF +0.59 điểm, XGB +1.69 điểm) và Macro Recall (XGB 58.23%→59.36%), nhưng **giảm Macro F1** (DT 56.92%→52.69%, RF 59.59%→55.79%, XGB 59.11%→55.17%) do Precision sụt và một số lớp hiếm bị dự đoán nhầm nhiều hơn. Ví dụ F1 lớp `NEST Protect smoke alarm` giảm mạnh từ 85.71% xuống 5.38% ở RF, `Belkin Wemo switch` giảm từ 83.44% xuống 78.66%. Vì vậy không áp dụng class-weight phổ quát cho mô hình chính.
- **Phân loại theo 9 nhóm Category (Random Forest):** Đạt **97.76% Accuracy / 94.71% Macro F1 / 95.81% Balanced Accuracy** — cao hơn hẳn phân loại chi tiết 27 thiết bị vì bài toán thô hơn, ranh giới giữa các nhóm rõ ràng hơn. Đáng chú ý Accuracy category gần bằng Accuracy thiết bị dù chỉ 9 lớp, do các lớp đa số vẫn chiếm ưu thế.
- **Nguyên nhân Macro F1 (27 nhãn) thấp hơn nhiều so với Accuracy:** 9/27 nhãn không xuất hiện trong 3 ngày test nên nhận F1 = 0%; ngoài ra các nhãn hiếm như `Android Phone` (408 mẫu, RF F1 18.42%), `Withings Smart scale` (17 mẫu) và `NEST Protect smoke alarm` (8 mẫu) có F1 thấp hơn hẳn nhóm đa số. Khi tính trên 18 nhãn thực sự có mặt, Macro F1 của Random Forest benchmark đạt **89.39%**, XGBoost 88.71%, Decision Tree 85.38%.
- **KNN benchmark:** fit trên 100,000 mẫu con, đạt 95.26% Accuracy / 51.58% Macro F1 (27 nhãn) / 77.38% (18 nhãn có mặt); latency 468.93 µs/mẫu.

---

## 📁 Cấu trúc thư mục (Directory Structure)

```
├── application/                         # Mã nguồn Web Dashboard IoT Sentinel Guard
│   ├── app.py                           # Flask backend API (Hỗ trợ Dual-Mode Edge & Server)
│   ├── static/                          # CSS giao diện & JS xử lý biểu đồ Chart.js
│   └── templates/                       # Giao diện HTML Dashboard
├── course/                              # Tài liệu môn học & Notebook phân tích
│   ├── NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb  # Notebook phân tích chính của nhóm
│   └── NT120_DoAn_KhungMau backup.ipynb            # Bản khung mẫu gốc (backup)
├── dataset/                             # Danh sách thiết bị và 20 file nén (.zip) dữ liệu gốc
│   ├── List_Of_Devices.txt              # Ánh xạ MAC Address sang tên thiết bị
│   └── *.csv.zip                        # 20 file zip dữ liệu lưu lượng từng ngày
├── data_preprocessed/                   # Dữ liệu train/test và các encoder/scaler
│   ├── train.csv                        # Train+Validation 17 ngày (1,034,229 mẫu) + raw/scaled features
│   ├── train_14days.csv                 # Riêng 14 ngày Train (868,751 mẫu)
│   ├── test.csv                         # Test 3 ngày cuối (138,942 mẫu)
│   ├── scaler.joblib                    # StandardScaler fit trên 17 ngày Train+Val
│   ├── label_encoder.joblib             # Bộ mã hóa nhãn thiết bị (27 classes)
│   ├── category_encoder.joblib          # Bộ mã hóa danh mục nhóm thiết bị (9 classes)
│   └── dataset_metadata.json            # Metadata: file, packet counts, class lists
├── models/                              # Các mô hình đã huấn luyện (.joblib)
│   ├── edge_decision_tree_top8.joblib   # Artifact Top 8 hiện tại (588.5 KiB); latency chưa đo lại
│   ├── edge_model_metadata.json         # Metadata artifact Edge
│   ├── random_forest.joblib             # Benchmark RF mặc định (324 MB)
│   ├── xgboost.joblib                   # Benchmark XGBoost (7.4 MB)
│   ├── decision_tree.joblib             # Benchmark Decision Tree (1.01 MB)
│   ├── best_model.joblib                # Mô hình có Macro F1 cao nhất benchmark (Random Forest)
│   └── ...                              # Các mô hình benchmark & tuned khác
├── reports/                             # Biểu đồ đánh giá & kết quả benchmark
│   ├── benchmark_results.csv            # Bảng so sánh 7 mô hình trên split mới
│   ├── hyperparameter_tuning_final_test_results.csv # Kết quả refit 17 ngày / test 3 ngày
│   ├── hyperparameter_tuning_validation_results.csv # Kết quả chọn cấu hình trên 3 ngày Validation
│   ├── hyperparameter_search_cv_results.csv         # Kết quả RandomizedSearchCV
│   ├── feature_importance_fit_23_24.csv # Tầm quan trọng đặc trưng trên 14 ngày Train
│   ├── feature_pruning_validation_results.csv       # So sánh bộ đặc trưng trên Validation
│   ├── imbalance_experiment_results.csv # Thí nghiệm cân bằng lớp + Category
│   ├── imbalance_per_class_comparison.csv           # F1 một số lớp hiếm
│   ├── model_metrics_27_vs_18_classes.csv           # Macro F1 27 nhãn vs 18 nhãn có mặt
│   ├── per_class_f1_new_split.csv                   # F1 từng lớp của các mô hình chính
│   ├── MACRO_F1_27_CLASS_NOTE.md                    # Ghi chú quy ước metric
│   └── figures/                         # Biểu đồ: model_comparison, confusion_matrix_best,
│                                        # feature_importance, feature_pruning_validation_comparison
├── preprocess.py                        # Pipeline tiền xử lý & trích xuất đặc trưng
├── evaluate_all.py                      # Kịch bản huấn luyện & đánh giá benchmark
├── tune_and_prune.py                    # Kịch bản tuning, rút gọn đặc trưng & refit cuối
├── experiment_imbalance.py              # Thí nghiệm mất cân bằng lớp & category
├── metrics_utils.py                     # Hàm Macro F1 dùng chung
├── requirements.txt                     # Danh sách thư viện Python cần thiết
└── README.md                            # Hướng dẫn dự án
```

> Ghi chú lịch sử: các file `recheck_edge_candidates.py`, `reports/edge_candidate_recheck_day27.csv`, `reports/feature_pruning_results.csv` thuộc đợt phân tích split cũ (train 3–4 ngày, test 1 ngày) và không còn được dùng cho kết quả chính của bản 20 ngày.

---

## 🚀 Hướng dẫn cài đặt và sử dụng (Getting Started)

### 1. Cài đặt môi trường
Khuyến nghị sử dụng Python 3.9+:

```bash
git clone https://github.com/baongdqu/iot_device_classification.git
cd iot_device_classification
pip install -r requirements.txt
```

### 2. Tiền xử lý dữ liệu (14 ngày Train / 3 ngày Val / 3 ngày Test)
```bash
python preprocess.py
```
Lưu ý: chạy lại toàn bộ 20 ngày CSV mất khoảng 4.7 phút trên máy thí nghiệm.

### 3. Huấn luyện và Đánh giá Mô hình
```bash
python evaluate_all.py
```

### 4. Tối ưu hóa, Rút gọn Đặc trưng và Refit mô hình cuối
```bash
python tune_and_prune.py
```

### 5. Thí nghiệm mất cân bằng lớp & phân loại Category
```bash
python experiment_imbalance.py
```

### 6. Khởi chạy Web Dashboard mô phỏng mẫu từ tập test
```bash
cd application
python app.py
```
Truy cập vào trình duyệt tại: `http://localhost:5000`

---

## 🛡️ License
Dự án được thực hiện phục vụ mục đích học tập và nghiên cứu trong khuôn khổ môn học NT120.
