# Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
### Đồ án môn học: NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính & An toàn thông tin

---

## 📌 Tổng quan dự án (Project Overview)
Dự án tập trung vào bài toán **nhận diện và phân loại thiết bị IoT** trong hệ thống mạng Smart Home dựa trên các đặc trưng thống kê lưu lượng mạng (Packet Metadata & Traffic Statistics) mà **không cần giải mã nội dung gói tin (Payload-agnostic)**, bảo toàn tính riêng tư và hoạt động hiệu quả ngay cả khi lưu lượng được mã hóa TLS/HTTPS.

- **Dữ liệu thực nghiệm:** Bộ dữ liệu đo kiểm thực tế [UNSW Smart Home IoT Traffic Dataset (IEEE TMC 2018)](https://iotanalytics.unsw.edu.au/iottraces) thu thập qua 20 ngày liên tục.
- **Chiến lược phân chia:** *Time-based Split* (Huấn luyện trên các ngày trước, kiểm thử trên ngày tương lai độc lập) nhằm phản ánh đúng kịch bản triển khai mạng thực tế và loại trừ triệt để hiện tượng Data Leakage.
- **Tuning và rút gọn đặc trưng:** Chọn Top 8 trên ngày validation 25, đạt **97.88% Accuracy / 80.33% Macro F1**; trên ngày test độc lập 26, Decision Tree Top 8 đạt **97.54% / 76.84%**. Tệp mô hình hiện tại có dung lượng **233.6 KB**; độ trễ trên router đích chưa được đo.
- **Ứng dụng:** Dashboard **IoT Sentinel Guard** (Flask + JavaScript + Chart.js) mô phỏng kiểm kê và phân loại các mẫu lưu lượng từ tập test.

> **Cập nhật Macro F1:** mã nguồn và các CSV trong `reports/` đã được chạy lại với toàn bộ 21 nhãn từ metadata. Bảng số trong README, các báo cáo Markdown, slide và phần văn bản notebook vẫn cần đồng bộ theo CSV mới. Xem [ghi chú chuyển đổi metric](reports/MACRO_F1_21_CLASS_NOTE.md).

---

## 📊 Tóm tắt kết quả thực nghiệm (Benchmark Summary)

### 1. Benchmark ban đầu: các mô hình Machine Learning (Full 15 Features)
| Mô hình | Accuracy | Macro F1 | Weighted F1 | Training Time | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | **97.87%** | 79.55% | **97.89%** | 4.06s | 62.0 MB |
| **XGBoost** 🏆 | 97.80% | **79.74%** | 97.83% | 29.38s | 4.5 MB |
| **Decision Tree** | 97.53% | 76.11% | 97.65% | 0.84s | 294 KB |
| **MLP Neural Net** | 97.06% | 73.97% | 97.21% | 116.45s | 289 KB |
| **k-NN (k=5, full data)** | 83.02% | 68.98% | 84.44% | 1.49s | 7.9 MB |
| **Logistic Regression** | 87.06% | 51.03% | 85.73% | 44.73s | 3.7 KB |
| **Dummy (Majority)** | 16.45% | 1.57% | 4.65% | 0.08s | 0.9 KB |

### 2. Tuning và rút gọn đặc trưng (kết quả validation ngày 16-09-25)
Bảng dưới lấy từ [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv). Mô hình được fit trên ngày 23–24; ngày 25 dùng để chọn cấu hình và số đặc trưng.

| Bộ đặc trưng | Số lượng | RF Acc | RF Macro F1 | DT Acc | DT Macro F1 | Thời gian fit DT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 15 | 15 | 97.74% | 82.20% | 97.60% | 71.15% | 0.389s |
| **Top 8** 🚀 | **8** | **98.07%** | **83.23%** | **97.88%** | **80.33%** | **0.156s** |
| Top 5 | 5 | 96.83% | 81.31% | 96.63% | 79.24% | 0.169s |

Top 8 hiện tại: `size_min`, `size_max`, `size_mean`, `has_http_https`, `size_std`, `udp_ratio`, `tcp_ratio`, `byte_count`.

### 3. Kết quả cuối trên ngày test độc lập 16-09-26
Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv).

| Mô hình đã tuning | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| Random Forest Full 15 | 97.80% | 78.87% |
| Decision Tree Full 15 | 97.55% | 76.93% |
| **Decision Tree Top 8 (Edge)** | **97.54%** | **76.84%** |

Artifact Top 8 hiện tại là **233.6 KB** (`models/edge_decision_tree_top8.joblib`). Benchmark CPU (warm-up 5 lượt, lặp 30 lần trên 52,509 mẫu test): trung bình **0.2962 µs/mẫu** (median `0.2982 µs`, p95 `0.3251 µs`, thông lượng ~3.38 triệu mẫu/giây), nhanh hơn Decision Tree Full 15 (`0.3324 µs/mẫu`). Lưu ý: đây là phép đo trên CPU máy host, **chưa đo trên router đích (OpenWrt / Raspberry Pi)**.

### 4. Thực nghiệm xử lý mất cân bằng lớp & phân loại cấp Category
Nguồn: [reports/imbalance_experiment_results.csv](reports/imbalance_experiment_results.csv) và [reports/imbalance_per_class_comparison.csv](reports/imbalance_per_class_comparison.csv).

- **`class_weight="balanced"` / `sample_weight`:** Nâng mạnh F1 của lớp hiếm `IPhone` (DT: `7.41% → 19.51%`, RF: `7.41% → 13.79%`, XGB: `20.69% → 24.24%`) và `Belkin Wemo switch` (RF: `75.18% → 81.32%`, XGB: `76.00% → 81.83%`), đồng thời tăng Balanced Acc cho DT (`86.56% → 87.09%`) và XGB (`88.35% → 89.05%`); tuy nhiên Macro F1 tổng thể giảm nhẹ do tăng dự đoán nhầm vào lớp rất ít mẫu.
- **Phân loại theo 8 nhóm Category (Random Forest):** Đạt **98.05% Accuracy**, **90.80% Balanced Accuracy** và **91.32% Macro F1**.
- **KNN full-dataset (`160,582` train / `52,509` test):** Đạt `83.02% Accuracy` (Macro F1 `68.98%`, Balanced Acc `77.86%`) — thấp hơn nhiều so với tập con 30k/10k trước đó vì hiện tượng trùng vector khoảng cách (tie-breaking) khiến `Withings Smart Baby Monitor` bị nhầm sang `Samsung Galaxy Tab` (Recall = `0.19`).

---

## 📁 Cấu trúc thư mục (Directory Structure)

```
├── application/                         # Mã nguồn Web Dashboard IoT Sentinel Guard
│   ├── app.py                           # Flask backend API (Hỗ trợ Dual-Mode Edge & Server)
│   ├── static/                          # CSS giao diện & JS xử lý biểu đồ Chart.js
│   └── templates/                       # Giao diện HTML Dashboard
├── course/                              # Tài liệu môn học & Notebook phân tích
│   ├── NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb  # Notebook chính thức nộp bài (Nhóm STT 22, 13/13 output)
│   └── NT120_DoAn_KhungMau backup.ipynb            # Bản khung mẫu gốc (backup)
├── dataset/                             # Danh sách thiết bị và 20 file nén (.zip) dữ liệu gốc
│   ├── List_Of_Devices.txt              # Ánh xạ MAC Address sang tên thiết bị
│   └── *.csv.zip                        # 20 file zip dữ liệu lưu lượng từng ngày
├── data_preprocessed/                   # Dữ liệu train/test và các encoder/scaler
│   ├── train.csv                        # Tập huấn luyện (Time-based: 23-25/09, 160k mẫu)
│   ├── test.csv                         # Tập kiểm thử (Time-based: 26/09, 52k mẫu)
│   ├── scaler.joblib                    # Bộ chuẩn hóa dữ liệu (StandardScaler fit on Train)
│   ├── label_encoder.joblib             # Bộ mã hóa nhãn thiết bị (21 classes)
│   └── category_encoder.joblib          # Bộ mã hóa danh mục nhóm thiết bị (8 classes)
├── models/                              # Các mô hình đã huấn luyện (.joblib)
│   ├── edge_decision_tree_top8.joblib   # Artifact Top 8 hiện tại (233.6 KB); latency router chưa đo
│   ├── best_model.joblib                # Mô hình tốt nhất (XGBoost / Random Forest)
│   └── ...
├── reports/                             # Biểu đồ đánh giá & kết quả benchmark
│   ├── benchmark_results.csv            # Bảng so sánh chỉ số các mô hình
│   ├── feature_pruning_results.csv      # Kết quả pruning ban đầu (lưu để đối chiếu)
│   ├── feature_pruning_validation_results.csv # Kết quả pruning trên validation ngày 25
│   ├── hyperparameter_tuning_final_test_results.csv # Kết quả cuối trên test ngày 26
│   └── figures/                         # Thư mục biểu đồ trực quan hóa
│       ├── confusion_matrix_best.png    # Ma trận nhầm lẫn
│       ├── feature_importance.png       # Biểu đồ tầm quan trọng đặc trưng
│       ├── feature_pruning_comparison.png # Biểu đồ so sánh rút gọn đặc trưng
│       └── model_comparison.png         # Biểu đồ so sánh trực quan
├── preprocess.py                        # Pipeline tiền xử lý & trích xuất đặc trưng
├── evaluate_all.py                      # Kịch bản huấn luyện & đánh giá benchmark
├── tune_and_prune.py                    # Kịch bản rút gọn đặc trưng & tối ưu Edge AI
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

### 2. Tiền xử lý dữ liệu (Nếu muốn tái tạo lại dữ liệu)
Giải nén các file dữ liệu trong `dataset/` (nếu cần xử lý từ dữ liệu thô) và chạy:

```bash
python preprocess.py
```

### 3. Huấn luyện và Đánh giá Mô hình
```bash
python evaluate_all.py
```

### 4. Tối ưu hóa và Rút gọn Đặc trưng cho Edge Router
```bash
python tune_and_prune.py
```

### 5. Khởi chạy Web Dashboard Giám sát Realtime
```bash
cd application
python app.py
```
Truy cập vào trình duyệt tại: `http://localhost:5000`

---

## 🛡️ License
Dự án được thực hiện phục vụ mục đích học tập và nghiên cứu trong khuôn khổ môn học NT120.
