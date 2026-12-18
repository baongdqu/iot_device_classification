# Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
### Đồ án môn học: NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính & An toàn thông tin

---

## 📌 Tổng quan dự án (Project Overview)
Dự án tập trung vào bài toán **nhận diện và phân loại thiết bị IoT** trong hệ thống mạng Smart Home dựa trên các đặc trưng thống kê lưu lượng mạng (Packet Metadata & Traffic Statistics) mà **không cần giải mã nội dung gói tin (Payload-agnostic)**, bảo toàn tính riêng tư và hoạt động hiệu quả ngay cả khi lưu lượng được mã hóa TLS/HTTPS.

- **Dữ liệu thực nghiệm:** Bộ dữ liệu đo kiểm thực tế [UNSW Smart Home IoT Traffic Dataset (IEEE TMC 2019)](https://iotanalytics.unsw.edu.au/iottraces) thu thập qua 20 ngày liên tục.
- **Chiến lược phân chia:** Benchmark ban đầu train trên ngày 23–25 và test trên ngày 26; scaler dùng trong tuning đã fit trên cả ngày 25 nên validation ngày 25 chưa hoàn toàn độc lập ở bước tiền xử lý. Recheck ứng viên Edge fit ngày 23–26, dùng ngày 27 để chọn; ngày 28 được giữ cho test cuối sau khi nhóm chốt ứng viên.
- **Tuning và rút gọn đặc trưng:** Benchmark ban đầu cho Decision Tree Top 8 **96.30% Accuracy / 68.45% Macro F1** trên validation ngày 25 và **96.03% / 69.55%** trên test ngày 26. Artifact Edge hiện tại là **278.1 KiB**; latency cho artifact này chưa được đo lại trên CPU host hoặc router.
- **Ứng dụng:** Dashboard **IoT Sentinel Guard** (Flask + JavaScript + Chart.js) mô phỏng kiểm kê và phân loại các mẫu lưu lượng từ tập test.

> **Cập nhật Macro F1:** các CSV trong `reports/` dùng toàn bộ 21 nhãn từ metadata; xem [ghi chú chuyển đổi metric](reports/MACRO_F1_21_CLASS_NOTE.md).

---

## 📊 Tóm tắt kết quả thực nghiệm (Benchmark Summary)

### 1. Benchmark ban đầu: các mô hình Machine Learning (Full 15 Features)
| Mô hình | Accuracy | Macro F1 | Weighted F1 | Training Time | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | **97.87%** | 75.77% | **97.89%** | 1.72s | 62.0 MB |
| **XGBoost** 🏆 | 97.78% | **76.49%** | 97.81% | 9.33s | 4.5 MB |
| **Decision Tree** | 97.53% | 72.48% | 97.65% | 0.93s | 294 KB |
| **MLP Neural Net** | 97.06% | 73.97% | 97.21% | 59.58s | 289 KB |
| **k-NN (k=5, full data)** | 83.02% | 65.69% | 84.44% | 0.74s | 43.3 MB |
| **Logistic Regression** | 87.06% | 48.60% | 85.73% | 32.38s | 3.7 KB |
| **Dummy (Majority)** | 16.45% | 1.35% | 4.65% | 0.35s | 0.9 KB |

### 2. Tuning và rút gọn đặc trưng (kết quả validation ngày 16-09-25)
Bảng dưới lấy từ [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv). Mô hình được fit trên ngày 23–24; ngày 25 dùng để chọn cấu hình và số đặc trưng.

| Bộ đặc trưng | Số lượng | RF Acc | RF Macro F1 | DT Acc | DT Macro F1 | Thời gian fit DT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 15 | 15 | 97.57% | 74.81% | 97.05% | 71.23% | 0.236s |
| Top 8 (artifact hiện tại, đã đánh giá) | 8 | 97.27% | 72.75% | 96.30% | 68.45% | 0.171s |
| Top 5 | 5 | 97.33% | 72.49% | 96.69% | 70.07% | 0.140s |

Top 5 đạt điểm Decision Tree validation ngày 25 cao hơn Top 8 (96.69% / 70.07% so với 96.30% / 68.45%) và dùng ít đặc trưng hơn. Trong lần so sánh mới, fit trên ngày 23–26 và dùng ngày 27 để chọn: Top 8 đạt 69.79% Macro F1 cố định 21 lớp / 94.06% Balanced Accuracy; Top 5 đạt 69.02% / 92.66%. Top 5 có Accuracy cao hơn 0.20 điểm và artifact nhỏ hơn 48.1 KiB. Nhóm chưa chốt ưu tiên; ngày 27 chỉ dùng để chọn, cần giữ ngày 28 cho test cuối. Kết quả ở [CSV](reports/edge_candidate_recheck_day27.csv), có thể tái tạo bằng [script](recheck_edge_candidates.py).

Top 8 hiện tại: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_count`, `byte_rate`, `out_ratio`, `iat_approx`.

### 3. Kết quả cuối trên ngày test được giữ riêng theo thời gian 16-09-26
Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv).

| Mô hình đã tuning | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| Random Forest Full 15 | 97.16% | 75.19% |
| Decision Tree Full 15 | 96.38% | 70.54% |
| **Decision Tree Top 8 (Edge)** | **96.03%** | **69.55%** |

Artifact Top 8 hiện tại là **278.1 KiB** (`models/edge_decision_tree_top8.joblib`). Độ trễ CPU host của artifact hiện tại chưa được đo lại; độ trễ trên router đích (OpenWrt / Raspberry Pi) cũng chưa được đo.

### 4. Thực nghiệm xử lý mất cân bằng lớp & phân loại cấp Category
Nguồn: [reports/imbalance_experiment_results.csv](reports/imbalance_experiment_results.csv) và [reports/imbalance_per_class_comparison.csv](reports/imbalance_per_class_comparison.csv).

- **`class_weight="balanced"` / `sample_weight`:** Cải thiện F1 của một số lớp hiếm, gồm `IPhone` (DT: `7.41% → 19.51%`, RF: `7.41% → 13.79%`, XGB: `16.67% → 18.75%`) và `Belkin Wemo switch` (RF: `75.18% → 81.32%`, XGB: `76.00% → 81.83%`). Hiệu quả tổng thể khác nhau: Macro F1 của DT tăng nhẹ (`72.48% → 72.93%`), nhưng giảm ở RF (`75.77% → 73.26%`) và XGBoost (`76.49% → 72.69%`). Balanced Accuracy cũng không tăng ở mọi mô hình.
- **Phân loại theo 8 nhóm Category (Random Forest):** Đạt **98.05% Accuracy**, **90.80% Balanced Accuracy** và **91.32% Macro F1**.
- **KNN full-dataset (`160,582` train / `52,509` test):** Đạt `83.02% Accuracy` (Macro F1 `65.69%`, Balanced Acc `77.86%`) — thấp hơn nhiều so với tập con 30k/10k trước đó. Hiện tượng trùng vector khoảng cách (tie-breaking) khiến `Withings Smart Baby Monitor` bị nhầm sang `Samsung Galaxy Tab` (Recall = `0.19`).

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
│   ├── train.csv                        # Tập huấn luyện (Time-based: 23-25/09, 160k mẫu)
│   ├── test.csv                         # Tập kiểm thử (Time-based: 26/09, 52k mẫu)
│   ├── scaler.joblib                    # Bộ chuẩn hóa dữ liệu (StandardScaler fit on Train)
│   ├── label_encoder.joblib             # Bộ mã hóa nhãn thiết bị (21 classes)
│   └── category_encoder.joblib          # Bộ mã hóa danh mục nhóm thiết bị (8 classes)
├── models/                              # Các mô hình đã huấn luyện (.joblib)
│   ├── edge_decision_tree_top8.joblib   # Artifact Top 8 hiện tại (278.1 KiB); latency chưa đo lại
│   ├── best_model.joblib                # Mô hình tốt nhất (XGBoost / Random Forest)
│   └── ...
├── reports/                             # Biểu đồ đánh giá & kết quả benchmark
│   ├── benchmark_results.csv            # Bảng so sánh chỉ số các mô hình
│   ├── feature_pruning_results.csv      # Kết quả pruning ban đầu (lưu để đối chiếu)
│   ├── feature_pruning_validation_results.csv # Kết quả pruning trên validation ngày 25
│   ├── hyperparameter_tuning_final_test_results.csv # Kết quả benchmark ban đầu trên test ngày 26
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

### 5. Khởi chạy Web Dashboard mô phỏng mẫu từ tập test
```bash
cd application
python app.py
```
Truy cập vào trình duyệt tại: `http://localhost:5000`

---

## 🛡️ License
Dự án được thực hiện phục vụ mục đích học tập và nghiên cứu trong khuôn khổ môn học NT120.
