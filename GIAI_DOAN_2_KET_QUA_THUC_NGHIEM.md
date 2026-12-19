# BÁO CÁO GIAI ĐOẠN 2: THỰC NGHIỆM, ĐÁNH GIÁ & SO SÁNH MÔ HÌNH
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Chiến lược kiểm thử:** Time-based Split 20 ngày — Train 14 ngày / Validation 3 ngày / Test 3 ngày cuối

---

> Macro F1, Macro Precision và Macro Recall dưới đây được tính trên toàn bộ **27 nhãn cố định** từ metadata (trong đó 9 nhãn vắng mặt ở tập test 3 ngày nên có F1 = 0%). Cột **Macro F1 (18 nhãn có mặt)** được bổ sung từ `reports/model_metrics_27_vs_18_classes.csv`. Các chỉ số chính lấy từ `reports/benchmark_results.csv`; latency là phép đo theo lô trên CPU host, không phải router đích.

## 1. Tổng quan Thực nghiệm Giai đoạn 2

- **Tập Train+Validation (17 ngày đầu, 16-09-23 → 16-10-09):** **1,034,229 mẫu** cửa sổ 10s (tương ứng 13,984,226 gói tin thô); trong đó Train gốc 14 ngày là 868,751 mẫu và Validation 3 ngày là 165,478 mẫu.
- **Tập Test (3 ngày cuối, 16-10-10 → 16-10-12):** **138,942 mẫu** cửa sổ 10s (tương ứng 7,076,828 gói tin thô), không tham gia bất kỳ bước fit/tuning nào.
- **Số nhãn phân loại:** **27 nhãn thiết bị** trong metadata (mã hóa `0..26`) và **9 nhóm Category** (mã hóa `0..8`). Tập Test 3 ngày có **18/27 lớp** xuất hiện; 9 lớp vắng mặt: `Blipcare Blood Pressure meter`, `IPhone`, `MacBook`, `MacBook/Iphone`, `PIX-STAR Photo-frame`, `TP-Link Day Night Cloud camera`, `TP-Link Smart plug`, `Withings Smart Baby Monitor`, `iHome`.
- **Số mô hình thử nghiệm:** 7 mô hình (2 Baselines và 5 giải thuật ML đại diện).
- **Cố định ngẫu nhiên:** `RANDOM_STATE = 42`.
- **Phạm vi fit của KNN:** Do tập train 1,034,229 mẫu quá lớn cho lưu trữ KD-tree, KNN được fit trên **100,000 mẫu con** rút ngẫu nhiên (`random_state=42`); 6 mô hình còn lại fit trên toàn bộ 1,034,229 mẫu.

---

## 2. Bảng Tổng kết Kết quả Benchmark Toàn diện

Số liệu được trích xuất từ file `reports/benchmark_results.csv`:

| Nhóm | Mô hình | Accuracy (%) | Balanced Acc (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (27 nhãn, %) | Macro F1 (18 nhãn có mặt, %) | Weighted F1 (%) | Train Time (s) | Độ trễ suy diễn (µs/mẫu) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trivial Baseline** | **Dummy (Majority)** | 16.19% | 5.56% | 0.60% | 3.70% | 1.03% | 1.55% | 4.51% | 0.42s | 0.02 µs |
| **Linear Baseline** | **Logistic Regression** | 77.85% | 54.87% | 41.41% | 36.58% | 37.73% | 56.59% | 77.88% | 430.72s | 1.44 µs |
| **Single Tree** | **Decision Tree** | 96.63% | 84.71% | 59.22% | 56.47% | 56.92% | 85.38% | 96.93% | 7.62s | **0.49 µs** |
| **Ensemble (Bagging)** | **Random Forest** ⭐ | **97.36%** | 87.58% | **63.20%** | 58.38% | **59.59%** | **89.39%** | **97.60%** | 145.13s | 43.04 µs |
| **Ensemble (Boosting)** | **XGBoost** 🏆 | 97.06% | 87.39% | 61.42% | 58.26% | 59.14% | 88.71% | 97.37% | 499.65s | 99.04 µs |
| **Instance-based** | **KNN (k=5, 100k mẫu con)** | 95.26% | 75.76% | 53.87% | 50.50% | 51.58% | 77.38% | 95.68% | 0.89s | 468.93 µs |
| **Neural Network** | **MLP (Deep Net)** | 96.29% | 83.65% | 56.62% | 55.77% | 55.00% | 82.49% | 96.55% | 1383.09s | 9.75 µs |

> ⚠️ Ghi chú hội tụ: Logistic Regression dừng ở `max_iter=300` chưa hội tụ (ConvergenceWarning); MLP dừng ở `max_iter=40` chưa hội tụ. Đây là giới hạn của cấu hình benchmark hiện tại, cần nêu rõ khi so sánh.

---

## 3. Phân tích Khoa học & Thảo luận Kết quả (Mục 7 Đề cương)

### 3.1 Ý nghĩa của 2 Mô hình Baseline
1. **DummyClassifier (Floor Baseline = 16.19% Acc, 1.03% Macro F1 / 27 nhãn):**
   - Chỉ đoán theo lớp chiếm đa số (`Smart Things` hoặc `Dropcam`, mỗi lớp ~16.2% trên test) nên bỏ sót toàn bộ các lớp còn lại. Accuracy 16.19% phản ánh mức sàn của tập test 3 ngày.
2. **Logistic Regression (Linear Baseline = 77.85% Acc, 37.73% Macro F1 / 27 nhãn; 56.59% / 18 nhãn có mặt):**
   - Cho thấy 15 đặc trưng thống kê có khả năng phân tách tuyến tính ở mức khá (~78% Accuracy), nhưng kém hẳn các mô hình cây do không học được ranh giới phi tuyến giữa các thiết bị.
3. **So sánh với các mô hình cây:**
   - Random Forest đạt 59.59% Macro F1 (27 nhãn) — cao hơn Logistic Regression 21.86 điểm phần trăm; XGBoost 59.14%; Decision Tree 56.92%.
   - Trên 18 nhãn thực sự có mặt ở test, khoảng cách còn rõ hơn: RF 89.39% so với LR 56.59%.

---

### 3.2 So sánh giữa Random Forest và XGBoost
- **Về điểm số (test 3 ngày cuối):** Random Forest đạt **97.36% Accuracy / 59.59% Macro F1 (27 nhãn) / 89.39% (18 nhãn có mặt) / 87.58% Balanced Acc**; XGBoost đạt **97.06% / 59.14% / 88.71% / 87.39%**. Trên split này, Random Forest nhỉnh hơn ở mọi chỉ số chính.
- **Về thời gian:** RF fit 145.13s (100 cây, n_jobs=1), XGBoost fit 499.65s (n_jobs=1 trong benchmark) trên 1,034,229 mẫu. Trong lần chạy thí nghiệm mất cân bằng, XGBoost được dùng `n_jobs=-1` (đa luồng) để nhanh hơn.
- **Về latency (CPU host):** RF 43.04 µs/mẫu; XGBoost 99.04 µs/mẫu (đo theo lô, không phải router đích).
- **Về dung lượng:** RF 324 MB (100 cây sâu tối đa 20 trên 1 triệu mẫu); XGBoost 7.36 MB — nhỏ hơn ~44 lần nhờ histogram tree với `max_depth=6`.
- **Kết luận:** RF nhỉnh hơn về điểm và tốc độ suy diễn trong benchmark này; XGBoost có lợi thế rất lớn về dung lượng lưu trữ/phát hành. Lựa chọn phụ thuộc ưu tiên điểm số hay chi phí hạ tầng.

---

### 3.3 Phân tích Đánh đổi Kỹ thuật (Engineering Trade-off)

#### Bảng so sánh Đánh đổi Kỹ thuật (Trade-off Matrix)

| Tiêu chí kỹ thuật | Decision Tree Full 15 (benchmark) | Random Forest (benchmark) | XGBoost (benchmark) | Decision Tree Top 8 (tuning) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy test (3 ngày)** | 96.63% | **97.36%** | 97.06% | 95.56% |
| **Macro F1 (27 nhãn)** | 56.92% | **59.59%** | 59.14% | 51.96% |
| **Macro F1 (18 nhãn có mặt)** | 85.38% | **89.39%** | 88.71% | 77.93% |
| **Balanced Acc** | 84.71% | 87.58% | 87.39% | 76.42% |
| **Độ trễ suy diễn (CPU host)** | **0.49 µs/mẫu** | 43.04 µs/mẫu | 99.04 µs/mẫu | Chưa đo lại |
| **Dung lượng artifact** | 1.01 MB | 324 MB | 7.36 MB | **588.5 KiB** |
| **Số đặc trưng** | 15 | 15 | 15 | **8** |
| **Training time** | 7.62s | 145.13s | 499.65s | 3.679s (refit 17 ngày) |
| **RAM trên router đích** | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| **Khả năng triển khai biên** | Ứng viên gọn nhẹ; cần đo trên thiết bị đích | Nặng cho router | Trung bình (7.4 MB) | Ứng viên gọn nhất về dung lượng & đặc trưng |

#### Kết luận Chiến lược Triển khai Thực tế (Dual-Deployment Strategy)
1. **Kịch bản 1 — Ultra-Edge Deployment (Router LAN Gateway):**
   - **Ứng viên: Decision Tree Top 8** (8 đặc trưng, artifact **588.5 KiB**; suy diễn chỉ cần 8 phép thống kê/cửa sổ 10 giây). Trên test 3 ngày đạt **95.56% Accuracy / 51.96% Macro F1 (27 nhãn) / 77.93% (18 nhãn có mặt) / 76.42% Balanced Acc**. Artifact mới chưa được benchmark latency/RAM trên CPU host hay router đích.
   - Nếu cần độ chính xác tốt hơn với chi phí bộ nhớ vừa phải, **Decision Tree Full 15** (1.01 MB, 0.49 µs/mẫu CPU host) đạt **96.63% / 56.92% (27) / 85.38% (18)**.
2. **Kịch bản 2 — Centralized / Cloud Monitoring (Máy chủ quản trị mạng tập trung):**
   - **Lựa chọn hàng đầu trên split này: Random Forest** (97.36% Acc, 59.59% Macro F1 / 27 nhãn; 89.39% / 18 nhãn có mặt). Nếu ưu tiên dung lượng nhỏ hơn nhiều, **XGBoost** (7.36 MB) chỉ kém ~0.30–0.45 điểm.
   - Hai lựa chọn server đều là ensemble nhiều cây nên nặng hơn router; calibration xác suất chưa được đánh giá.

---

### 3.4 Các mô hình đã tuning và kết quả refit cuối trên 3 ngày Test

Quy trình: tìm siêu tham số bằng 6-fold expanding-day CV trên mẫu con 150,000 dòng của 14 ngày Train → chọn cấu hình/bộ đặc trưng trên 3 ngày Validation (16-10-07 → 16-10-09) → refit trên toàn bộ 17 ngày Train+Val (1,034,229 mẫu) → đánh giá một lần trên 3 ngày Test cuối. Nguồn: `reports/hyperparameter_tuning_final_test_results.csv`.

| Mô hình đã chọn (refit 17 ngày) | Test Accuracy | Macro F1 (27 nhãn) | Macro F1 (18 nhãn có mặt) | Balanced Acc | Weighted F1 | Kích thước |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest Full 15 (tuned) | 96.66% | 55.52% | 83.29% | 88.70% | 97.22% | 95.31 MB |
| Decision Tree Full 15 (tuned) | 96.87% | 55.61% | 83.41% | 85.19% | 97.12% | 0.73 MB |
| Decision Tree Top 8 (Edge, tuned) | 95.56% | 51.96% | 77.93% | 76.42% | 96.19% | 588.5 KiB |

Nhận xét trung thực:
- **Validation (3 ngày giữa, 165,478 mẫu):** cấu hình RF tuned đạt 96.08% Acc / 66.47% Macro F1 (27 nhãn); DT full 15 tuned đạt 95.63% / 64.06%; DT Top 8 đạt 94.97% / 62.06%. Trong bảng so sánh feature pruning cùng trên Validation: RF Full 15 đạt 96.26% / 66.16% so với Top 8 95.23% / 61.99%; Decision Tree Full 15 đạt 96.14% / 65.28% so với Top 8 94.97% / 62.06%. Như vậy Full 15 tốt hơn Top 8 trên Validation ở cả hai họ mô hình, đặc biệt rõ ở Macro F1.
- **Test (3 ngày cuối):** các cấu hình tuning (dùng `class_weight='balanced_subsample'` cho RF) tăng Balanced Accuracy cho RF (88.70% vs 87.58% của benchmark mặc định) nhưng Accuracy và Macro F1 lại thấp hơn benchmark mặc định (96.66% vs 97.36%; 55.52% vs 59.59%). Điều này cho thấy tham số chọn trên Validation 3 ngày chưa chắc tối ưu cho giai đoạn 3 ngày Test kế tiếp do phân bố lớp/thiết bị thay đổi theo thời gian (temporal drift). Báo cáo ghi nhận cả hai nhóm kết quả và không che giấu sự đánh đổi này.
- Không có bước nào dùng dữ liệu Test cho việc chọn mô hình hay siêu tham số.

---

### 3.5 Phân tích các lớp khó và lớp hiếm

F1 per-class lấy từ `reports/per_class_f1_new_split.csv`; chỉ hiển thị một số lớp đại diện (18 lớp có mặt trên test):

| Thiết bị | Support ở Test | DT benchmark F1 | RF benchmark F1 | XGBoost F1 | DT Top 8 Edge F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Amazon Echo` | 15,796 | 98.20% | 98.60% | 98.37% | 98.10% |
| `Dropcam` | 22,496 | 99.87% | 99.93% | 99.90% | 99.67% |
| `Belkin Wemo switch` | 2,521 | 82.20% | 83.44% | 82.69% | 82.71% |
| `Belkin wemo motion sensor` | 2,607 | 75.75% | 77.41% | 76.47% | 73.03% |
| `Samsung Galaxy Tab` | 3,694 | 81.08% | 84.86% | 82.14% | 74.71% |
| `Laptop` | 3,339 | 79.13% | 87.90% | 87.02% | 81.78% |
| `Android Phone` | 408 | 17.28% | 18.42% | 17.71% | 12.05% |
| `NEST Protect smoke alarm` | 8 | 57.14% | 85.71% | 80.00% | 0.00% |
| `Withings Smart scale` | 17 | 61.54% | 83.87% | 84.85% | 10.00% |

- **Nhóm đa số** (Dropcam, Smart Things, Amazon Echo, camera, Netatmo...) có F1 ~98–100% do mẫu phong phú và đặc trưng lưu lượng ổn định.
- **Nhóm dễ nhầm:** `Belkin Wemo switch` và `Belkin wemo motion sensor` (cùng hệ sinh thái Belkin/Wemo, protocol UPnP/SSDP và heartbeat tương tự); `Samsung Galaxy Tab`/`Laptop`/`Android Phone` (thiết bị đầu cuối đa dụng, hoạt động theo người dùng nên mẫu lưu lượng ít ổn định).
- **Nhóm cực hiếm:** `NEST Protect smoke alarm` (8 mẫu test) và `Withings Smart scale` (17 mẫu) có F1 chênh lệch lớn tuỳ mô hình; riêng Top 8 Edge bỏ sót gần như hoàn toàn hai lớp này (0.00% và 10.00%) do chỉ giữ 8 đặc trưng và cây nông hơn. Đây là đánh đổi thực tế của Edge Top 8.
- **9 lớp vắng mặt ở Test** (support 0): Blipcare, IPhone, MacBook, MacBook/Iphone, PIX-STAR Photo-frame, TP-Link Day Night Cloud camera, TP-Link Smart plug, Withings Smart Baby Monitor, iHome — đều bị chấm F1 = 0% trong Macro F1 27 nhãn.

---

### 3.6 Thí nghiệm mất cân bằng lớp & phân loại cấp Category

Nguồn: `reports/imbalance_experiment_results.csv`, `reports/imbalance_per_class_comparison.csv` (train 17 ngày 1,034,229 mẫu; test 3 ngày cuối 138,942 mẫu; 27 nhãn cố định).

| Thí nghiệm | Accuracy | Balanced Acc | Macro F1 (27 nhãn) | Weighted F1 | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Default) | 96.63% | 84.71% | 56.92% | 96.93% | 5.83s |
| Decision Tree (Balanced) | 94.68% | **87.40%** | 52.69% | 95.79% | 7.61s |
| Random Forest (Default) | 97.36% | 87.58% | 59.59% | 97.60% | 151.54s |
| Random Forest (Balanced) | 96.52% | **88.17%** | 55.79% | 97.05% | 233.90s |
| XGBoost (Default) | 97.03% | 87.34% | 59.11% | 97.34% | 255.11s |
| XGBoost (Balanced sample_weight) | 95.98% | **89.03%** | 55.17% | 96.72% | 223.53s |
| **Random Forest — Category (9 classes)** | **97.76%** | **95.81%** | **94.71%** | 97.80% | 163.32s |

- **Nhận xét cân bằng lớp:** `class_weight='balanced'` / `sample_weight` tăng Balanced Accuracy (+0.59 đến +2.69 điểm) và Macro Recall, nhưng giảm Macro F1 (DT 56.92→52.69; RF 59.59→55.79; XGB 59.11→55.17) do Precision giảm. F1 của `NEST Protect smoke alarm` sụt mạnh (RF 85.71%→5.38%; DT 57.14%→5.30%; XGB 80.00%→5.43%), `Belkin Wemo switch` giảm (RF 83.44%→78.66%). Vì vậy không chọn class-weight cho mô hình chính ở báo cáo này.
- **Phân loại 9 nhóm Category bằng Random Forest:** Accuracy 97.76%, Balanced Accuracy 95.81%, Macro F1 94.71%, Macro Precision 94.78%, Macro Recall 95.81% — cao hơn hẳn phân loại 27 thiết bị do bài toán thô hơn và ranh giới nhóm dễ tách hơn. (Ghi chú: XGBoost default trong lần chạy experiment_imbalance đạt 97.03% / 87.34% / 59.11%, chênh rất nhẹ so với benchmark 97.06% / 87.39% / 59.14% do khác cấu hình luồng `n_jobs`.)

---

### 3.7 Độ quan trọng và tập đặc trưng Top 8

Theo `reports/feature_importance_fit_23_24.csv` (RF fit trên 14 ngày Train), thứ hạng tầm quan trọng:
1. `size_max` (0.2247)
2. `size_mean` (0.1480)
3. `size_std` (0.1289)
4. `size_min` (0.1156)
5. `byte_rate` (0.0721)
6. `out_ratio` (0.0686)
7. `byte_count` (0.0653)
8. `tcp_ratio` (0.0352)
9. `has_http_https` (0.0351)
10. `udp_ratio` (0.0351)
11. `iat_approx` (0.0235)
12. `pkt_rate` (0.0183)
13. `pkt_count` (0.0178)
14. `has_dns` (0.0074)
15. `has_ntp` (0.0044)

Top 8 mới gồm `size_max`, `size_mean`, `size_std`, `size_min`, `byte_rate`, `out_ratio`, `byte_count`, `tcp_ratio` (khác artifact cũ khi có `tcp_ratio` thay cho `iat_approx`). Mức quan trọng mô tả đóng góp trong lần fit này, không chứng minh quan hệ nhân quả. `pkt_count`/`pkt_rate` và `byte_count`/`byte_rate` là các cặp tỷ lệ tuyến tính ($r=1$) do quy ước cửa sổ 10 giây.

---

## 4. Các Tệp Artifacts đã xuất ra

1. **Bảng dữ liệu kết quả:** [reports/benchmark_results.csv](reports/benchmark_results.csv)
2. **Biểu đồ so sánh mô hình:** `reports/figures/model_comparison.png`
3. **Biểu đồ Feature Importance:** `reports/figures/feature_importance.png`
4. **Biểu đồ Ma trận nhầm lẫn chuẩn hóa:** `reports/figures/confusion_matrix_best.png`
5. **Kết quả tuning/pruning:** `reports/hyperparameter_tuning_validation_results.csv`, `reports/feature_pruning_validation_results.csv`, `reports/hyperparameter_tuning_final_test_results.csv`
6. **Bảng bổ sung 27 vs 18 nhãn:** `reports/model_metrics_27_vs_18_classes.csv`, `reports/per_class_f1_new_split.csv`
7. **Mô hình tốt nhất benchmark (RF):** `models/best_model.joblib` (324 MB)
