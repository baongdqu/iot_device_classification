# BÁO CÁO RÀ SOÁT TOÀN DIỆN VÀ HOÀN THIỆN ĐỒ ÁN
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Cập nhật rà soát:** 19/12/2026 (sau khi chạy lại toàn bộ theo kế hoạch 20 ngày: Train 14 / Validation 3 / Test 3)

---

> Toàn bộ CSV trong `reports/` tính Macro F1 trên **27 nhãn cố định** từ `dataset_metadata.json` (9 nhãn vắng mặt ở 3 ngày Test nhận F1 = 0%). Báo cáo song song Macro F1 trên **18 nhãn có mặt** ở `reports/model_metrics_27_vs_18_classes.csv`. Quy ước chi tiết: `reports/MACRO_F1_27_CLASS_NOTE.md`.

## 1. Tóm tắt Kết quả Rà soát (Executive Summary)

Đồ án thực hiện **Đề tài số #18** (*IoT Device Identification from Network Traffic*) trong danh mục gợi ý (`course/NT120_Suggested_Project_Topics.pdf`); nhóm xác nhận giảng viên đã duyệt riêng đề tài này:
- **Tính khả thi thực tế:** Nhận diện thiết bị dựa trên đặc trưng gói tin, không đọc payload nên giảm thu thập nội dung và vẫn có thể dùng với lưu lượng mã hóa (TLS/HTTPS). Metadata lưu lượng vẫn có thể tiết lộ một phần hành vi.
- **Đánh giá theo thời gian (Time-based Split 20 ngày):**
  - Train 14 ngày (16-09-23 → 16-10-06): **868,751 mẫu** (11,837,263 gói tin thô).
  - Validation 3 ngày (16-10-07 → 16-10-09): **165,478 mẫu** sau lọc (2,146,963 gói tin thô).
  - Train + Validation 17 ngày: **1,034,229 mẫu** (13,984,226 gói tin thô) dùng fit scaler/encoders và refit mô hình cuối.
  - Test 3 ngày cuối (16-10-10 → 16-10-12): **138,942 mẫu** (7,076,828 gói tin thô), hoàn toàn không tham gia fit/tuning.
- **Không gian nhãn:** **27 nhãn thiết bị**, **9 nhóm Category**. Tập Test 3 ngày chỉ có **18/27 nhãn** xuất hiện; 9 nhãn vắng mặt: `Blipcare Blood Pressure meter`, `IPhone`, `MacBook`, `MacBook/Iphone`, `PIX-STAR Photo-frame`, `TP-Link Day Night Cloud camera`, `TP-Link Smart plug`, `Withings Smart Baby Monitor`, `iHome`.
- **Benchmark 7 mô hình (test 3 ngày cuối):** Random Forest dẫn đầu với **97.36% Acc / 59.59% Macro F1 (27 nhãn) / 89.39% (18 nhãn có mặt) / 87.58% Balanced Acc**; XGBoost **97.06% / 59.14% / 88.71% / 87.39%**; Decision Tree **96.63% / 56.92% / 85.38% / 84.71%**; MLP **96.29% / 55.00% / 82.49% / 83.65%**; KNN (fit 100k mẫu con) **95.26% / 51.58% / 77.38% / 75.76%**; Logistic Regression **77.85% / 37.73% / 56.59% / 54.87%**; Dummy **16.19% / 1.03% / 1.55% / 5.56%**.
- **Chiến lược triển khai kép (Dual-Deployment Strategy):**
  - **Decision Tree Top 8 (Edge candidate):** artifact **588.5 KiB**, 8 đặc trưng (`size_max`, `size_mean`, `size_std`, `size_min`, `byte_rate`, `out_ratio`, `byte_count`, `tcp_ratio`), test 3 ngày cuối **95.56% Acc / 51.96% Macro F1 (27) / 77.93% (18) / 76.42% Balanced Acc**. Latency artifact mới chưa được đo lại trên CPU host hoặc router đích.
  - **Server:** Random Forest benchmark (324 MB) đạt điểm cao nhất; XGBoost (7.36 MB) gần tương đương và nhỏ hơn ~44 lần. Cấu hình tuned refit 17 ngày: RF 96.66% / 55.52% (27) / 83.29% (18); DT Full 15 96.87% / 55.61% / 83.41%; DT Top 8 95.56% / 51.96% / 77.93%.
- **Thực nghiệm mất cân bằng lớp:** class weighting tăng Balanced Accuracy nhưng giảm Macro F1 trên split mới → không dùng làm cấu hình chính. Phân loại 9 nhóm Category bằng RF đạt **97.76% Acc / 94.71% Macro F1 / 95.81% Balanced Acc**.
- **Ứng dụng demo:** Web Dashboard **IoT Sentinel Guard** (Flask + Chart.js) đã khởi động lại với model/label/metadata mới; kiểm tra `/`, `/api/models`, `/api/simulate` cho cả 4 chế độ đều trả về thành công. Dashboard mô phỏng trên `test.csv` (3 ngày cuối), chưa nhận lưu lượng trực tiếp; cảnh báo confidence thấp chưa phải phát hiện open-set.

---

## 2. Bảng Đối chiếu 13 Mục Tiêu chuẩn theo Đề cương NT120

| STT | Mục trong Đề cương | Trạng thái kỹ thuật | Vị trí lưu trữ & Đánh giá |
| :---: | :--- | :---: | :--- |
| **1** | **Giới thiệu & Phát biểu bài toán** | ✅ Hoàn thiện | `GIAI_DOAN_1...md`, `course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb` |
| **2** | **Khảo sát giải pháp liên quan** | ✅ Hoàn thiện | Phân tích ưu/nhược điểm giữa DPI (kiểm tra payload) và Traffic Fingerprinting |
| **3** | **Thiết lập môi trường & Nạp dữ liệu** | ✅ Hoàn thiện | `requirements.txt`, 20 CSV tracked Git LFS, `dataset/List_Of_Devices.txt` |
| **4** | **Tiền xử lý & Trích xuất đặc trưng** | ✅ Hoàn thiện | `preprocess.py`: Cửa sổ 10s, 15 đặc trưng mạng, Time-based Split 14/3/3 trên 20 ngày |
| **5** | **Phương pháp tiếp cận** | ✅ Hoàn thiện | 2 Baselines (Dummy + Logistic Regression) và 5 mô hình ML đại diện |
| **6** | **Thực nghiệm & Đánh giá kết quả** | ✅ Hoàn thiện | `evaluate_all.py`: 7 mô hình, đầy đủ chỉ số Acc/BalAcc/Macro/Weighted/Latency |
| **7** | **Phân tích và Thảo luận** | ✅ Hoàn thiện | `GIAI_DOAN_2...md`, `DANH_GIA_CHAT_LUONG_MO_HINH.md`: Confusion Matrix, Feature Importance, Trade-off, 27 vs 18 nhãn |
| **8** | **Kết luận & Hướng phát triển** | ✅ Hoàn thiện | `GIAI_DOAN_3...md`: Traffic Padding, QUIC/HTTP3, Open-set, Dual-Deployment |
| **9** | **Đóng góp của thành viên** | ✅ Hoàn thiện | Giảng viên xác nhận nhóm gồm 2 thành viên; rubric cho phép mỗi người ghi 100% |
| **10**| **Tài liệu tham khảo** | ✅ Hoàn thiện | Bài báo gốc UNSW (IEEE TMC 2019), scikit-learn, XGBoost |
| **11**| **Phụ lục: Ứng dụng thực tế** | ✅ Hoàn thiện | `application/` (Flask API + Dark Mode Dashboard + Chart.js), đã test 4 model modes sau cập nhật |
| **12**| **Checklist tự đánh giá trước nộp** | ✅ Hoàn thiện | Đã chạy lại preprocess → tune_and_prune → evaluate_all → experiment_imbalance; cập nhật README, báo cáo, slide, notebook |
| **13**| **Chuẩn bị Thuyết trình trước lớp** | ✅ Hoàn thiện | `slides/index.html` 12 slides đã cập nhật số liệu split 20 ngày |

---

## 3. Tóm tắt các nguồn kết quả chính

1. `reports/benchmark_results.csv` — 7 mô hình trên 138,942 mẫu test 3 ngày cuối.
2. `reports/hyperparameter_tuning_validation_results.csv` — cấu hình RF/DT tốt nhất đánh giá trên 3 ngày Validation.
3. `reports/feature_pruning_validation_results.csv` — so sánh Full 15 / Top 8 / Top 5 trên Validation (DT Top 8: 94.97% Acc / 62.06% Macro F1; RF Top 8: 95.23% / 61.99%).
4. `reports/hyperparameter_tuning_final_test_results.csv` — refit 17 ngày, test 3 ngày cuối.
5. `reports/imbalance_experiment_results.csv`, `reports/imbalance_per_class_comparison.csv` — class weighting và Category 9 nhóm.
6. `reports/model_metrics_27_vs_18_classes.csv`, `reports/per_class_f1_new_split.csv` — báo cáo bổ sung 27 nhãn vs 18 nhãn có mặt.
7. `models/edge_model_metadata.json` — metadata artifact Top 8 (588.5 KiB, đã bỏ cpu_benchmark cũ vì artifact đã thay đổi).

## 4. Các điểm cần lưu ý khi bảo vệ

1. **Giải thích Macro F1 thấp (~52–60%) so với Accuracy (~95–97%):** Do 9/27 nhãn vắng mặt ở 3 ngày test (F1=0% theo quy ước) → khi tính trên 18 nhãn có mặt, RF đạt 89.39%, XGB 88.71%, DT 85.38%, Top 8 Edge 77.93%.
2. **Giải thích cấu hình tuned thấp hơn benchmark mặc định ở test:** Chọn cấu hình trên Validation 3 ngày, sau đó gặp phân bố khác ở Test 3 ngày (temporal drift). RF tuned tăng Balanced Acc (88.70% vs 87.58%) nhưng giảm Acc/Macro F1. Báo cáo trung thực cả hai.
3. **Giới hạn KNN và hội tụ:** KNN fit trên 100,000 mẫu con; Logistic Regression không hội tụ ở `max_iter=300`; MLP chạm `max_iter=40`.
4. **Edge Top 8:** nhẹ (588.5 KiB, 8 đặc trưng) nhưng đánh đổi độ chính xác; bỏ sót gần như hoàn toàn NEST (F1 0.00%) và Withings Smart scale (10.00%). Chưa đo latency/RAM trên CPU host cho artifact mới hoặc router đích.
5. **Dashboard:** `http://127.0.0.1:5000` đang phục vụ bản mới; confidence thấp chỉ là cảnh báo trên 27 lớp đã biết, không phải open-set detection.
