# KẾ HOẠCH GIAI ĐOẠN 3: TỐI ƯU HÓA, XÂY DỰNG ỨNG DỤNG & HOÀN THIỆN BÁO CÁO
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Trạng thái:** Kế hoạch tiếp nối sau khi hoàn thành Giai đoạn 2 (Model Training & Evaluation).

---

## 1. Mục tiêu cốt lõi của Giai đoạn 3

Giai đoạn 3 là giai đoạn **đưa mô hình vào thực tế** và **hoàn thiện sản phẩm đồ án** để đạt điểm xuất sắc:
1. **Tối ưu hóa mô hình:** Tinh chỉnh siêu tham số (Hyperparameter Tuning) và rút gọn đặc trưng (Feature Selection) để mô hình có thể chạy được trên thiết bị phần cứng hạn chế (Router Gateway / Raspberry Pi).
2. **Xây dựng ứng dụng thực tế (Application Demo):** Xây dựng một Dashboard kiểm kê và giám sát thiết bị IoT tự động trong thư mục `application/`.
3. **Phân tích An toàn thông tin & Thảo luận:** Trả lời các câu hỏi về ứng dụng thực tế, độ trễ và khả năng chống chịu trước các kỹ thuật ẩn danh lưu lượng.
4. **Hoàn thiện tài liệu đồ án:** Điền toàn bộ nội dung khoa học vào notebook [course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb](course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb) và chuẩn bị slide thuyết trình.

---

## 2. Bốn Nhiệm vụ Trọng tâm trong Giai đoạn 3

### Nhiệm vụ 3.1: Tinh chỉnh Siêu tham số & Rút gọn Đặc trưng (Optimization & Pruning)
1. **Hyperparameter Tuning:**
   - `RandomizedSearchCV` với `ForwardDaySplit` (6 fold mở rộng theo ngày, không train trên ngày tương lai) trên mẫu con 150,000 dòng của 14 ngày Train (16-09-23 → 16-10-06) cho Random Forest và Decision Tree.
   - Chọn cấu hình tốt nhất trên **3 ngày Validation** (16-10-07 → 16-10-09; 165,478 mẫu): RF tuned đạt 96.08% Acc / 66.47% Macro F1 (27 nhãn); DT tuned đạt 95.63% / 64.06%.
2. **Feature Selection (Tìm tập đặc trưng tối thiểu):**
   - Từ 15 đặc trưng ban đầu, xếp hạng tầm quan trọng bằng RF trên 14 ngày Train và so sánh **Full 15 / Top 8 / Top 5** trên Validation.
   - Top 8 mới: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_rate`, `out_ratio`, `byte_count`, `tcp_ratio`.
   - Kết quả Validation: DT Top 8 đạt 94.97% Acc / 62.06% Macro F1 so với Full 15 là 96.14% / 65.28%; Top 5 DT tụt còn 93.84% / 57.84%.
   - *Ý nghĩa thực tiễn:* Router chỉ cần 8 phép thống kê thay cho 15, artifact 588.5 KiB; đánh đổi là giảm độ chính xác, rõ nhất ở các lớp hiếm.

---

### Nhiệm vụ 3.2: Xây dựng Ứng dụng Demo thực tế trong thư mục `application/`
*(Đáp ứng trực tiếp yêu cầu của Đề tài 18: "Discuss how this kind of model could support automatic device inventory on a managed network.")*

Xây dựng ứng dụng **IoT Smart Inventory & Traffic Monitor Dashboard** (bằng Streamlit hoặc Flask Web App):
- **Tính năng 1 — Automatic Device Inventory (Tự động lập danh mục):**
  - Người dùng tải lên file lưu lượng mạng (CSV hoặc luồng gói tin mô phỏng).
  - Hệ thống gom cửa sổ thời gian, tự động quét và hiển thị bảng danh sách các thiết bị IoT đang kết nối trong mạng (Tên thiết bị, Địa chỉ MAC, Danh mục thiết bị, Mức độ tin cậy/Confidence score).
- **Tính năng 2 — Cảnh báo confidence thấp trên mẫu test:**
  - Mẫu test có confidence dưới ngưỡng được đánh dấu để xem xét. Đây không phải open-set detection; cần thêm dữ liệu thiết bị ngoài tập nhãn và đánh giá riêng trước khi gọi là phát hiện thiết bị lạ.
- **Tính năng 3 — Live Traffic Analytics:**
  - Trực quan hóa tỷ lệ phần trăm băng thông của từng thiết bị trong mạng qua biểu đồ tròn (Pie chart) và biểu đồ cột (Bar chart).

---

### Nhiệm vụ 3.3: Phân tích An toàn Thông tin & Thảo luận (Discussion & Security Analysis)
*(Phục vụ mục 7 & 8 của đồ án)*
1. **Phân tích ca lỗi (Error Case Analysis):**
   - Đào sâu các mẫu dự đoán sai: Tại sao một số loại Camera bị nhầm sang Baby Monitor? Tại sao cảm biến môi trường đôi khi bị nhầm sang thiết bị báo cháy?
2. **Khía cạnh An toàn mạng & Quyền riêng tư:**
   - Mô hình không đọc payload nên giảm việc thu thập nội dung liên lạc; metadata lưu lượng vẫn có thể tiết lộ một số thông tin về hành vi và loại thiết bị.
   - Bàn luận về nguy cơ tấn công đánh lừa mô hình (*Adversarial Traffic Padding*): Kẻ tấn công có thể chèn các gói tin rác (dummy packets) để giả mạo hành vi của một thiết bị khác nhằm qua mặt hệ thống kiểm kê.

---

### Nhiệm vụ 3.4: Hoàn thiện Báo cáo Đồ án & Chuẩn bị Thuyết trình
1. **Hoàn thiện Notebook báo cáo [course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb](course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb):**
   - Điền đầy đủ từ mục 1 đến mục 13 theo đúng quy chuẩn trường UIT.
   - Đảm bảo notebook chạy từ đầu đến cuối qua `Restart & Run All` mà không có lỗi.
2. **Đối chiếu Checklist tự đánh giá (Mục 12 của đề cương):**
   - [x] Có baseline rõ ràng (DummyClassifier + Logistic Regression).
   - [x] Có test theo thời gian riêng (Time-based Split 20 ngày: Train 14 / Validation 3 / Test 3); lưu ý scaler fit trên 17 ngày Train+Val nên Validation chưa độc lập hoàn toàn ở bước chuẩn hóa.
   - [x] Đánh giá đa chiều với F1-score, Balanced Accuracy, per-class F1 và Confusion Matrix.
   - [x] Cố định random seed (`RANDOM_STATE = 42`).
   - [x] So sánh Full 15 / Top 8 / Top 5 trên Validation 3 ngày (`reports/feature_pruning_validation_results.csv`).
   - [x] Chốt artifact Edge Top 8 (588.5 KiB) và đánh giá refit 17 ngày trên 3 ngày Test cuối (`reports/hyperparameter_tuning_final_test_results.csv`).
3. **Chuẩn bị Dàn ý Slide Thuyết trình (Mục 13 của đề cương):**
   - Bố cục 10-12 slides chuẩn cho buổi báo cáo đồ án trước giảng viên.

---

## 3. Tổng kết Lộ trình Toàn bộ 3 Giai đoạn của Đồ án

| Giai đoạn | Trọng tâm | Trạng thái | Sản phẩm chính |
| :---: | :--- | :---: | :--- |
| **Giai đoạn 1** | **Xác định bài toán & Tiền xử lý dữ liệu** | ✅ **ĐÃ XONG** | `preprocess.py`, `train.csv` (1,034,229 dòng, 17 ngày), `train_14days.csv` (868,751 dòng), `test.csv` (138,942 dòng, 3 ngày cuối), `scaler.joblib`, 27 lớp thiết bị / 9 category. |
| **Giai đoạn 2** | **Huấn luyện, Đánh giá & So sánh mô hình** | ✅ **ĐÃ XONG** | `evaluate_all.py`, 2 Baselines + 5 ML Models (KNN fit 100k mẫu con), Benchmark table, Confusion Matrix, Feature Importance. |
| **Giai đoạn 3** | **Tối ưu hóa, Ứng dụng Demo & Báo cáo** | ✅ **ĐÃ XONG** | Tuning + rút gọn Top 8 trên Validation, refit 17 ngày và test 3 ngày cuối; Dashboard Flask cập nhật 4 mô hình; tài liệu/slide/notebook đã đồng bộ số liệu mới. |
