# ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH MACHINE LEARNING & BỘ CÂU HỎI PHẢN BIỆN CHUYÊN SÂU
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Sinh viên thực hiện:** Nguyễn Duy Quốc Bảo (23520119) & Nguyễn Thái Hùng (24520613)

---

> Các kết quả tổng thể dưới đây lấy từ CSV hiện tại và dùng **27 nhãn cố định** theo metadata của split 20 ngày (Train 14 ngày / Validation 3 ngày / Test 3 ngày cuối). Báo cáo song song Macro F1 trên **18 nhãn có mặt** ở tập test vì 9 nhãn vắng mặt ở test được chấm F1 = 0% theo quy ước 27 nhãn. Tập Test 3 ngày (16-10-10 → 16-10-12) hoàn toàn không tham gia fit/tuning.

## 📌 1. Tổng quan: Mô hình đã đạt chất lượng như thế nào?

1. **Đánh giá theo thời gian quy mô lớn:** Train 14 ngày (868,751 mẫu) — Validation 3 ngày (165,478 mẫu) — Test 3 ngày cuối (138,942 mẫu); refit cuối trên 17 ngày Train+Val (1,034,229 mẫu). Benchmark 7 mô hình trên test cuối ghi nhận Random Forest đạt **97.36% Accuracy / 59.59% Macro F1 (27 nhãn) / 89.39% (18 nhãn có mặt) / 87.58% Balanced Acc**; XGBoost **97.06% / 59.14% / 88.71% / 87.39%**; Decision Tree **96.63% / 56.92% / 85.38% / 84.71%**.
2. **Phương pháp luận vững chắc:** Triển khai **Time-based Split 20 ngày** thay vì Random Split, tách riêng 3 ngày Validation cho tuning/pruning và giữ 3 ngày Test cuối làm hold-out độc lập.
3. **Chiến lược triển khai kép (Dual-Deployment Strategy):**
   - **Edge candidate (Decision Tree Top 8):** artifact **588.5 KiB**, 8 đặc trưng, test cuối đạt **95.56% Accuracy / 51.96% Macro F1 (27 nhãn) / 77.93% (18 nhãn có mặt) / 76.42% Balanced Acc**. Latency của artifact này chưa được đo lại trên CPU host hoặc router.
   - **Server benchmark:** Random Forest có điểm cao nhất (Acc 97.36%, Macro F1 59.59%, 324 MB); XGBoost nhỏ hơn nhiều (7.4 MB) với điểm gần tương đương (97.06% / 59.14%). Bản RF tuned (refit 17 ngày) đạt 96.66% / 55.52% (27) / 83.29% (18) và Balanced Acc 88.70%.
4. **Hệ thống đánh giá toàn diện:** 2 mô hình cơ sở (Floor + Linear) và 5 mô hình ML đại diện; báo cáo cả Accuracy, Balanced Accuracy, Macro Precision/Recall/F1, Weighted F1, per-class F1, thời gian train và latency CPU host.

---

## ⚠️ 2. Năm Điểm Hạn Chế Kỹ Thuật Thực Tế

### 2.1 Mất cân bằng dữ liệu cực đoan giữa các lớp (Extreme Class Imbalance)
Dữ liệu phản ánh hành vi tự nhiên: thiết bị truyền liên tục 24/7 (Dropcam, Smart Things, Amazon Echo) có hàng chục nghìn mẫu, trong khi thiết bị sự kiện/ít hoạt động có rất ít mẫu (`Withings Smart scale` 123 mẫu ở 17 ngày; `NEST Protect smoke alarm` 77 mẫu; `IPhone` 55 mẫu; `Blipcare` 8 mẫu).

**F1 per-class trên test 3 ngày (nguồn `reports/per_class_f1_new_split.csv`):**

| Thiết bị | Test Support | DT benchmark F1 | RF benchmark F1 | XGBoost F1 | DT Top 8 Edge F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Belkin Wemo switch` | 2,521 | 82.20% | 83.44% | 82.69% | 82.71% |
| `Belkin wemo motion sensor` | 2,607 | 75.75% | 77.41% | 76.47% | 73.03% |
| `Samsung Galaxy Tab` | 3,694 | 81.08% | 84.86% | 82.14% | 74.71% |
| `Laptop` | 3,339 | 79.13% | 87.90% | 87.02% | 81.78% |
| `Android Phone` | 408 | 17.28% | 18.42% | 17.71% | 12.05% |
| `NEST Protect smoke alarm` | 8 | 57.14% | 85.71% | 80.00% | 0.00% |
| `Withings Smart scale` | 17 | 61.54% | 83.87% | 84.85% | 10.00% |

> 📌 Accuracy bị chi phối bởi nhóm đa số (Dropcam, Smart Things, Amazon Echo, các camera đều đạt F1 ~98–100%); Macro F1 tính trọng số ngang nhau cho cả các lớp hiếm, vì vậy thấp hơn nhiều. Riêng Edge Top 8 bỏ sót gần hoàn toàn `NEST Protect smoke alarm` (F1 0.00%) và `Withings Smart scale` (F1 10.00%) — giới hạn thực tế khi chỉ giữ 8 đặc trưng.
>
> **Thí nghiệm cân bằng lớp (`reports/imbalance_experiment_results.csv`):** `class_weight='balanced'` / `sample_weight` tăng Balanced Accuracy (DT 84.71%→87.40%; RF 87.58%→88.17%; XGB 87.34%→89.03%) nhưng lại giảm Macro F1 (DT 56.92%→52.69%; RF 59.59%→55.79%; XGB 59.11%→55.17%) do Precision sụt. F1 `NEST Protect smoke alarm` ở RF giảm từ 85.71% xuống 5.38%. Vì vậy không dùng class-weight làm mặc định. **Phân loại 9 nhóm Category bằng RF đạt 97.76% Accuracy / 94.71% Macro F1 / 95.81% Balanced Accuracy** — bài toán thô hơn nên dễ hơn hẳn.

---

### 2.2 Trôi dạt dữ liệu theo thời gian & 9/27 lớp vắng mặt ở Test (Temporal Shift & Missing Classes)
- Metadata của Train+Val (17 ngày) có **27 lớp thiết bị**; nhưng trong 3 ngày test cuối (16-10-10 → 16-10-12) chỉ có **18/27 lớp** xuất hiện. **9 lớp vắng mặt** (support = 0):
  - `Withings Smart Baby Monitor` (125,895 mẫu ở Train+Val — chiếm ~12.17%!), `TP-Link Day Night Cloud camera` (20,260), `iHome` (11,210), `TP-Link Smart plug` (7,111), `MacBook` (4,021), `PIX-STAR Photo-frame` (5,867), `IPhone` (55), `Blipcare Blood Pressure meter` (8), `MacBook/Iphone` (129).
- **Hệ quả toán học:** Trong Macro F1 27 nhãn, 9 lớp có 0 mẫu test vẫn được tính vào trung bình với F1 = 0%, kéo Macro F1 xuống. Ví dụ RF đạt 89.39% Macro F1 trên 18 nhãn có mặt, nhưng chỉ 59.59% trên 27 nhãn (xấp xỉ 89.39% × 18/27).
- **Hệ quả hiện tượng drift:** Ngay cả lớp lớn `Withings Smart Baby Monitor` (12% train) cũng không xuất hiện trong 3 ngày test; các mô hình vẫn có thể dự đoán nhầm sang lớp này. Điều này phản ánh bản chất dữ liệu Smart Home theo thời gian (thiết bị mang đi/offline/đổi lịch), không phải lỗi code. Vì vậy nhóm báo cáo cả 27 nhãn và 18 nhãn có mặt, không che giấu sự sụt giảm.

---

### 2.3 Đa cộng tuyến hoàn hảo giữa các đặc trưng (Multicollinearity $r = 1.0$)
Trong cửa sổ 10 giây:
$$\text{pkt\_rate} = \frac{\text{pkt\_count}}{10} \implies r(\text{pkt\_count}, \text{pkt\_rate}) = 1.000$$
$$\text{byte\_rate} = \frac{\text{byte\_count}}{10} \implies r(\text{byte\_count}, \text{byte\_rate}) = 1.000$$

Top 8 mới của artifact Edge: `size_max`, `size_mean`, `size_std`, `size_min`, `byte_rate`, `out_ratio`, `byte_count`, `tcp_ratio` — vẫn chứa cả `byte_count` và `byte_rate` (tỷ lệ tuyến tính). Điều này không gây rò rỉ nhãn nhưng tạo đặc trưng dư thừa; có thể thay một trong hai bằng đặc trưng độc lập như `iat_approx` và đánh giá lại trên Validation.

---

### 2.4 Sự nhầm lẫn giữa các thiết bị cùng hệ sinh thái (Ecosystem Confusion)
Qua ma trận nhầm lẫn & F1 per-class, các cặp dễ nhầm:
- `Belkin Wemo switch` (RF F1 83.44%) ↔ `Belkin wemo motion sensor` (RF F1 77.41%): cùng hãng Belkin/Wemo, dùng chung giao thức UPnP/SSDP (UDP 1900) và heartbeat keep-alive tương tự nhau.
- `Samsung Galaxy Tab` (RF F1 84.86%), `Laptop` (87.90%), `Android Phone` (18.42%): thiết bị đầu cuối đa dụng, hoạt động theo người dùng, lưu lượng biến động mạnh giữa các ngày, đặc biệt `Android Phone` chỉ 408 mẫu test.

Với đặc trưng thống kê 10 giây, ranh giới giữa các thiết bị cùng hãng hoặc cùng nhóm hành vi là thách thức thực sự nếu không có đặc trưng chuỗi thời gian dài hơn.

---

### 2.5 Confidence không đồng nghĩa với phát hiện thiết bị lạ
Dashboard hiện đánh dấu các mẫu có xác suất lớp dự đoán cao nhất thấp hơn ngưỡng 60%. Đây là cảnh báo confidence thấp trên các lớp đã biết, không phải bộ phát hiện thiết bị ngoài 27 lớp đã biết (open-set). Chưa có đánh giá hiệu chuẩn xác suất hoặc open-set trên artifact Top 8 hiện tại.

---

### 2.6 Giới hạn của benchmark hiện tại
- **KNN** fit trên 100,000 mẫu con (do tập train >1 triệu mẫu) nên không so sánh hoàn toàn cùng phạm vi dữ liệu với 6 mô hình còn lại.
- **Logistic Regression** không hội tụ sau `max_iter=300`; **MLP** chạm `max_iter=40` — điểm có thể còn thay đổi nếu nới giới hạn.
- **Tuned models** tổng thể thấp hơn benchmark mặc định trên test cuối (RF tuned 96.66% vs 97.36% Acc) do chọn cấu hình trên 3 ngày Validation rồi gặp phân bố khác ở 3 ngày Test; đây là temporal drift thực tế.

---

## ⚖️ 3. Bảng So sánh Đánh đổi Kỹ thuật (Engineering Trade-off Matrix)

| Mô hình / lần chạy | Đặc trưng | Accuracy test (3 ngày) | Macro F1 (27 nhãn) | Macro F1 (18 nhãn có mặt) | Dung lượng | Độ trễ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree Full 15, benchmark | 15 | 96.63% | 56.92% | 85.38% | 1.01 MB | 0.49 µs/mẫu CPU host |
| Decision Tree Top 8 Edge (tuned, refit 17 ngày) | 8 | 95.56% | 51.96% | 77.93% | 588.5 KiB | Chưa đo lại |
| Random Forest benchmark | 15 | 97.36% | 59.59% | 89.39% | 324 MB | 43.04 µs/mẫu CPU host |
| Random Forest tuned (refit 17 ngày) | 15 | 96.66% | 55.52% | 83.29% | 95.31 MB | Chưa đo riêng |
| XGBoost benchmark | 15 | 97.06% | 59.14% | 88.71% | 7.36 MB | 99.04 µs/mẫu CPU host |

Latency là phép đo theo lô trên CPU host; không suy rộng sang router. Latency Top 8 hiện tại chưa được đo lại. Dashboard hiển thị thời gian suy diễn của phiên mô phỏng, không phải benchmark phần cứng triển khai.

## 🎤 4. Kịch bản Trả lời Phản biện trước Hội đồng Giảng viên

### ❓ Câu 1: "Vì sao Accuracy ~97% nhưng Macro F1 chỉ ~55–60%?"
> **Trả lời:** *"Thưa Thầy/Cô, có hai nguyên nhân được lượng hóa rõ:
> 1. Tập test 3 ngày cuối chỉ có 18/27 thiết bị xuất hiện; 9 thiết bị vắng mặt (kể cả Withings Smart Baby Monitor chiếm 12% mẫu train) bị tính F1 = 0% theo quy ước 27 nhãn. Nếu tính Macro F1 trên 18 nhãn thực sự có mặt, Random Forest đạt 89.39% và XGBoost 88.71%.
> 2. Ngay trong 18 lớp có mặt, các lớp hiếm như Android Phone (408 mẫu, F1 18.42%), NEST Protect smoke alarm (8 mẫu), Withings Smart scale (17 mẫu) có F1 thấp hơn hẳn nhóm đa số đạt 98–100%.
> Nhóm báo cáo song song cả hai chuẩn trong `reports/model_metrics_27_vs_18_classes.csv` và per-class F1."*

---

### ❓ Câu 2: "Tại sao dùng Time-based Split 14/3/3 thay vì chia ngẫu nhiên?"
> **Trả lời:** *"Chia ngẫu nhiên các cửa sổ 10 giây gần nhau gây rò rỉ thông tin thời gian (temporal leakage) và cho điểm cao giả tạo. Nhóm fit scaler/encoders trên 17 ngày Train+Val, tìm siêu tham số và chọn bộ đặc trưng trên 3 ngày Validation (16-10-07 → 16-10-09), sau đó refit và đánh giá một lần trên 3 ngày Test cuối (16-10-10 → 16-10-12). Không có bước nào dùng Test để chọn mô hình. Hạn chế còn lại là Validation cùng nằm trong dữ liệu fit scaler nên chưa độc lập hoàn toàn ở bước chuẩn hóa — nhóm ghi rõ trong báo cáo."*

---

### ❓ Câu 3: "Vì sao các mô hình tuned lại kém hơn benchmark mặc định trên test?"
> **Trả lời:** *"Thưa Thầy/Cô, đây là biểu hiện của temporal drift. Cấu hình RF tuned có `class_weight='balanced_subsample'` nên Balanced Accuracy tăng (88.70% so với 87.58%) nhưng Accuracy và Macro F1 giảm (96.66% / 55.52% so với 97.36% / 59.59%) khi phân bố lớp ở 3 ngày Test khác 3 ngày Validation. Nhóm không chỉnh tham số theo Test mà báo cáo trung thực cả hai bảng. Đây cũng là lý do thực tế cần retrain định kỳ trên cửa sổ trượt."*

---

### ❓ Câu 4: "Hệ thống có phát hiện được thiết bị lạ (Rogue / Unknown Device) không?"
> **Trả lời:** *"Chưa. Dashboard đánh dấu các dự đoán có confidence <60%, nhưng đây chỉ là cảnh báo trên 27 lớp đã biết, chưa được đánh giá với thiết bị ngoài tập huấn luyện hay hiệu chuẩn xác suất. Muốn phát hiện thiết bị lạ cần bổ sung mô hình open-set/out-of-distribution hoặc cơ chế từ chối dự đoán khi confidence thấp."*

---

### ❓ Câu 5: "Nếu triển khai trên Router gia đình, nhóm chọn mô hình nào?"
> **Trả lời:** *"Artifact Edge hiện tại là Decision Tree Top 8 (588.5 KiB, 8 đặc trưng), test đạt 95.56% Accuracy / 77.93% Macro F1 trên 18 nhãn có mặt. Đánh đổi là giảm ~3.5 điểm Macro F1 (18 nhãn) so với Decision Tree Full 15 (1.01 MB) và bỏ sót gần như hoàn toàn hai lớp hiếm NEST/Withings scale. Nếu router đủ bộ nhớ, Decision Tree Full 15 cân bằng hơn. Với máy chủ tập trung, Random Forest hoặc XGBoost cho kết quả tốt hơn hẳn. Latency/RAM thực trên router của cả hai chưa được đo."*

## 🚀 5. Đề xuất Hướng Phát triển trong Tương lai

1. **Khắc phục Class Imbalance:** Áp dụng kỹ thuật sinh mẫu chuyên dụng cho dữ liệu chuỗi thời gian (SMOTE thích nghi thời gian hoặc generative model) trên các thiết bị ít gói tin như `Android Phone`, `Withings Smart scale`, `NEST Protect smoke alarm`; kết hợp cost-sensitive learning cẩn thận hơn với validation.
2. **Kiểm chứng trên phần cứng Edge:** Đo latency, RAM và CPU của artifact Top 8 (588.5 KiB) trên router mục tiêu; benchmark riêng từng artifact.
3. **Phân loại Phân cấp (Hierarchical Classification):**
   - *Tầng 1:* Phân loại vào 9 nhóm chức năng (Camera, Smart Plug/Switch, Audio/Media, Health/Wellness, Sensor/Alarm, Hub, Printer, Smart Light, Non-IoT).
   - *Tầng 2:* Phân loại thiết bị cụ thể trong từng nhóm.
4. **Open-set / Unknown Device Detection:** Nghiên cứu ngưỡng confidence có hiệu chuẩn, energy score hoặc mô hình phân loại mở.
5. **Đối phó Tấn công Giả mạo (Adversarial Robustness):** Nghiên cứu chống chèn gói rác (Traffic Padding / Dummy Packet Injection) và hỗ trợ lưu lượng mã hóa thế hệ mới (QUIC/HTTP3).
