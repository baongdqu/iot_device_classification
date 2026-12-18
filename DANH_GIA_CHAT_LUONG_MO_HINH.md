# ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH MACHINE LEARNING & BỘ CÂU HỎI PHẢN BIỆN CHUYÊN SÂU
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Sinh viên thực hiện:** Nguyễn Duy Quốc Bảo (23520119) & Nguyễn Thái Hùng (24520613)  
**Ngày thực hiện:** 15/10/2026  

---

> Các kết quả tổng thể dưới đây lấy từ CSV hiện tại và dùng 21 nhãn cố định theo metadata. Ngày test 26 được giữ riêng; scaler đã fit trên ngày 23–25 nên validation ngày 25 chưa hoàn toàn độc lập ở bước tiền xử lý.

## 📌 1. Tổng quan: Mô hình đã đạt chuẩn xuất sắc như thế nào?

Dưới góc độ yêu cầu học thuật của môn học **NT120**, mô hình huấn luyện đã đạt chất lượng **vượt mức kỳ vọng** với các điểm nhấn cốt lõi:
1. **Đánh giá theo thời gian:** Benchmark Full 15 hiện tại ghi nhận Random Forest đạt **97.87% Accuracy / 75.77% Macro F1** và XGBoost **97.78% / 76.49%**. Trên test ngày `16-09-26`, các mô hình tuning đạt: Random Forest Full 15 **97.16% / 75.19%**, Decision Tree Full 15 **96.38% / 70.54%**, Decision Tree Top 8 **96.03% / 69.55%**.
2. **Phương pháp luận vững chắc:** Triển khai **Time-based Split** thay vì Random Split, phản ánh đúng kịch bản triển khai mạng Smart Home thực tế.
3. **Chiến lược triển khai kép (Dual-Deployment Strategy):**
   - **Edge candidate (Decision Tree Top 8):** artifact hiện tại **278.1 KiB**, test ngày 26 đạt **96.03% Accuracy / 69.55% Macro F1**. Latency của artifact hiện tại chưa được đo lại trên CPU host hoặc router.
   - **Server benchmark:** XGBoost có Macro F1 cao nhất trong benchmark hiện tại (**76.49%**); Random Forest có Accuracy cao nhất (**97.87%**). Random Forest tuning đạt **97.16% / 75.19%** trên test ngày 26.
4. **Hệ thống đánh giá toàn diện:** Xây dựng đầy đủ 2 mô hình cơ sở (Floor Baseline + Linear Baseline) và 5 mô hình ML đại diện, đo đạc cả chỉ số học thuật lẫn chỉ số tài nguyên mạng (Throughput, Inference Latency, Model Size).

---

## ⚠️ 2. Năm Điểm Hạn Chế Kỹ Thuật Thực Tế (Tại sao chưa thể gọi là "Hoàn hảo 100%"?)

Dưới góc độ khoa học dữ liệu và an toàn thông tin chuyên sâu, mô hình vẫn tồn tại **5 vấn đề kỹ thuật bản chất** mà một kỹ sư AI/Network cần nhìn nhận thẳng thắn:

### 2.1 Mất cân bằng dữ liệu cực đoan giữa các lớp (Extreme Class Imbalance)
Dữ liệu lưu lượng mạng thực tế phản ánh hành vi tự nhiên của thiết bị: một số thiết bị truyền dữ liệu liên tục 24/7 (Camera, Hub), trong khi thiết bị khác chỉ gửi vài gói tin ngắt quãng khi có sự kiện (chuông báo cháy, cân điện tử, smartphone).

#### F1 của một số lớp trong thí nghiệm mất cân bằng
Các số dưới đây lấy từ `reports/imbalance_per_class_comparison.csv`; F1 là one-vs-rest trên ngày test.

| Thiết bị | Train / Test | DT mặc định | RF mặc định | XGBoost mặc định |
| :--- | :---: | :---: | :---: | :---: |
| `IPhone` | 14 / 26 | 7.41% | 7.41% | 16.67% |
| `NEST Protect smoke alarm` | 13 / 5 | 6.25% | 75.00% | 75.00% |
| `Withings Smart scale` | 21 / 8 | 93.33% | 85.71% | 94.12% |
| `Belkin Wemo switch` | 2,903 / 818 | 74.93% | 75.18% | 80.10% |
| `Belkin wemo motion sensor` | 3,077 / 969 | 79.20% | 82.11% | 77.80% |

> 📌 **Đọc kết quả:** Accuracy cao phản ánh các lớp có nhiều mẫu, còn Macro F1 cho mỗi nhãn trọng số ngang nhau. Ví dụ, IPhone có 14 mẫu train và F1 thấp trong cả DT lẫn RF mặc định; vì vậy chỉ nhìn Accuracy sẽ bỏ qua khó khăn ở lớp hiếm.

---

### 2.2 Hiện tượng trôi dạt dữ liệu theo thời gian (Temporal Shift & Missing Classes)
- Bộ dữ liệu mã hóa **21 lớp thiết bị** trên tập Train.
- Nhưng vào ngày test được giữ riêng theo thời gian `16-09-26`, có **3 thiết bị hoàn toàn không phát sinh lưu lượng** (ở trạng thái tắt, không mang về nhà, hoặc offline cả ngày):
  - `Laptop`: Train 1,068 mẫu $\rightarrow$ Test **0 mẫu**.
  - `Android Phone`: Train 302 mẫu $\rightarrow$ Test **0 mẫu**.
  - `Blipcare Blood Pressure meter`: Train 4 mẫu $\rightarrow$ Test **0 mẫu**.
- **Hệ quả:** Khi tính toán Macro F1 trên không gian 21 lớp, các lớp có 0 mẫu test này sẽ bị gán điểm F1 = 0%, tạo ra độ lệch toán học giữa Accuracy thực tế và Macro F1 lý thuyết.

---

### 2.3 Đa cộng tuyến hoàn hảo giữa các đặc trưng (Multicollinearity $r = 1.0$)
Trong công thức trích xuất đặc trưng của cửa sổ 10 giây:
$$\text{pkt\_rate} = \frac{\text{pkt\_count}}{10} \implies r(\text{pkt\_count}, \text{pkt\_rate}) = 1.000$$
$$\text{byte\_rate} = \frac{\text{byte\_count}}{10} \implies r(\text{byte\_count}, \text{byte\_rate}) = 1.000$$

Top 8 hiện tại là `size_max`, `size_mean`, `size_std`, `size_min`, `byte_count`, `byte_rate`, `out_ratio`, `iat_approx`; tập này có cả `byte_count` và `byte_rate`, là hai đặc trưng tỉ lệ tuyến tính do cùng cửa sổ 10 giây. Điều này không gây rò rỉ nhãn, nhưng tạo đặc trưng dư thừa; có thể kiểm tra ảnh hưởng bằng validation trước khi chọn lại tập đặc trưng.

### 2.4 Sự nhầm lẫn giữa các thiết bị cùng hệ sinh thái (Ecosystem Confusion)
Qua ma trận nhầm lẫn (Confusion Matrix), hai thiết bị bị mô hình dự đoán nhầm lẫn qua lại nhiều nhất là:
- `Belkin Wemo switch` (F1 = 75.2%)
- `Belkin wemo motion sensor` (F1 = 82.1%)

**Nguyên nhân kỹ thuật mạng:**
1. Cả hai thiết bị đều do hãng **Belkin** phát triển, dùng chung nền tảng chip vi điều khiển và firmware.
2. Cùng sử dụng giao thức **UPnP / SSDP (UDP port 1900)** để khám phá thiết bị trong mạng nội bộ.
3. Cùng gửi các gói tin kiểm tra kết nối định kỳ (heartbeat keep-alive) với kích thước payload và tần suất kết nối máy chủ Belkin Cloud giống hệt nhau.
4. Với đặc trưng thống kê 10 giây (Packet Metadata), ranh giới phân tách giữa công tắc thông minh và cảm biến chuyển động cùng hãng là bài toán cực kỳ thách thức nếu không có đặc trưng hành vi tương tác người dùng.

---

### 2.5 Confidence không đồng nghĩa với phát hiện thiết bị lạ
Ứng dụng hiện đánh dấu mẫu có xác suất lớp dự đoán cao nhất thấp hơn ngưỡng 60%. Đây là cảnh báo confidence thấp trên các lớp đã biết, không phải bộ phát hiện thiết bị ngoài tập huấn luyện. Chưa có đánh giá hiệu chuẩn xác suất hoặc open-set trên artifact Top 8 hiện tại.

---

## ⚖️ 3. Bảng So sánh Đánh đổi Kỹ thuật (Engineering Trade-off Matrix)

| Mô hình / lần chạy | Đặc trưng | Accuracy test | Macro F1 test | Dung lượng | Độ trễ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree Full 15, benchmark | 15 | 97.53% | 72.48% | 294 KB | 0.12 µs/mẫu CPU host |
| **Decision Tree Top 8, đã tuning** | **8** | **96.03%** | **69.55%** | **278.1 KiB** | **Chưa đo lại** |
| Random Forest Full 15, đã tuning | 15 | 97.16% | 75.19% | — | Chưa đo trong CSV tuning |
| XGBoost, benchmark | 15 | 97.78% | 76.49% | 4.5 MB | 5.76 µs/mẫu CPU host |

Latency của benchmark là phép đo theo lô trên CPU host; không suy rộng sang router. Latency Top 8 hiện tại chưa được đo lại. Dashboard hiển thị thời gian suy diễn của phiên mô phỏng, không phải benchmark phần cứng triển khai.

## 🎤 4. Kịch bản Trả lời Phản biện Xuất sắc trước Hội đồng Giảng viên

Khi thầy cô đặt câu hỏi kiểm tra độ hiểu sâu, bạn có thể áp dụng các câu trả lời mẫu chuẩn kỹ thuật dưới đây:

### ❓ Câu 1: "Tại sao Accuracy của nhóm gần 98%, nhưng Macro F1 thấp hơn?"
> **Trả lời:**  
> *"Dạ thưa Thầy/Cô, nguyên nhân xuất phát từ bản chất **mất cân bằng dữ liệu tự nhiên** trong mạng Smart Home:  
> - Random Forest benchmark đạt **97.87% Accuracy / 75.77% Macro F1**, còn XGBoost đạt **97.78% / 76.49%** trên 21 nhãn.
> - Các lớp có nhiều mẫu ảnh hưởng mạnh đến Accuracy; Macro F1 tính trung bình đều giữa các nhãn. IPhone chỉ có 14 mẫu train và F1 mặc định 7.41% với DT/RF, nên kết quả theo lớp hiếm cần được xem riêng.
> - Vì vậy nhóm báo cáo cả Accuracy, Macro F1 và kết quả một số lớp từ thí nghiệm mất cân bằng."*

---

### ❓ Câu 2: "Tại sao nhóm lại dùng Time-based Split thay vì K-Fold Cross Validation hay Random Split? Chia ngẫu nhiên thì Macro F1 có cao hơn không?"
> **Trả lời:**  
> *"Dạ thưa Thầy/Cô:  
> - Benchmark ban đầu dùng **Time-based Split** với ngày 26 làm test sau ngày train; recheck ứng viên fit ngày 23–26 rồi dùng ngày 27 để chọn, và giữ ngày 28 làm test cuối. Không có kết quả Random Split để so sánh nên không khẳng định điểm số của phương án đó.
> - Scaler được fit trên train ngày 23–25; vì ngày 25 cũng dùng làm validation khi tuning, validation chưa hoàn toàn độc lập ở bước tiền xử lý. Ngày test 26 vẫn không tham gia bước này."*

---

### ❓ Câu 3: "Hệ thống làm thế nào để phát hiện được Thiết bị lạ (Rogue / Unknown Device) khi mô hình phân loại được huấn luyện theo giả định thế giới đóng (Closed-world assumption)?"
> **Trả lời:**  
> *"Dashboard hiện dùng confidence threshold để đánh dấu các dự đoán có confidence thấp. Phép đo cũ trên Random Forest Full 15 cho thấy 63.90% mẫu dự đoán sai có confidence dưới 60%, trong khi 1.47% mẫu dự đoán đúng bị báo dưới ngưỡng. Đây là đánh giá trên lỗi của các lớp đã biết trong tập test; nhóm chưa thử nghiệm với thiết bị ngoài danh mục huấn luyện nên chưa thể khẳng định khả năng phát hiện unknown device. Các tỷ lệ cũ cũng chưa được đo lại cho model Top 8 đã tuning."*

---

### ❓ Câu 4: "Nếu phải triển khai trực tiếp trên Router mạng gia đình (OpenWrt / DD-WRT), nhóm sẽ chọn mô hình nào và tại sao?"
> **Trả lời:**  
> *"Artifact hiện tại là Decision Tree Top 8 (278.1 KiB). Trong lần so sánh trên ngày 27 sau khi fit ngày 23–26, Top 8 đạt Macro F1 69.79% và Balanced Accuracy 94.06%; Top 5 đạt 69.02% và 92.66%, đồng thời nhỏ hơn 48.1 KiB và Accuracy cao hơn 0.20 điểm. Nhóm chưa chốt ứng viên; ngày 27 chỉ dùng để chọn, còn ngày 28 cần giữ cho test cuối. Latency trên CPU host và router của artifact mới chưa được đo."*

## 🚀 5. Đề xuất Hướng Phát triển trong Tương lai (Future Enhancements)

1. **Khắc phục Class Imbalance:** Áp dụng kỹ thuật sinh mẫu nhân tạo chuyên dụng cho chuỗi thời gian (**Time-series GAN** hoặc **SMOTE**) trên các thiết bị ít gói tin như `IPhone`, `NEST Smoke alarm`.
2. **Kiểm chứng trên phần cứng Edge:** Đo độ trễ, RAM và CPU của artifact Top 8 hiện tại trên router mục tiêu; mọi thay đổi như thay `byte_count` bằng `out_ratio` cần được đánh giá lại trên validation trước khi khóa mô hình.
3. **Phân loại Phân cấp (Hierarchical Classification):**
   - *Tầng 1:* Phân loại thiết bị vào 8 nhóm chức năng chính (Camera, Smart Plug, Audio, Sensor...) $\rightarrow$ Giảm tải không gian bài toán.
   - *Tầng 2:* Phân loại chính danh model thiết bị trong từng nhóm chức năng cụ thể.
4. **Đối phó Tấn công Giả mạo (Adversarial Robustness):** Nghiên cứu giải pháp chống kỹ thuật chèn gói rác (**Traffic Padding / Dummy Packet Injection**) của tin tặc nhằm qua mặt hệ thống kiểm kê IoT.
