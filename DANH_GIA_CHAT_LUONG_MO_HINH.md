# ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH MACHINE LEARNING & BỘ CÂU HỎI PHẢN BIỆN CHUYÊN SÂU
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Sinh viên thực hiện:** Nguyễn Duy Quốc Bảo (23520119) & Nguyễn Thái Hùng (24520613)  
**Ngày thực hiện:** 15/10/2026  

---

> **Cập nhật Macro F1:** mã nguồn hiện tính trên tập 21 nhãn cố định từ metadata. Các điểm Macro F1 trong tài liệu này là số liệu từ lần chạy cũ và cần được tạo lại trước khi trích dẫn theo chuẩn 21 lớp. Xem [ghi chú chuyển đổi metric](reports/MACRO_F1_21_CLASS_NOTE.md).

## 📌 1. Tổng quan: Mô hình đã đạt chuẩn xuất sắc như thế nào?

Dưới góc độ yêu cầu học thuật của môn học **NT120**, mô hình huấn luyện đã đạt chất lượng **vượt mức kỳ vọng** với các điểm nhấn cốt lõi:
1. **Đánh giá theo thời gian:** Benchmark Full 15 ban đầu ghi nhận Random Forest đạt **97.87% Accuracy / 79.55% Macro F1**. Sau tuning, kết quả trên test ngày `16-09-26` là Random Forest **97.80% / 78.87%**, Decision Tree Full 15 **97.55% / 76.93%**, và Decision Tree Top 8 **97.54% / 76.84%**. Đây là các lần chạy và cấu hình khác nhau, cần giữ đúng nhãn khi trích dẫn.
2. **Phương pháp luận vững chắc:** Triển khai **Time-based Split** thay vì Random Split, phản ánh đúng kịch bản triển khai mạng Smart Home thực tế.
3. **Chiến lược triển khai kép (Dual-Deployment Strategy):**
   - **Edge candidate (Decision Tree Top 8):** artifact hiện tại **233.6 KB**, test ngày 26 đạt **97.54% Accuracy / 76.84% Macro F1**. Chưa đo độ trễ trên phần cứng router, nên chưa kết luận line-rate.
   - **Server benchmark:** RF/XGBoost Full 15 ở lần chạy ban đầu đạt khoảng **97.8% Accuracy / 79.5–79.7% Macro F1**. Sau tuning, RF trên test đạt **97.80% / 78.87%**; calibration cũ dưới đây không áp dụng cho model mới.
4. **Hệ thống đánh giá toàn diện:** Xây dựng đầy đủ 2 mô hình cơ sở (Floor Baseline + Linear Baseline) và 5 mô hình ML đại diện, đo đạc cả chỉ số học thuật lẫn chỉ số tài nguyên mạng (Throughput, Inference Latency, Model Size).

---

## ⚠️ 2. Năm Điểm Hạn Chế Kỹ Thuật Thực Tế (Tại sao chưa thể gọi là "Hoàn hảo 100%"?)

Dưới góc độ khoa học dữ liệu và an toàn thông tin chuyên sâu, mô hình vẫn tồn tại **5 vấn đề kỹ thuật bản chất** mà một kỹ sư AI/Network cần nhìn nhận thẳng thắn:

### 2.1 Mất cân bằng dữ liệu cực đoan giữa các lớp (Extreme Class Imbalance)
Dữ liệu lưu lượng mạng thực tế phản ánh hành vi tự nhiên của thiết bị: một số thiết bị truyền dữ liệu liên tục 24/7 (Camera, Hub), trong khi thiết bị khác chỉ gửi vài gói tin ngắt quãng khi có sự kiện (chuông báo cháy, cân điện tử, smartphone).

#### Bảng đối chiếu số liệu Train/Test và Hiệu năng từng lớp (Random Forest):
| Dòng thiết bị | Số mẫu Train | Số mẫu Test | Precision | Recall | F1-Score | Đánh giá & Phân loại |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Smart Things** (Hub) | 25,918 | 8,640 | 99.6% | 100.0% | **99.8%** | ⭐ Xuất sắc (Polling định kỳ ổn định) |
| **Dropcam** (Camera) | 25,876 | 8,638 | 100.0% | 99.9% | **99.9%** | ⭐ Xuất sắc (Lưu lượng video lớn, liên tục) |
| **Withings Baby Monitor** | 25,865 | 8,640 | 98.9% | 97.2% | **98.0%** | ⭐ Xuất sắc (Audio/Video stream) |
| **Amazon Echo** (Loa) | 20,770 | 7,370 | 99.1% | 99.2% | **99.2%** | ⭐ Xuất sắc (Audio stream + NTP/DNS) |
| **Samsung SmartCam** | 16,595 | 5,495 | 99.7% | 95.5% | **97.6%** | ⭐ Xuất sắc |
| **Netatmo Welcome** | 14,182 | 4,777 | 100.0% | 98.7% | **99.3%** | ⭐ Xuất sắc |
| *... (Các thiết bị tầm trung)* | ~3,000 | ~1,000 | ~90% | ~90% | **~90%** | Tốt |
| **Withings Smart scale** | 21 | 8 | 100.0% | 75.0% | **85.7%** | Cảnh báo: Rất ít dữ liệu (Thiết bị y tế) |
| **NEST Protect smoke alarm** | 13 | 5 | 100.0% | 60.0% | **75.0%** | Cảnh báo: Báo cháy ở chế độ ngủ (Sleep mode) |
| **IPhone** | **14** | **26** | **100.0%** | **3.8%** | **7.4%** | 🚨 **Thất bại:** Bỏ sót 25 trên 26 mẫu thực tế! |

> 📌 **Bản chất toán học:** 4 thiết bị lớn (`Smart Things`, `Dropcam`, `Baby Monitor`, `Echo`) chiếm tới **62% tổng dữ liệu**. Mô hình chỉ cần đoán đúng 4 lớp này thì Overall Accuracy đã vượt >95%. Tuy nhiên, chỉ số **Macro F1** (trung bình cộng bình đẳng F1 của từng lớp) bị kéo tụt xuống **79.55%** do lớp `IPhone` (F1 = 7.4%) kéo tụt xuống.

---

### 2.2 Hiện tượng trôi dạt dữ liệu theo thời gian (Temporal Shift & Missing Classes)
- Bộ dữ liệu mã hóa **21 lớp thiết bị** trên tập Train.
- Nhưng vào ngày test độc lập `16-09-26`, có **3 thiết bị hoàn toàn không phát sinh lưu lượng** (ở trạng thái tắt, không mang về nhà, hoặc offline cả ngày):
  - `Laptop`: Train 1,068 mẫu $\rightarrow$ Test **0 mẫu**.
  - `Android Phone`: Train 302 mẫu $\rightarrow$ Test **0 mẫu**.
  - `Blipcare Blood Pressure meter`: Train 4 mẫu $\rightarrow$ Test **0 mẫu**.
- **Hệ quả:** Khi tính toán Macro F1 trên không gian 21 lớp, các lớp có 0 mẫu test này sẽ bị gán điểm F1 = 0%, tạo ra độ lệch toán học giữa Accuracy thực tế và Macro F1 lý thuyết.

---

### 2.3 Đa cộng tuyến hoàn hảo giữa các đặc trưng (Multicollinearity $r = 1.0$)
Trong công thức trích xuất đặc trưng của cửa sổ 10 giây:
$$\text{pkt\_rate} = \frac{\text{pkt\_count}}{10} \implies r(\text{pkt\_count}, \text{pkt\_rate}) = 1.000$$
$$\text{byte\_rate} = \frac{\text{byte\_count}}{10} \implies r(\text{byte\_count}, \text{byte\_rate}) = 1.000$$

Top 8 sau lần fit feature importance trên ngày 23–24 hiện chỉ giữ `byte_count`, không giữ `byte_rate`; danh sách đầy đủ là `size_min`, `size_max`, `size_mean`, `has_http_https`, `size_std`, `udp_ratio`, `tcp_ratio`, `byte_count`. Do đó, mô hình hiện tại không dùng đồng thời hai đặc trưng byte có quan hệ tuyến tính hoàn hảo. Không dùng kết quả thử `out_ratio` của lần phân tích cũ làm kết luận cho artifact mới; nếu muốn chọn đặc trưng đó, cần chạy lại validation theo cùng quy trình và chỉ đánh giá test sau khi khóa lựa chọn.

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

### 2.5 Hiệu chuẩn xác suất tin cậy trong Cảnh báo Thiết bị lạ (Confidence Calibration)
Trong ứng dụng thực tế [application/app.py](application/app.py), hệ thống kích hoạt cảnh báo **🚨 Thiết bị Lạ (Rogue Device)** nếu điểm tin cậy `Confidence < 60%`.

Bảng dưới là phép đo lịch sử trên 52,509 mẫu test của các model Full 15 ban đầu. Nó so sánh confidence ở mẫu đúng/sai trong các lớp đã biết; chưa kiểm chứng thiết bị hoàn toàn ngoài tập huấn luyện và không đại diện cho Decision Tree Top 8 đã tuning:

| Tiêu chí đo đạc | Random Forest Full 15, benchmark ban đầu | Decision Tree Full 15, benchmark ban đầu |
| :--- | :---: | :---: |
| **Độ tin cậy TB khi đoán ĐÚNG** | **98.20%** | **98.63%** |
| **Độ tin cậy TB khi đoán SAI** | **56.60%** (Tụt mạnh) 📉 | **66.59%** (Vẫn khá cao) |
| **Tỷ lệ mẫu SAI bị bắt bởi ngưỡng < 60%** | **63.90%** (Bắt lỗi rất tốt) 🎯 | **41.20%** (Dễ bị lọt lưới) |
| **Tỷ lệ mẫu BỊ BÁO OAN khi đoán đúng (< 60%)** | **1.47%** (Cực thấp, an tâm) | **2.85%** |
| **Tỷ lệ dự đoán có xác suất tuyệt đối 100%** | 31.40% (Mượt mà) | **68.22%** (Bị tự tin thái quá) ⚠️ |

> 💡 **Kết luận trong phạm vi benchmark cũ:** Random Forest Full 15 có confidence trung bình thấp hơn trên các mẫu dự đoán sai; Decision Tree Full 15 thường cho confidence cao hơn. Đây chỉ là phép so sánh lỗi phân loại trên lớp đã biết, không chứng minh phát hiện được thiết bị chưa từng thấy. Các số này chưa được tính lại cho Top 8 đã tuning.

---

## ⚖️ 3. Bảng So sánh Đánh đổi Kỹ thuật (Engineering Trade-off Matrix)

| Mô hình / lần chạy | Đặc trưng | Accuracy test | Macro F1 test | Dung lượng | Độ trễ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree Full 15, benchmark ban đầu | 15 | 97.53% | 76.11% | 294 KB | 0.36 µs/mẫu trên môi trường đo ban đầu |
| **Decision Tree Top 8, đã tuning** | **8** | **97.54%** | **76.84%** | **233.6 KB** | **Chưa đo trên router đích** |
| Random Forest, đã tuning | 15 | 97.80% | 78.87% | — | — |
| XGBoost, benchmark ban đầu | 15 | 97.80% | 79.74% | 4.5 MB | 24.83 µs/mẫu trên môi trường đo ban đầu |

Số 0.36 µs và thông lượng suy ra trong tài liệu benchmark ban đầu thuộc Decision Tree Full 15 và máy đo khi đó. Không suy rộng số này sang Top 8 hoặc phần cứng router. Dashboard hiện báo thời gian dự đoán đo được trong phiên mô phỏng trên máy chủ đang chạy ứng dụng.

## 🎤 4. Kịch bản Trả lời Phản biện Xuất sắc trước Hội đồng Giảng viên

Khi thầy cô đặt câu hỏi kiểm tra độ hiểu sâu, bạn có thể áp dụng các câu trả lời mẫu chuẩn kỹ thuật dưới đây:

### ❓ Câu 1: "Tại sao Accuracy của nhóm đạt tới gần 98%, nhưng Macro F1 chỉ đạt xấp xỉ 79.5%?"
> **Trả lời:**  
> *"Dạ thưa Thầy/Cô, nguyên nhân xuất phát từ bản chất **mất cân bằng dữ liệu tự nhiên** trong mạng Smart Home:  
> - Bốn dòng thiết bị truyền dữ liệu streaming liên tục như Dropcam, Smart Things, Baby Monitor và Amazon Echo chiếm hơn 62% tổng số mẫu. Trong benchmark Full 15 ban đầu, điều này giúp Random Forest đạt **97.87% Accuracy** dù Macro F1 thấp hơn.  
> - Tuy nhiên, các thiết bị cá nhân hoặc cảm biến ngủ sâu như iPhone chỉ có 14 mẫu train (0.008% dữ liệu) dẫn đến Recall lớp iPhone chỉ đạt 3.8% và F1 đạt 7.4% trong báo cáo phân loại của lần chạy benchmark ban đầu.  
> - Vì **Macro F1** tính trung bình cộng bình đẳng giữa tất cả các lớp (coi lớp 14 mẫu ngang hàng lớp 25,000 mẫu), nên điểm Macro F1 bị kéo tụt xuống 79.5%. Nhóm chủ động sử dụng Macro F1 thay vì chỉ nhìn vào Accuracy để đánh giá trung thực nhất năng lực nhận diện của mô hình đối với các thiết bị ít phát sinh gói tin."*

---

### ❓ Câu 2: "Tại sao nhóm lại dùng Time-based Split thay vì K-Fold Cross Validation hay Random Split? Chia ngẫu nhiên thì Macro F1 có cao hơn không?"
> **Trả lời:**  
> *"Dạ thưa Thầy/Cô:  
> - Nếu dùng Random Split, Macro F1 của nhóm có thể dễ dàng đạt trên 96%. Tuy nhiên, đó là **kết quả ảo do rò rỉ dữ liệu chuỗi thời gian (Temporal Data Leakage)**: Hai cửa sổ 10 giây kề nhau của cùng một thiết bị sẽ bị chia một nửa vào Train, một nửa vào Test, khiến mô hình chỉ đơn thuần 'học vẹt' lại trạng thái đang stream của ngày hôm đó.  
> - Nhóm quyết định sử dụng **Time-based Split**: Dùng 3 ngày đầu để huấn luyện và kiểm thử trên ngày tiếp theo hoàn toàn độc lập. Cách này mô phỏng chính xác kịch bản thực tế khi gắn Router vào mạng gia đình: mô hình học từ lưu lượng quá khứ để phân loại thiết bị trong tương lai. Dù điểm số có giảm do hành vi người dùng đổi theo ngày, nhưng đây là kết quả đo kiểm thực chất và đáng tin cậy 100%."*

---

### ❓ Câu 3: "Hệ thống làm thế nào để phát hiện được Thiết bị lạ (Rogue / Unknown Device) khi mô hình phân loại được huấn luyện theo giả định thế giới đóng (Closed-world assumption)?"
> **Trả lời:**  
> *"Dashboard hiện dùng confidence threshold để đánh dấu các dự đoán có confidence thấp. Phép đo cũ trên Random Forest Full 15 cho thấy 63.90% mẫu dự đoán sai có confidence dưới 60%, trong khi 1.47% mẫu dự đoán đúng bị báo dưới ngưỡng. Đây là đánh giá trên lỗi của các lớp đã biết trong tập test; nhóm chưa thử nghiệm với thiết bị ngoài danh mục huấn luyện nên chưa thể khẳng định khả năng phát hiện unknown device. Các tỷ lệ cũ cũng chưa được đo lại cho model Top 8 đã tuning."*

---

### ❓ Câu 4: "Nếu phải triển khai trực tiếp trên Router mạng gia đình (OpenWrt / DD-WRT), nhóm sẽ chọn mô hình nào và tại sao?"
> **Trả lời:**  
> *"Nhóm chọn Decision Tree Top 8 làm ứng viên triển khai ở biên vì artifact hiện tại chỉ 233.6 KB và đạt 97.54% Accuracy / 76.84% Macro F1 trên ngày test độc lập. Tuy nhiên, nhóm chưa đo trên router OpenWrt/DD-WRT thật, nên chưa thể khẳng định độ trễ, tốc độ line-rate hay mức dùng RAM/CPU trên thiết bị đích. Số 0.36 µs/mẫu trong benchmark cũ thuộc Decision Tree Full 15 và môi trường đo cũ."*

## 🚀 5. Đề xuất Hướng Phát triển trong Tương lai (Future Enhancements)

1. **Khắc phục Class Imbalance:** Áp dụng kỹ thuật sinh mẫu nhân tạo chuyên dụng cho chuỗi thời gian (**Time-series GAN** hoặc **SMOTE**) trên các thiết bị ít gói tin như `IPhone`, `NEST Smoke alarm`.
2. **Kiểm chứng trên phần cứng Edge:** Đo độ trễ, RAM và CPU của artifact Top 8 hiện tại trên router mục tiêu; mọi thay đổi như thay `byte_count` bằng `out_ratio` cần được đánh giá lại trên validation trước khi khóa mô hình.
3. **Phân loại Phân cấp (Hierarchical Classification):**
   - *Tầng 1:* Phân loại thiết bị vào 8 nhóm chức năng chính (Camera, Smart Plug, Audio, Sensor...) $\rightarrow$ Giảm tải không gian bài toán.
   - *Tầng 2:* Phân loại chính danh model thiết bị trong từng nhóm chức năng cụ thể.
4. **Đối phó Tấn công Giả mạo (Adversarial Robustness):** Nghiên cứu giải pháp chống kỹ thuật chèn gói rác (**Traffic Padding / Dummy Packet Injection**) của tin tặc nhằm qua mặt hệ thống kiểm kê IoT.
