# ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH MACHINE LEARNING & BỘ CÂU HỎI PHẢN BIỆN CHUYÊN SÂU
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Sinh viên thực hiện:** Nguyễn Duy Quốc Bảo (23520119) & Nguyễn Thái Hùng (24520613)  
**Cập nhật:** 19/12/2026 (20 ngày Time-based Split)

---

> Các kết quả tổng thể dưới đây lấy từ CSV mới nhất (`reports/*.csv`) sau khi train lại trên **20 ngày liên tục** (Train 16 ngày / Validation 2 ngày / Test 2 ngày), dùng **28 nhãn cố định** theo `data_preprocessed/dataset_metadata.json`. `StandardScaler` chỉ fit trên tập Train.

## 📌 1. Tổng quan: Mô hình đã đạt chuẩn xuất sắc như thế nào?

1. **Đánh giá theo thời gian trên toàn bộ 20 ngày:**
   - **Benchmark Full 15:** **Random Forest (Default)** đạt **96.97% Accuracy / 56.23% Macro F1 (28 nhãn) / 87.46% Macro F1 (18 lớp có mặt)**; **XGBoost (Default)** đạt **96.72% / 55.59% / 86.47%**.
   - **Tuning & Test cuối (`16-10-11`, `16-10-12`):** Tuned Random Forest Full 15 đạt **97.02% Accuracy / 55.37% Macro F1 (28 nhãn) / 86.13% (18 lớp có mặt)**; Tuned Decision Tree Full 15 đạt **96.22% / 53.64%**; **Tuned Decision Tree Top 8 (Edge)** đạt **95.67% / 54.37%**.
2. **Phương pháp luận vững chắc:** Triển khai **Time-based Split 16 / 2 / 2 ngày**, hoàn toàn tách biệt Validation và Test khỏi bước fit `StandardScaler`.
3. **Chiến lược triển khai kép (Dual-Deployment Strategy):**
   - **Edge candidate (Decision Tree Top 8):** artifact **1,375.9 KiB (1.34 MB)**, test cuối **95.67% Accuracy / 54.37% Macro F1 (28 nhãn)**. Latency trên router đích chưa được đo lại.
   - **Server benchmark:** Random Forest (Default) cho Accuracy & Macro F1 cao nhất (**96.97% / 56.23% / 87.46%**), nhưng nặng **333.86 MB**; XGBoost gọn hơn rất nhiều (**7.32 MB**) với hiệu năng rất sát (**96.72% / 55.59% / 86.47%**).
4. **Hệ thống đánh giá toàn diện:** Đầy đủ 2 baseline (Dummy + Logistic Regression) và 5 mô hình ML đại diện, phân tích mất cân bằng lớp và cấp Category (**97.60% Accuracy / 94.35% Macro F1**).

---

## ⚠️ 2. Năm Điểm Hạn Chế Kỹ Thuật Thực Tế

### 2.1 Mất cân bằng dữ liệu cực đoan giữa các lớp (Extreme Class Imbalance)
Một số thiết bị truyền liên tục 24/7 (Camera, Hub), trong khi thiết bị khác chỉ gửi vài gói tin khi có sự kiện. Số liệu F1 one-vs-rest từ `reports/imbalance_per_class_comparison.csv`:

| Thiết bị | Train / Test | DT mặc định | RF mặc định | XGBoost mặc định |
| :--- | :---: | :---: | :---: | :---: |
| `IPhone` | 55 / 0 | 0.00% | 0.00% | 0.00% |
| `NEST Protect smoke alarm` | 73 / 4 | 50.00% | **66.67%** | 50.00% |
| `Withings Smart scale` | 115 / 13 | 63.64% | **72.73%** | 72.00% |
| `Belkin Wemo switch` | 14,304 / 1,576 | 82.47% | **82.77%** | 82.76% |
| `Belkin wemo motion sensor` | 16,545 / 1,651 | 76.96% | **77.18%** | 76.04% |

---

### 2.2 Hiện tượng trôi dạt dữ liệu theo thời gian (Temporal Shift & Missing Classes)
- Tập Train 16 ngày (`16-09-23` → `16-10-08`) mã hóa **28 lớp thiết bị**.
- Trong 2 ngày Test (`16-10-11`, `16-10-12`), chỉ có **18/28 lớp** thực sự xuất hiện; **10 lớp hoàn toàn vắng mặt (`support = 0`)**: `Blipcare Blood Pressure meter`, `IPhone`, `MacBook`, `MacBook/Iphone`, `Nest Dropcam`, `PIX-STAR Photo-frame`, `TP-Link Day Night Cloud camera`, `TP-Link Smart plug`, `Withings Smart Baby Monitor`, và `iHome`.
- **Hệ quả:** Vì `metrics_utils.py` tính trung bình trên đủ 28 nhãn (lớp vắng mặt bị tính F1 = `0.00`), con số Macro F1 cố định giảm từ **87.46%** (18 lớp có mặt) xuống **56.23%** (28 nhãn) đối với Random Forest.

---

### 2.3 Đa cộng tuyến hoàn hảo giữa các đặc trưng ($r = 1.0$)
Trong cửa sổ 10 giây:
$$\text{pkt\_rate} = \frac{\text{pkt\_count}}{10}, \quad \text{byte\_rate} = \frac{\text{byte\_count}}{10}$$
Ở bộ **Top 8 mới** (`size_max`, `size_min`, `size_mean`, `has_http_https`, `size_std`, `byte_rate`, `tcp_ratio`, `udp_ratio`), mô hình đã **tự loại bỏ cặp trùng lặp `byte_count` / `byte_rate` và `pkt_count` / `pkt_rate`** (chỉ giữ lại `byte_rate`).

### 2.4 Sự nhầm lẫn giữa các thiết bị cùng hệ sinh thái (Ecosystem Confusion)
Hai thiết bị cùng hãng Belkin vẫn có độ chồng lấn hành vi do dùng chung firmware, UPnP/SSDP (UDP 1900) và gói tin heartbeat định kỳ:
- `Belkin Wemo switch` (RF F1 = `82.77%`, RF Balanced F1 = `83.49%`)
- `Belkin wemo motion sensor` (RF F1 = `77.18%`, RF Balanced F1 = `78.00%`)

### 2.5 Confidence không đồng nghĩa với phát hiện thiết bị lạ
Ứng dụng đánh dấu mẫu có xác suất lớp dự đoán cao nhất dưới ngưỡng 60%. Đây là cảnh báo confidence thấp trên 28 lớp đã biết, chưa phải bộ phát hiện open-set cho thiết bị ngoài tập huấn luyện.

---

## ⚖️ 3. Bảng So sánh Đánh đổi Kỹ thuật (Engineering Trade-off Matrix)

| Mô hình / lần chạy | Đặc trưng | Accuracy test | Macro F1 (28 nhãn) | Macro F1 (18 có mặt) | Dung lượng | Độ trễ (CPU host) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree Full 15, benchmark | 15 | 96.41% | 54.99% | 85.54% | 1.14 MB | **0.22 µs/mẫu** |
| **Decision Tree Top 8, đã tuning** | **8** | 95.67% | 54.37% | — | **1.34 MB** | Chưa đo lại |
| **Random Forest, benchmark** | 15 | **96.97%** | **56.23%** | **87.46%** | 333.86 MB | 4.44 µs/mẫu |
| **XGBoost, benchmark** | 15 | 96.72% | 55.59% | 86.47% | **7.32 MB** | 8.07 µs/mẫu |
| Random Forest Full 15, đã tuning | 15 | **97.02%** | 55.37% | 86.13% | 508.39 MB | Chưa đo |

*(Lưu ý: `knn_k5.joblib` nặng 257.01 MB và chậm nhất với 418.71 µs/mẫu.)*

## 🎤 4. Kịch bản Trả lời Phản biện trước Hội đồng Giảng viên

### ❓ Câu 1: "Tại sao Accuracy gần 97%, nhưng Macro F1 báo cáo chỉ 56.23%?"
> *"Dạ thưa Thầy/Cô, có hai nguyên nhân: (1) Tập Train 16 ngày gồm **28 lớp**, nhưng trong 2 ngày Test (`16-10-11`, `16-10-12`) có **10 lớp hoàn toàn không phát sinh lưu lượng** (`support = 0`) và bị quy ước F1 = 0% khi lấy trung bình đều trên 28 nhãn; (2) Nếu tính đúng trên **18 lớp thực sự có mặt trong Test**, Random Forest đạt **87.46% Macro F1** và XGBoost đạt **86.47%**."*

### ❓ Câu 2: "Tại sao nhóm lại dùng Time-based Split 16 / 2 / 2 ngày?"
> *"Dạ thưa Thầy/Cô, việc chia liên tiếp 16 ngày Train (`23/09–08/10`), 2 ngày Validation (`09–10/10`) và 2 ngày Test (`11–12/10`) mô phỏng đúng bài toán học từ quá khứ và dự đoán tương lai. Đặc biệt, `StandardScaler` chỉ được fit trên 16 ngày Train nên Validation và Test đều độc lập hoàn toàn ở bước tiền xử lý."*

### ❓ Câu 3: "Hệ thống làm thế nào để phát hiện Thiết bị lạ (Rogue / Unknown Device)?"
> *"Dashboard hiện dùng confidence threshold (mặc định 60%) để cảnh báo các dự đoán có độ tự tin thấp trên 28 lớp đã biết. Nhóm chưa thực hiện đánh giá open-set với thiết bị hoàn toàn ngoài danh mục huấn luyện nên xác định rõ đây là hướng phát triển tiếp theo."*

### ❓ Câu 4: "Nếu triển khai trên Router gia đình (OpenWrt / Raspberry Pi) và trên Server, nhóm chọn mô hình nào?"
> *"Trên Edge Router, nhóm đề xuất **Decision Tree Top 8** (1.34 MB, 95.67% Accuracy), có thể giới hạn thêm `max_depth` để thu gọn hơn nữa khi đo thực tế trên thiết bị đích. Trên Server giám sát, **Random Forest** đạt điểm cao nhất (96.97% Acc / 87.46% Macro F1 trên 18 lớp có mặt), còn **XGBoost** cân bằng tối ưu giữa hiệu năng và kích thước gọn nhẹ (**7.32 MB**, 86.47% Macro F1)."*

## 🚀 5. Đề xuất Hướng Phát triển
1. **Đánh giá Rolling-window cho 28 lớp:** Đánh giá qua nhiều cặp ngày Test để đảm bảo đủ mẫu cho cả 10 lớp thiết bị hiếm/ngắt quãng.
2. **Kiểm chứng trên phần cứng Edge:** Đo latency, RAM, CPU và thử cắt giảm `max_depth` cho `edge_decision_tree_top8.joblib`.
3. **Phân loại Phân cấp (Hierarchical Classification):** Tầng 1 phân loại **9 nhóm Category** (đã đạt **97.60% Accuracy / 94.35% Macro F1**), Tầng 2 phân loại chi tiết thiết bị trong nhóm.
4. **Chống tấn công Traffic Padding & hỗ trợ QUIC/HTTP/3.**
