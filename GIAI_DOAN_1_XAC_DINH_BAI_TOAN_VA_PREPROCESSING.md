# BÁO CÁO GIAI ĐOẠN 1: XÁC ĐỊNH BÀI TOÁN & TIỀN XỬ LÝ DỮ LIỆU
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Bộ dữ liệu sử dụng:** UNSW Smart Home IoT Traffic Dataset (IEEE TMC 2019) — **20 ngày liên tục**

---

## 1. Xác định và Phát biểu bài toán (Problem Formulation)

### 1.1 Bối cảnh & Động lực
Trong các mạng gia đình thông minh (Smart Home) và mạng doanh nghiệp hiện đại, sự gia tăng nhanh chóng của các thiết bị IoT (camera giám sát, loa thông minh, cảm biến, phích cắm thông minh, thiết bị y tế gia đình...) tạo ra thách thức lớn cho công tác quản trị và an toàn thông tin:
- **Khó khăn trong kiểm kê thiết bị (Device Inventory):** Quản trị viên khó nắm bắt được chính xác thiết bị nào đang kết nối vào hệ thống mạng.
- **Nguy cơ an ninh mạng:** Thiết bị IoT thường có năng lực tính toán hạn chế, firmware ít được cập nhật, dễ bị xâm nhập và biến thành botnet (như Mirai).
- **Thách thức mã hóa:** Hầu hết lưu lượng IoT hiện nay đều sử dụng TLS/HTTPS, khiến các kỹ thuật kiểm tra sâu gói tin (DPI — Deep Packet Inspection) truyền thống trở nên vô hiệu hoặc vi phạm quyền riêng tư của người dùng.

> **Mục tiêu cốt lõi:** Xây dựng mô hình Machine Learning có khả năng **nhận diện chính xác loại thiết bị IoT** đang kết nối mạng chỉ dựa trên **thống kê lưu lượng mạng (Packet Metadata & Traffic Characteristics)** mà **hoàn toàn không cần giải mã nội dung gói tin (Payload)**.

---

### 1.2 Phát biểu bài toán chi tiết
- **Dạng bài toán:** Học có giám sát (Supervised Learning) — Bài toán phân loại đa lớp (Multi-class Classification).
- **Đầu vào (Input):** Chuỗi gói tin mạng thu thập được trên cổng Gateway của mạng LAN (gồm timestamp, kích thước gói tin, địa chỉ MAC, địa chỉ IP, protocol, cổng dịch vụ).
- **Đầu ra (Output):** Nhãn nhận diện thiết bị theo 3 mức độ:
  1. **Fine-grained Device Classification:** Nhận diện **28 nhãn thiết bị** trong `data_preprocessed/dataset_metadata.json` (`device_classes`).
  2. **Coarse-grained Category Classification:** Nhận diện **9 nhóm chức năng** (`category_classes`): *Audio/Media, Camera, Health/Wellness, Hub, Non-IoT, Printer, Sensor/Alarm, Smart Light, Smart Plug/Switch*.
  3. **Binary Identification:** Metadata cũng có nhãn `is_iot` để phân biệt IoT với Non-IoT; mô hình nhị phân chưa được đánh giá riêng trong benchmark hiện tại.

---

## 2. Khảo sát & Phân tích hiện trạng bộ dữ liệu thô (Raw Dataset)

### 2.1 Nguồn gốc dữ liệu
Bộ dữ liệu được thu thập từ mô hình Smart Home Testbed thực tế của Đại học New South Wales (UNSW Sydney, Úc) trong công trình nghiên cứu công bố tại *IEEE Transactions on Mobile Computing (TMC 2019)*.
- **Thư mục lưu trữ:** `dataset/`
- **Tập tin:** Gồm **20 file CSV** (tương ứng 20 ngày thu thập liên tục từ `16-09-23.csv` đến `16-10-12.csv`) và file ánh xạ `dataset/List_Of_Devices.txt` (31 địa chỉ MAC thiết bị).

### 2.2 Các hạn chế của dữ liệu thô ban đầu (Trước khi tiền xử lý)
1. **Chưa có nhãn (Unlabeled):** Dữ liệu thô chỉ chứa MAC address (`eth.src`, `eth.dst`), chưa được map với tên thiết bị.
2. **Nhiễu mức gói tin (Packet-level noise):** Mỗi dòng là 1 gói tin đơn lẻ, chồng lấn lớn giữa các thiết bị (TCP ACK 66 bytes, TLS handshake 443).
3. **Chưa chuẩn hóa đại lượng đo:** `Size` dao động 40–1500 bytes; `TIME` là Unix timestamp; `port.src`/`port.dst` là số nguyên định danh dịch vụ.
4. **Địa chỉ dạng văn bản:** MAC/IP là chuỗi Hex/dấu chấm, không phù hợp đưa trực tiếp vào mô hình ML.

---

## 3. Quy trình Tiền xử lý & Trích xuất đặc trưng (Pre-processing Pipeline)

Quy trình được tự động hóa trong `preprocess.py` (tổng thời gian chạy trên 20 ngày: **56.71 giây**).

### Bước 1: Gán nhãn thiết bị & Xác định hướng lưu lượng
- Sử dụng địa chỉ MAC của Router Gateway LAN (`14:cc:20:51:33:ea`) làm mốc:
  - `eth.src` khớp danh sách thiết bị và khác Gateway → **Outbound** (`is_outbound = 1`).
  - `eth.dst` khớp danh sách thiết bị và khác Gateway → **Inbound** (`is_outbound = 0`).
- Lọc bỏ các gói broadcast không xác định hoặc gói nội bộ giữa các Router.

### Bước 2: Gom cụm theo cửa sổ thời gian (Time-Window Aggregation — 10s)
Dữ liệu của mỗi thiết bị được gom theo cửa sổ cố định không chồng lấp $T = 10$ giây (`window_id = TIME // 10`). Trong mỗi cửa sổ trích xuất **15 đặc trưng thống kê**:

| STT | Tên đặc trưng | Mô tả ý nghĩa mạng |
| :---: | :--- | :--- |
| 1 | `pkt_count` | Tổng số lượng gói tin trong cửa sổ 10 giây |
| 2 | `byte_count` | Tổng dung lượng (bytes) truyền/nhận trong cửa sổ |
| 3 | `size_min` | Kích thước gói tin nhỏ nhất (bytes) |
| 4 | `size_max` | Kích thước gói tin lớn nhất (bytes) |
| 5 | `size_mean` | Kích thước gói tin trung bình (bytes) |
| 6 | `size_std` | Độ lệch chuẩn kích thước gói (độ biến thiên payload) |
| 7 | `pkt_rate` | Tốc độ truyền gói (`pkt_count / 10s`) |
| 8 | `byte_rate` | Băng thông tiêu thụ (`byte_count / 10s`) |
| 9 | `iat_approx` | Khoảng cách thời gian trung bình giữa 2 gói liên tiếp |
| 10 | `out_ratio` | Tỷ lệ gói tin gửi đi so với tổng số gói (`Outbound / Total`) |
| 11 | `tcp_ratio` | Tỷ lệ gói tin sử dụng giao thức TCP |
| 12 | `udp_ratio` | Tỷ lệ gói tin sử dụng giao thức UDP |
| 13 | `has_dns` | Cờ nhị phân: có truy vấn DNS (Port 53) hay không |
| 14 | `has_http_https` | Cờ nhị phân: có dùng web/API traffic (Port 80/443) hay không |
| 15 | `has_ntp` | Cờ nhị phân: có đồng bộ thời gian mạng (Port 123) hay không |

*(Tối ưu hiệu năng: `time_span` được tính vectorized qua `time_max - time_min` thay cho lambda Python.)*

### Bước 3: Chiến lược phân chia Time-based Split (16 / 2 / 2 ngày)
Để tận dụng toàn bộ **20 ngày dữ liệu** và tránh rò rỉ dữ liệu theo thời gian (*Temporal Data Leakage*):
- **Tập Train (16 ngày):** `16-09-23.csv` → `16-10-08.csv`
  - Số gói tin thô đã xử lý: **13,544,056 gói**.
  - Số mẫu đặc trưng cửa sổ 10s: **983,062 mẫu**.
- **Tập Validation (2 ngày):** `16-10-09.csv`, `16-10-10.csv`
  - Số gói tin thô đã xử lý: **901,179 gói**.
  - Số mẫu đặc trưng cửa sổ 10s: **103,386 mẫu**.
- **Tập Test cuối (2 ngày):** `16-10-11.csv`, `16-10-12.csv`
  - Số gói tin thô đã xử lý: **6,615,819 gói**.
  - Số mẫu đặc trưng cửa sổ 10s: **86,930 mẫu**.

### Bước 4: Chuẩn hóa đặc trưng & Mã hóa nhãn
1. **Chuẩn hóa giá trị số (`StandardScaler`):**
   $$\mu_{train}, \sigma_{train} = \text{Fit}(X_{train})$$
   - `StandardScaler` **chỉ được fit trên tập Train (16 ngày)**, sau đó `.transform()` độc lập lên `val.csv` và `test.csv` — khắc phục triệt để việc ngày validation bị dính thống kê scaler ở bản 3 ngày cũ.
2. **Mã hóa nhãn (`LabelEncoder`):**
   - Mã hóa **28 nhãn thiết bị** thành số nguyên `0..27`.
   - Mã hóa **9 nhóm chức năng (`category_classes`)** thành số nguyên `0..8`.

---

## 4. Tổng kết Kết quả & Cấu trúc Dữ liệu đầu ra

Sau khi thực thi `preprocess.py`, toàn bộ dữ liệu được lưu tại `data_preprocessed/`:

```
data_preprocessed/
├── train.csv                # Tập huấn luyện 16 ngày (983,062 mẫu)
├── val.csv                  # Tập validation 2 ngày (103,386 mẫu)
├── test.csv                 # Tập kiểm thử 2 ngày (86,930 mẫu)
├── scaler.joblib            # StandardScaler (fit chỉ trên Train)
├── label_encoder.joblib     # LabelEncoder (28 classes)
├── category_encoder.joblib  # Category Encoder (9 classes)
└── dataset_metadata.json    # Metadata chia 16/2/2 ngày và danh sách lớp
```

---

## 5. Định hướng Giai đoạn 2 (Model Training & Evaluation)
1. Huấn luyện & benchmark 7 mô hình (2 baselines + 5 mô hình ML): **Dummy, Logistic Regression, Decision Tree, Random Forest, XGBoost, KNN (k=5), MLP**.
2. Đánh giá đa chiều: **Accuracy, Balanced Accuracy, Macro Precision/Recall/F1 (cố định 28 nhãn và 18 lớp có mặt trong Test), Weighted F1, Train Time, Infer Latency**.
3. Phân tích **Confusion Matrix**, **Feature Importance** và thí nghiệm mất cân bằng lớp.
