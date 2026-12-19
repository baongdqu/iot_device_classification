# BÁO CÁO RÀ SOÁT TOÀN DIỆN VÀ HOÀN THIỆN ĐỒ ÁN
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Cập nhật rà soát:** 19/12/2026 (sau khi train lại toàn bộ 20 ngày)

---

> Toàn bộ CSV trong `reports/` và các báo cáo Markdown chính đã được đồng bộ theo đợt huấn luyện **20 ngày Time-based Split (16 / 2 / 2 ngày, 28 nhãn thiết bị cố định)**.

## 1. Tóm tắt Kết quả Rà soát (Executive Summary)

Đồ án thực hiện **Đề tài số #18** (*IoT Device Identification from Network Traffic*):
- **Dữ liệu & Phân chia 20 ngày:**
  - **Train (16 ngày: `16-09-23` → `16-10-08`):** `983,062` mẫu (`13,544,056` gói tin). `StandardScaler` và `LabelEncoder` **chỉ fit trên tập Train**.
  - **Validation (2 ngày: `16-10-09`, `16-10-10`):** `103,386` mẫu (`901,179` gói tin).
  - **Test cuối (2 ngày: `16-10-11`, `16-10-12`):** `86,930` mẫu (`6,615,819` gói tin).
- **Không gian nhãn:** **28 nhãn thiết bị** (`18` lớp có mặt trong Test, `10` lớp `support = 0`) và **9 nhóm Category** (`8` nhóm có mặt trong Test).
- **Chiến lược triển khai kép (Dual-Deployment):**
  - **Edge:** `Decision Tree Top 8` (`1.34 MB` / `1,375.9 KiB`), Test cuối **95.67% Accuracy / 54.37% Macro F1 (28 nhãn)**.
  - **Server:** `Random Forest (Default)` dẫn đầu (**96.97% Acc / 56.23% Macro F1 28 nhãn / 87.46% trên 18 lớp có mặt**, `333.86 MB`); `XGBoost (Default)` gọn nhẹ (**7.32 MB**, **96.72% / 55.59% / 86.47%**).
- **Ứng dụng demo:** Dashboard **IoT Sentinel Guard** (`application/app.py`, `templates/index.html`) đã chuyển sang đọc động số lớp (`28`) và metric từ JSON/CSV.

---

## 2. Bảng Đối chiếu 13 Mục Tiêu chuẩn theo Đề cương NT120

| STT | Mục trong Đề cương | Trạng thái kỹ thuật | Vị trí lưu trữ & Đánh giá |
| :---: | :--- | :---: | :--- |
| **1** | **Giới thiệu & Phát biểu bài toán** | ✅ Hoàn thiện | `GIAI_DOAN_1...md`, `README.md` |
| **2** | **Khảo sát giải pháp liên quan** | ✅ Hoàn thiện | So sánh DPI vs Traffic Fingerprinting (Metadata-only) |
| **3** | **Thiết lập môi trường & Nạp dữ liệu** | ✅ Hoàn thiện | `requirements.txt`, đủ 20 ngày CSV, `List_Of_Devices.txt` |
| **4** | **Tiền xử lý & Trích xuất đặc trưng** | ✅ Hoàn thiện | `preprocess.py`: cửa sổ 10s, 15 đặc trưng, split 16/2/2 không leakage |
| **5** | **Phương pháp tiếp cận** | ✅ Hoàn thiện | 2 Baselines (Dummy, Logistic Regression) + 5 mô hình ML |
| **6** | **Thực nghiệm & Đánh giá kết quả** | ✅ Hoàn thiện | `evaluate_all.py`, `tune_and_prune.py`, `experiment_imbalance.py` |
| **7** | **Phân tích và Thảo luận** | ✅ Hoàn thiện | `GIAI_DOAN_2...md`, `DANH_GIA_CHAT_LUONG_MO_HINH.md` |
| **8** | **Kết luận & Hướng phát triển** | ✅ Hoàn thiện | `GIAI_DOAN_3...md` |
| **9** | **Đóng góp của thành viên** | ✅ Hoàn thiện | Nhóm 2 thành viên theo xác nhận giảng viên |
| **10**| **Tài liệu tham khảo** | ✅ Hoàn thiện | UNSW IEEE TMC 2019, scikit-learn, XGBoost |
| **11**| **Phụ lục: Ứng dụng thực tế** | ✅ Hoàn thiện | `application/` (Flask API động + Dashboard Chart.js) |
| **12**| **Checklist trước khi nộp** | ⚠️ Còn việc | Chạy lại test dashboard, cập nhật notebook `course/*.ipynb` & slide |
| **13**| **Chuẩn bị Thuyết trình** | ⚠️ Cần đồng bộ | Cập nhật số liệu 20 ngày / 28 lớp vào `slides/` |

---

## 3. Cập nhật sau đợt huấn luyện 20 ngày

### 3.1 Kết quả Feature Pruning & Tuning
- **Validation (`16-10-09`, `16-10-10`):** `Decision Tree Top 8` đạt **97.72% Accuracy / 53.35% Macro F1 (28)**; `Random Forest Top 8` đạt **97.87% / 54.77%**.
- **Test cuối (`16-10-11`, `16-10-12`):**
  - `Tuned Random Forest Full 15`: **97.02% Accuracy / 55.37% Macro F1 (28) / 86.13% (18 có mặt)** (`508.39 MB`).
  - `Tuned Decision Tree Full 15`: **96.22% / 53.64%** (`1.39 MB`).
  - `Tuned Decision Tree Top 8 Edge`: **95.67% / 54.37%** (`1.34 MB`).
- **Top 8 đặc trưng mới** (`reports/feature_importance_train.csv`): `size_max`, `size_min`, `size_mean`, `has_http_https`, `size_std`, `byte_rate`, `tcp_ratio`, `udp_ratio`.
- **Dọn dẹp artifact cũ:** Đã xóa `models/random_forest_tuned_fit_23_24.joblib` và `models/decision_tree_tuned_fit_23_24.joblib`; đã thêm 4 file model `>100 MB` vào `.gitignore`.

### 3.2 Giao diện Dashboard & Tài liệu
- `application/app.py` và `application/templates/index.html` đọc động metadata/CSV, không còn hardcode 21 lớp hay thông số cũ.
- `README.md`, `GIAI_DOAN_1...md`, `GIAI_DOAN_2...md`, `GIAI_DOAN_3...md`, `DANH_GIA_CHAT_LUONG_MO_HINH.md`, và `reports/MACRO_F1_21_CLASS_NOTE.md` đã được cập nhật đồng bộ theo kết quả 20 ngày.

---

## 4. Các Việc Còn Lại Trước Khi Nộp Bài

1. **Kiểm tra chạy thử Dashboard:** Chạy `cd application && python app.py`, xác nhận dropdown hiển thị đúng **28 lớp thiết bị** và số liệu mới.
2. **Đồng bộ Notebook & Slide:** Cập nhật số liệu/text trong `course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb` và `slides/` nếu nộp kèm trong bộ báo cáo.
3. **Thuyết minh rõ 28 nhãn vs 18 lớp có mặt:** Nêu rõ 10 lớp có `support = 0` trong 2 ngày Test `16-10-11`, `16-10-12` khiến Macro F1 cố định 28 nhãn là `56.23%` trong khi Macro F1 trên 18 lớp thực tế có mặt là `87.46%` (Random Forest).
4. **Dọn comment cũ (tùy chọn):** Cập nhật 2 dòng comment cũ ở `evaluate_all.py:65` và `experiment_imbalance.py:5`.
