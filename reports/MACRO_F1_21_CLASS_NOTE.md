# Chuẩn hóa Macro F1 theo không gian nhãn cố định

## Bản cập nhật hiện tại: 20 ngày Time-based Split (28 nhãn thiết bị)

- Không gian nhãn lấy từ `data_preprocessed/dataset_metadata.json` → `device_classes` (**28 nhãn**, mã hóa `0..27`) và `category_classes` (**9 nhãn**).
- Macro F1 là trung bình F1 của cả **28 nhãn**. Nhãn không xuất hiện trong `y_true` hoặc `y_pred` vẫn nằm trong trung bình và có F1 bằng `0` (`zero_division=0`).
- Trong 2 ngày Test (`16-10-11.csv`, `16-10-12.csv`), chỉ có **18/28 lớp** thực tế xuất hiện (`support > 0`). **10 lớp vắng mặt** (`Blipcare Blood Pressure meter`, `IPhone`, `MacBook`, `MacBook/Iphone`, `Nest Dropcam`, `PIX-STAR Photo-frame`, `TP-Link Day Night Cloud camera`, `TP-Link Smart plug`, `Withings Smart Baby Monitor`, `iHome`) đều nhận F1 = `0.00`, kéo điểm Macro F1 cố định 28 nhãn xuống đáng kể so với Macro F1 tính trên 18 lớp có mặt:
  - **Random Forest (Default):** `56.23%` (28 nhãn) vs `87.46%` (18 lớp có mặt).
  - **XGBoost (Default):** `55.59%` (28 nhãn) vs `86.47%` (18 lớp có mặt).
  - **Tuned Random Forest Full 15:** `55.37%` (28 nhãn) vs `86.13%` (18 lớp có mặt).
  - **Decision Tree (Default):** `54.99%` (28 nhãn) vs `85.54%` (18 lớp có mặt).
- Logic dùng chung nằm ở `metrics_utils.py` và được gọi bởi `evaluate_all.py`, `tune_and_prune.py` và `experiment_imbalance.py`.

## Ghi chú lịch sử: Benchmark 3 ngày cũ (21 nhãn)

- Ở lần chạy 3 ngày train cũ (`16-09-23` → `16-09-25`), `device_classes` có 21 nhãn và `category_classes` có 8 nhãn. Tên file này được giữ nguyên để không làm hỏng các liên kết cũ trong tài liệu lịch sử.

Các lệnh để tái tạo toàn bộ kết quả 20 ngày từ thư mục gốc repo:

```powershell
python preprocess.py
python evaluate_all.py
python tune_and_prune.py
python experiment_imbalance.py
```
