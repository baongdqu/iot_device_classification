# Chuẩn hóa Macro F1 trên 27 nhãn (và thống kê bổ sung 18 nhãn có mặt)

## Quy ước chính

- Không gian nhãn thiết bị lấy từ `data_preprocessed/dataset_metadata.json` → `device_classes` (**27 nhãn**, mã hóa thành `0..26`) trên split 20 ngày (14 ngày Train + 3 ngày Validation).
- Macro F1, Macro Precision và Macro Recall là trung bình trên cả **27 nhãn**. Nhãn không xuất hiện trong `y_true` hoặc `y_pred` vẫn nằm trong trung bình và có F1/Precision/Recall bằng 0 (`zero_division=0`).
- Category-level dùng toàn bộ **9 nhãn** `category_classes` (mã hóa `0..8`).
- Logic dùng chung nằm ở `metrics_utils.py` và được gọi bởi `evaluate_all.py`, `tune_and_prune.py`, `experiment_imbalance.py`.

## Phân bố lớp trong 3 ngày Test cuối (16-10-10 → 16-10-12)

Trong 138,942 mẫu test có **18/27 nhãn** xuất hiện. **9 nhãn vắng mặt** (support = 0) nên đóng góp F1 = 0% vào Macro F1 27 nhãn:
`Blipcare Blood Pressure meter`, `IPhone`, `MacBook`, `MacBook/Iphone`, `PIX-STAR Photo-frame`, `TP-Link Day Night Cloud camera`, `TP-Link Smart plug`, `Withings Smart Baby Monitor`, `iHome`.

Vì vậy, đọc Macro F1 27 nhãn cần đi kèm:
1. **Macro F1 trên 27 nhãn** — quy ước chính, phản ánh cả lớp chưa xuất hiện trong giai đoạn test.
2. **Macro F1 trên 18 nhãn có mặt** — trung bình F1 chỉ trên các nhãn có support > 0 ở tập test, tiện so sánh mức độ nhận diện các thiết bị thực sự có lưu lượng trong 3 ngày test.
3. **F1 từng lớp** — ở `reports/per_class_f1_new_split.csv`; cả hai chuẩn được tổng hợp ở `reports/model_metrics_27_vs_18_classes.csv`.

## Ghi chú về Validation

- Tập Validation 3 ngày (16-10-07 → 16-10-09) có 165,478 mẫu sau lọc theo thiết bị xuất hiện ở Train; một số lớp cũng vắng mặt ở Validation. Các CSV validation dùng cùng quy ước 27 nhãn cố định.
- StandardScaler và LabelEncoders được fit trên 17 ngày Train+Val (1,034,229 mẫu). Do đó điểm Validation 3 ngày được dùng để chọn cấu hình/bộ đặc trưng nhưng không hoàn toàn độc lập ở bước chuẩn hóa; 3 ngày Test cuối (138,942 mẫu) hoàn toàn nằm ngoài mọi bước fit/tuning.

## Các lệnh tái tạo

```powershell
python preprocess.py
python tune_and_prune.py
python evaluate_all.py
python experiment_imbalance.py
```

Lưu ý: `experiment_imbalance.py` dùng `n_jobs=-1` cho XGBoost (thread) và `n_jobs=1` cho RandomForest để tương thích Windows sandbox; các thí nghiệm RF fit tuần tự.
