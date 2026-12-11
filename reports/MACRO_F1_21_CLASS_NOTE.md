# Chuẩn hóa Macro F1 trên 21 nhãn

## Quy ước

- Không gian nhãn thiết bị lấy từ `data_preprocessed/dataset_metadata.json` → `device_classes` (21 nhãn, mã hóa thành `0..20`).
- Macro F1 là trung bình F1 của cả 21 nhãn. Nhãn không xuất hiện trong `y_true` hoặc `y_pred` vẫn nằm trong trung bình và có F1 bằng 0 (`zero_division=0`).
- Benchmark và thí nghiệm mất cân bằng cũng dùng cùng danh sách nhãn khi tính Macro Precision và Macro Recall. Category-level tiếp tục dùng toàn bộ 8 nhãn category.
- Logic dùng chung nằm ở `metrics_utils.py` và được gọi bởi benchmark, tuning, imbalance experiment và notebook.

## Trạng thái sau khi chạy lại

Các script đã chạy xong và đã cập nhật các CSV trong `reports/`, các biểu đồ benchmark/tuning và `models/edge_model_metadata.json` theo chuẩn 21 nhãn. Các bảng/số ghi trực tiếp trong README, báo cáo Markdown, slide và phần văn bản notebook chưa được đồng bộ; chỉ dùng các CSV mới làm nguồn điểm số hiện tại.

Các lệnh để tạo lại các kết quả này từ thư mục gốc repo là:

```powershell
python evaluate_all.py
python tune_and_prune.py
python experiment_imbalance.py
```


