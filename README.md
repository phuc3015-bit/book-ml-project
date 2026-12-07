# Dự đoán mức độ phổ biến và điểm đánh giá trung bình của sách

Đồ án môn Học máy: Xây dựng mạng nơ-ron đa tầng (MLP bằng PyTorch) để dự đoán điểm đánh giá trung bình (`average_rating`) và mức độ phổ biến (`popularity_score = log(1 + ratings_count)`) của sách từ siêu dữ liệu Goodreads.

## Cấu trúc thư mục
- `data/books.csv`: Bộ dữ liệu Goodreads Books.
- `src/preprocess.py`: Làm sạch dữ liệu, trích xuất đặc trưng, chia tập Train/Val/Test (70/15/15) và chuẩn hóa.
- `src/models.py`: Định nghĩa mô hình Linear Regression (baseline) và mạng `BookMLP`.
- `src/train.py`: Huấn luyện mô hình với Adam, MSELoss và Early Stopping.
- `src/evaluate.py`: Đánh giá trên tập Test (MSE, RMSE, MAE, R2), vẽ biểu đồ và lưu top 10 mẫu sai số lớn nhất.
- `app.py`: Giao diện web demo bằng Streamlit.

## Cách chạy
```bash
pip install -r requirements.txt

python src/preprocess.py
python src/train.py
python src/evaluate.py

streamlit run app.py
```
