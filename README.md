# Dự đoán Mức độ Phổ biến & Điểm Đánh giá Trung bình của Sách (BookMLP)

Đồ án môn Học máy: Xây dựng mô hình Mạng nơ-ron đa tầng (MLP - PyTorch) dự đoán điểm đánh giá trung bình (`average_rating`) và mức độ phổ biến (`popularity_score`) của sách từ siêu dữ liệu Goodreads.

## 1. Cấu trúc thư mục
- `data/books.csv`: Tập dữ liệu Goodreads Books gốc.
- `src/preprocess.py`: Làm sạch dữ liệu, tạo đặc trưng, chia tập Train/Val/Test (70/15/15) và chuẩn hóa chống rò rỉ dữ liệu.
- `src/models.py`: Định nghĩa mô hình cơ sở (Linear Regression) và kiến trúc `BookMLP` (57 -> 64 -> 32 -> 1).
- `src/train.py`: Vòng lặp huấn luyện với Adam, MSELoss và Early Stopping.
- `src/evaluate.py`: Đánh giá trên tập Test (MSE, RMSE, MAE, $R^2$), xuất biểu đồ và top 10 mẫu lỗi lớn nhất.
- `app.py`: Ứng dụng web demo tương tác bằng Streamlit.

## 2. Hướng dẫn cài đặt & Chạy thực nghiệm
```bash
# Cài đặt thư viện
pip install -r requirements.txt

# Chạy từng giai đoạn
python src/preprocess.py
python src/train.py
python src/evaluate.py

# Khởi chạy ứng dụng web demo
streamlit run app.py
