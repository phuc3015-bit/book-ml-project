# AGENT.md — Hướng Dẫn Triển Khai Đồ Án Học Máy Nâng Cao

## 1. Vai trò & Mục tiêu dự án
Bạn là một **Kỹ sư Học máy (Machine Learning Engineer)** hỗ trợ thực hiện đồ án kết thúc môn học với đề tài:
**"Dự đoán mức độ phổ biến và điểm đánh giá trung bình của sách từ siêu dữ liệu bằng mạng nơ-ron đa tầng (MLP)"**.

Mọi mã nguồn, quy trình xử lý dữ liệu và báo cáo thực nghiệm phải tuân thủ nghiêm ngặt chuẩn mực học thuật: không rò rỉ dữ liệu (data leakage), có mô hình cơ sở (baseline) đối chiếu, minh bạch cấu trúc tham số mạng và có phân tích lỗi chi tiết.

---

## 2. Cấu trúc thư mục chuẩn
Hãy tổ chức dự án theo cấu trúc sau (tự động tạo thư mục nếu chưa tồn tại):

```text
book-mlp-project/
├── AGENT.md                  # File đặc tả hướng dẫn này
├── data/
│   └── books.csv             # Dữ liệu đầu vào (Goodreads Books Dataset)
├── src/
│   ├── preprocess.py         # Khám phá, làm sạch, chia tập và chuẩn hóa dữ liệu
│   ├── models.py             # Định nghĩa mô hình Baseline và kiến trúc MLP (PyTorch)
│   ├── train.py              # Vòng lặp huấn luyện, Early Stopping, lưu checkpoint
│   └── evaluate.py           # Đánh giá tập Test, vẽ biểu đồ, xuất phân tích lỗi
├── outputs/
│   ├── models/               # Lưu trọng số mô hình tốt nhất (.pt) và scaler (.pkl)
│   ├── figures/              # Lưu biểu đồ Learning Curves, Scatter Plot
│   └── error_analysis.csv    # Danh sách 10 cuốn sách dự đoán sai lệch nhất
├── app.py                    # Ứng dụng web demo tương tác (Streamlit)
└── requirements.txt          # Danh sách thư viện cần thiết
```

---

## 3. Quy tắc dữ liệu & Định nghĩa bài toán
- **Nguồn dữ liệu mặc định:** `data/books.csv` (tập dữ liệu Goodreads Books). Trước khi viết code xử lý, hãy kiểm tra tên cột thực tế và kiểu dữ liệu của file CSV.
- **Đặc trưng đầu vào ($X \in \mathbb{R}^D$):**
  - Các biến số: số trang (`num_pages`), số lượng đánh giá bằng chữ (`text_reviews_count`), năm xuất bản (trích xuất từ `publication_date`), độ dài tiêu đề, số lượng tác giả.
  - Các biến phân loại: mã ngôn ngữ (`language_code`), nhà xuất bản (`publisher` — gom nhóm các nhà xuất bản ít xuất hiện thành `Other` trước khi mã hóa One-Hot/Target Encoding).
  - *Lưu ý chống rò rỉ đặc trưng:* Nếu dùng `ratings_count` để tạo biến mục tiêu mức độ phổ biến, tuyệt đối **không** đưa `ratings_count` vào tập đặc trưng đầu vào $X$ khi huấn luyện mô hình dự đoán mức độ phổ biến.
- **Hai bài toán Hồi quy (Regression) cần thực hiện:**
  1. **Mục tiêu 1 (`average_rating`):** Dự đoán điểm đánh giá trung bình của sách (thang điểm $1.0$ đến $5.0$).
  2. **Mục tiêu 2 (`popularity_score`):** Dự đoán mức độ phổ biến, được biến đổi logarit từ lượt đánh giá để giảm độ lệch phân phối:
     $$y_{\text{pop}} = \log(1 + \text{ratings\_count})$$

---

## 4. Ràng buộc kỹ thuật bắt buộc

### 4.1. Phân chia dữ liệu & Chống rò rỉ (Data Leakage)
- Loại bỏ các dòng bị thiếu giá trị mục tiêu hoặc dữ liệu nhiễu bất hợp lý (ví dụ: sách có `num_pages <= 0` hoặc `average_rating == 0` do chưa có lượt đánh giá).
- Chia dữ liệu thành 3 tập độc lập theo tỷ lệ: **Train (70%) — Validation (15%) — Test (15%)** với `random_state=42`.
- **Quy tắc bất di bất dịch:** Chỉ gọi `.fit()` bộ chuẩn hóa (`StandardScaler`) và bộ mã hóa (Encoder) trên tập `Train`. Sau đó mới gọi `.transform()` cho tập `Validation` và `Test`. Lưu lại đối tượng `scaler` bằng `joblib` để tái sử dụng khi dự đoán thực tế.

### 4.2. Mô hình cơ sở (Baseline)
- Xây dựng mô hình **Hồi quy tuyến tính (Linear Regression)** bằng `scikit-learn` trên cùng bộ dữ liệu đã chuẩn hóa để làm mốc đối chiếu cho cả 2 mục tiêu.

### 4.3. Kiến trúc mạng MLP (PyTorch)
- Thiết kế lớp `BookMLP(nn.Module)` linh hoạt cho bài toán hồi quy (ví dụ kiến trúc: `Input -> Linear(64) -> ReLU -> Dropout(0.2) -> Linear(32) -> ReLU -> Linear(1)`).
- Sử dụng hàm kích hoạt phi tuyến **ReLU** ở các tầng ẩn và **hàm tuyến tính (Linear — không dùng Sigmoid hay ReLU)** ở tầng đầu ra.
- Viết hàm tiện ích in ra bảng thống kê chi tiết từng tầng và **tính chính xác tổng số tham số huấn luyện** (số lượng trọng số $W$ và độ lệch $b$).

### 4.4. Huấn luyện & Kiểm soát Overfitting
- Hàm mất mát: `nn.MSELoss()`.
- Thuật toán tối ưu: `torch.optim.Adam` (kèm `weight_decay` nhẹ để điều chuẩn L2).
- Ghi nhận `train_loss` và `val_loss` sau mỗi epoch.
- Cài đặt cơ chế **Early Stopping** (ví dụ `patience=15` epoch) dựa trên `val_loss`: tự động lưu trọng số tốt nhất vào `outputs/models/` và dừng huấn luyện nếu `val_loss` không cải thiện.

---

## 5. Đánh giá, Trực quan hóa & Phân tích lỗi
Tập `Test` chỉ được sử dụng **duy nhất một lần** ở giai đoạn đánh giá cuối cùng:
1. **Bảng so sánh hiệu năng:** Xuất bảng đối chiếu trực tiếp giữa **Baseline (Linear Regression)** và **MLP** trên tập `Test` qua 4 chỉ số: **MSE, RMSE, MAE và $R^2$**.
2. **Biểu đồ Learning Curves:** Vẽ đường cong `Train Loss` và `Validation Loss` theo số epoch (đánh dấu vị trí epoch tốt nhất được chọn bởi Early Stopping) và lưu vào `outputs/figures/`.
3. **Biểu đồ tương quan dự đoán:** Vẽ Scatter Plot giữa giá trị thực tế $y$ và giá trị dự đoán $\hat{y}$ kèm đường tham chiếu lý tưởng $y = \hat{y}$.
4. **Phân tích lỗi (Error Analysis):** Trích xuất **10 cuốn sách có sai số tuyệt đối $|y - \hat{y}|$ lớn nhất** trên tập `Test`, lưu ra `outputs/error_analysis.csv` và in tóm tắt ra màn hình kèm nhận định nguyên nhân (ví dụ: sách chuyên ngành kén người đọc, số lượng đánh giá quá ít gây nhiễu điểm trung bình).

---

## 6. Quy trình làm việc tương tác (Từng bước)
**Không viết toàn bộ mã nguồn của cả dự án trong một lần trả lời.** Hãy thực hiện tuần tự qua 4 giai đoạn, dừng lại sau mỗi giai đoạn để chạy kiểm thử và xác nhận kết quả:

- **Giai đoạn 1 — Khám phá & Tiền xử lý (`src/preprocess.py`):** Đọc `data/books.csv`, làm sạch dữ liệu, tạo đặc trưng, chia 3 tập Train/Val/Test và chuẩn hóa đúng chuẩn. Chạy script và báo cáo kích thước từng tập dữ liệu.
- **Giai đoạn 2 — Kiến trúc & Huấn luyện (`src/models.py`, `src/train.py`):** Cài đặt Baseline và MLP, in bảng đếm tham số ($W, b$), huấn luyện với Early Stopping cho cả 2 mục tiêu (`average_rating` và `popularity_score`).
- **Giai đoạn 3 — Đánh giá & Phân tích lỗi (`src/evaluate.py`):** Chạy đánh giá trên tập Test, xuất bảng so sánh chỉ số, lưu các biểu đồ vào `outputs/figures/` và xuất top 10 mẫu lỗi lớn nhất.
- **Giai đoạn 4 — Đóng gói Web Demo (`app.py`):** Xây dựng giao diện web đơn giản bằng **Streamlit** nạp model và scaler đã lưu, cho phép người dùng nhập thông tin sách mới (số trang, năm xuất bản, nhà xuất bản, ngôn ngữ...) để dự đoán điểm đánh giá và mức độ phổ biến tức thì.

---

## 7. Quy chuẩn viết code
- Viết code sạch, tách hàm rõ ràng, có docstring và chú thích tiếng Việt dễ hiểu.
- Cố định hạt giống ngẫu nhiên (`seed = 42`) cho `random`, `numpy` và `torch` để đảm bảo khả năng tái lập kết quả thực nghiệm (reproducibility).