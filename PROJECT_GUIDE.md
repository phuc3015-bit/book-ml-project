# Giải thích chi tiết đồ án: Dự đoán Đánh giá & Mức độ Phổ biến của Sách (BookMLP)

Tài liệu này đi sâu vào từng file mã nguồn, công thức toán học, cấu trúc dữ liệu và các câu hỏi thường gặp khi bảo vệ đồ án.

---

## 1. Kiến trúc tổng thể & Luồng dữ liệu

```mermaid
flowchart LR
    A["data/books.csv<br/>(11.123 dòng thô)"] --> B["src/preprocess.py<br/>Làm sạch + Feature + Chia 70/15/15"]
    B --> C["outputs/models/processed_data.pkl<br/>(X_train, X_val, X_test, y)"]
    B --> D["outputs/models/scaler.pkl<br/>(StandardScaler + OneHotEncoder)"]
    C --> E["src/train.py<br/>Baseline + BookMLP + Early Stopping"]
    E --> F["outputs/models/<br/>baseline_*.pkl, mlp_*.pt, history_*.pkl"]
    C --> G["src/evaluate.py<br/>Đánh giá Test + Vẽ biểu đồ + Top 10 lỗi"]
    F --> G
    G --> H["outputs/figures/*.png<br/>outputs/error_analysis*.csv"]
    D --> I["app.py<br/>Streamlit Web Demo"]
    F --> I
```

---

## 2. Chi tiết File 1: `src/preprocess.py`

Mục tiêu của file này là biến file CSV thô thành ma trận số học chuẩn hóa $X \in \mathbb{R}^{N \times 57}$ và hai vector nhãn $y_{\text{rating}}, y_{\text{pop}}$, đồng thời **tuyệt đối không để xảy ra rò rỉ dữ liệu (data leakage)**.

### 2.1. Đọc dữ liệu — `load_raw_data()`
- File Goodreads có **4 dòng lỗi định dạng CSV** (do dấu phẩy trong tên sách/tác giả không được bao ngoặc chuẩn), nên dùng `pd.read_csv(..., on_bad_lines="skip")` để bỏ qua thay vì crash chương trình.
- Cột số trang trong file gốc có khoảng trắng thừa (`"  num_pages"`), nên chạy `df.columns = df.columns.str.strip()` để chuẩn hóa tên cột.

### 2.2. Làm sạch & Tạo đặc trưng — `clean_and_engineer_features()`
Chỉ xử lý độc lập theo **từng dòng (row-wise)**, không tính trung bình/tần suất trên toàn tập:
1. **Ép kiểu & lọc nhiễu:**
   - Bỏ dòng thiếu giá trị ở các cột bắt buộc.
   - Loại `num_pages <= 0` (76 dòng — sách không thể có 0 trang, thường là audiobook hoặc dữ liệu lỗi).
   - Loại `average_rating <= 0` hoặc `> 5.0` (25 dòng — sách chưa có đánh giá hoặc ngoài thang điểm 1–5).
   - Còn lại **11.022 mẫu sạch**.
2. **Trích xuất đặc trưng mới:**
   - `pub_year`: Dùng regex `(\d{4})` rút năm 4 chữ số từ `publication_date`. Cách này tránh lỗi của `pd.to_datetime()` khi gặp các ngày không tồn tại trong file Goodreads (ví dụ `11/31/2000`).
   - `title_length`: Độ dài chuỗi tên sách (`len(title)`).
   - `num_authors`: Trong Goodreads nhiều tác giả được nối bằng dấu `/` (vd: `"J.K. Rowling/Mary GrandPré"`), nên tách theo `/` để đếm.
3. **Tạo biến mục tiêu thứ 2:**
   $$y_{\text{pop}} = \ln(1 + \text{ratings\_count})$$
   - Cài đặt bằng `np.log1p(ratings_count)`. Dùng `1 + x` để không bị lỗi $\ln(0) = -\infty$ khi `ratings_count == 0`.
   - `ratings_count` có độ lệch cực lớn (từ `0` đến `4.597.666`, độ lệch chuẩn `113.000`). Sau khi lấy `log1p`, giá trị nằm gọn trong `[0, 15.34]` (trung bình `6.64`), giúp gradient khi huấn luyện MLP ổn định hơn rất nhiều.

### 2.3. Chia tập — `split_dataset()`
Gọi `train_test_split` 2 lần với `random_state=42`:
- Lần 1: tách `70% Train` (**7.715** mẫu) và `30% temp`.
- Lần 2: chia đôi `temp` thành `15% Validation` (**1.653** mẫu) và `15% Test` (**1.654** mẫu).

### 2.4. Chuẩn hóa & Mã hóa chống rò rỉ — `fit_preprocessor()` và `transform_features()`
> [!IMPORTANT]
> Cả 3 bước: **đếm tần suất nhãn phổ biến**, **OneHotEncoder**, và **StandardScaler** đều **chỉ `.fit()` trên `train_df`**. Tập Validation và Test chỉ đi qua `.transform()`.

- **Gom nhóm nhãn hiếm:**
  - `language_code`: giữ các ngôn ngữ xuất hiện $\ge 10$ lần trên Train (**8 ngôn ngữ**) + 1 nhóm `Other` → **9 cột One-Hot**.
  - `publisher`: giữ các NXB xuất hiện $\ge 30$ lần trên Train (**42 NXB**) + 1 nhóm `Other` → **43 cột One-Hot**.
  - Mục đích: tránh tạo hàng nghìn cột thưa (sparse) gây overfitting cho MLP.
- **Chuẩn hóa Z-score (`StandardScaler`) cho 5 biến số:**
  $$x' = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
  Vì `pub_year` cỡ ~2000, `text_reviews_count` lên tới hàng chục nghìn còn `num_authors` chỉ 1–3, chuẩn hóa đưa tất cả về cùng thang đo để gradient descent hội tụ nhanh.
- **Ghép ma trận (`np.hstack`):**
  $$5 \text{ (biến số)} + 9 \text{ (ngôn ngữ)} + 43 \text{ (NXB)} = \mathbf{57 \text{ đặc trưng}}$$
- Lưu 2 file:
  - `outputs/models/scaler.pkl`: chứa `scaler`, `encoder`, danh sách nhãn phổ biến (dùng lại ở `app.py`).
  - `outputs/models/processed_data.pkl`: chứa `X_train/val/test`, `y_rating_*`, `y_pop_*`, và `test_meta` (thông tin tên sách/tác giả của tập Test để làm phân tích lỗi).

---

## 3. Chi tiết File 2: `src/models.py`

### 3.1. Mô hình cơ sở — `build_baseline_model()`
Sử dụng `LinearRegression()` của `scikit-learn`:
$$\hat{y} = w^T x + b = \sum_{j=1}^{57} w_j x_j + b$$
Tìm nghiệm tối ưu trực tiếp theo phương pháp bình phương tối thiểu (OLS). Dùng để trả lời câu hỏi: *"Mạng nơ-ron có thực sự học được mối quan hệ phi tuyến tốt hơn đường thẳng tuyến tính hay không?"*

### 3.2. Kiến trúc mạng `BookMLP`
Kiến trúc mặc định `hidden_dims=(64, 32)`, `dropout_rate=0.2`:

```text
Input x (57)
   │
   ▼
Linear(57 -> 64)   :  h1 = ReLU(W1·x + b1)
   │
   ▼
Dropout(p=0.2)     :  Tắt ngẫu nhiên 20% phần tử của h1 lúc train
   │
   ▼
Linear(64 -> 32)   :  h2 = ReLU(W2·h1 + b2)
   │
   ▼
Linear(32 -> 1)    :  y_hat = W3·h2 + b3   (Tuyến tính, KHÔNG dùng ReLU/Sigmoid)
```

- **Tại sao tầng ẩn dùng ReLU** ($\text{ReLU}(z) = \max(0, z)$)? Tạo tính phi tuyến cho mạng và tránh hiện tượng tiêu biến đạo hàm (vanishing gradient) như Sigmoid/Tanh.
- **Tại sao tầng ra KHÔNG dùng Sigmoid hay ReLU?** Đây là bài toán hồi quy dự đoán giá trị thực liên tục. Nếu dùng Sigmoid đầu ra bị bó trong $(0, 1)$; nếu dùng ReLU có thể gây "chết nơ-ron" khi đầu ra âm lúc mới khởi tạo.
- **`squeeze(-1)` ở `forward()`:** Biến tensor đầu ra từ shape `(batch_size, 1)` thành `(batch_size,)` để khớp hoàn toàn với vector nhãn `batch_y` khi tính `MSELoss`.

### 3.3. Cách tính tổng số tham số — `count_and_print_model_parameters()`
Mỗi tầng `Linear(in, out)` có $W \in \mathbb{R}^{\text{out} \times \text{in}}$ và $b \in \mathbb{R}^{\text{out}}$:

| Tầng | Hình dạng | Trọng số $W$ | Độ lệch $b$ | Tổng |
| :--- | :--- | ---: | ---: | ---: |
| `[1] Linear` | `57 -> 64` | $57 \times 64 = 3.648$ | $64$ | $3.712$ |
| `[2] ReLU` | — | $0$ | $0$ | $0$ |
| `[3] Dropout` | `p=0.2` | $0$ | $0$ | $0$ |
| `[4] Linear` | `64 -> 32` | $64 \times 32 = 2.048$ | $32$ | $2.080$ |
| `[5] ReLU` | — | $0$ | $0$ | $0$ |
| `[6] Linear` | `32 -> 1` | $32 \times 1 = 32$ | $1$ | $33$ |
| **Tổng cộng** | | **5.728** | **97** | **5.825** |

---

## 4. Chi tiết File 3: `src/train.py`

Chịu trách nhiệm huấn luyện riêng 2 bộ mô hình (cho `average_rating` và `popularity_score`) **chỉ dùng Train và Validation**, hoàn toàn không đụng tới Test.

### 4.1. Cố định ngẫu nhiên — `set_seed()`
Cố định seed `42` cho `random`, `numpy`, `torch` và cả `torch.Generator` của `DataLoader` (dùng khi `shuffle=True`), đảm bảo mỗi lần chạy lại đều cho ra đúng một kết quả.

### 4.2. Vòng lặp huấn luyện — `train_mlp_for_target()`
Các siêu tham số chính: `BATCH_SIZE = 64`, `MAX_EPOCHS = 200`, `LEARNING_RATE = 1e-3`, `WEIGHT_DECAY = 1e-4`, `PATIENCE = 15`.

Trong mỗi **epoch**, có 2 pha rõ rệt:
1. **Pha Train (`model.train()` — bật Dropout):**
   - Duyệt từng mini-batch 64 mẫu từ `DataLoader`.
   - `optimizer.zero_grad()`: Xóa gradient cũ (PyTorch mặc định cộng dồn gradient nếu không xóa).
   - `preds = model(batch_x)`: Lan truyền xuôi (forward pass).
   - `loss = criterion(preds, batch_y)`: Tính hàm mất mát MSE trên batch:
     $$\mathcal{L}_{\text{MSE}} = \frac{1}{B} \sum_{i=1}^{B} (y_i - \hat{y}_i)^2$$
   - `loss.backward()`: Lan truyền ngược (backpropagation) tính đạo hàm $\nabla_\theta \mathcal{L}$.
   - `optimizer.step()`: Cập nhật trọng số theo thuật toán **Adam** kèm **L2 regularization (`weight_decay = 1e-4`)** để phạt các trọng số quá lớn.
   - `running_loss += loss.item() * batch_len`: Nhân lại với kích thước batch rồi chia tổng số mẫu để tính đúng trung bình toàn tập (vì batch cuối thường nhỏ hơn 64 mẫu).
2. **Pha Validation (`model.eval()` + `with torch.no_grad():`):**
   - `model.eval()` tắt Dropout để dự đoán ổn định.
   - `torch.no_grad()` tắt tính toán đồ thị gradient giúp nhanh hơn và tiết kiệm RAM.
   - Tính `epoch_val_loss` trên toàn bộ 1.653 mẫu Validation.

### 4.3. Cơ chế Early Stopping & Checkpoint
- Nếu `epoch_val_loss < best_val_loss - 1e-6`:
  - Cập nhật `best_val_loss`, `best_epoch`, reset bộ đếm `no_improve_count = 0`.
  - Lưu trọng số `model.state_dict()` cùng siêu tham số kiến trúc (`input_dim`, `hidden_dims`, `dropout_rate`) vào `outputs/models/mlp_<target>.pt`.
- Ngược lại: tăng `no_improve_count += 1`. Khi đạt `PATIENCE = 15` epoch liên tiếp không cải thiện thì dừng vòng lặp.
- Sau khi dừng, nạp lại checkpoint tốt nhất và lưu lịch sử `train_losses`, `val_losses`, `best_epoch` vào `history_<target>.pkl` để vẽ biểu đồ Learning Curves.

**Kết quả dừng thực tế:**
- `average_rating`: dừng ở epoch **51**, chọn trọng số tốt nhất tại epoch **36** (`Val MSE = 0.0737`).
- `popularity_score`: dừng ở epoch **102**, chọn trọng số tốt nhất tại epoch **87** (`Val MSE = 0.8048`).

---

## 5. Chi tiết File 4: `src/evaluate.py`

Tập **Test (1.654 mẫu)** chỉ được dùng duy nhất ở file này để đánh giá khách quan khả năng tổng quát hóa.

### 5.1. 4 chỉ số đánh giá — `compute_regression_metrics()`
- **MSE** (Mean Squared Error): $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ — phạt nặng các sai số lớn (outlier).
- **RMSE** (Root MSE): $\sqrt{\text{MSE}}$ — cùng đơn vị với biến mục tiêu $y$ (dễ diễn giải hơn MSE).
- **MAE** (Mean Absolute Error): $\frac{1}{n}\sum |y_i - \hat{y}_i|$ — sai số tuyệt đối trung bình, ít nhạy cảm với outlier hơn RMSE.
- **$R^2$** (Hệ số xác định): $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ — tỷ lệ phương sai của dữ liệu mà mô hình giải thích được ($R^2 = 0$ tương đương đoán bằng trung bình $\bar{y}$, $R^2 = 1$ là dự đoán hoàn hảo).

### 5.2. Bảng kết quả thực tế trên tập Test & Cách diễn giải

| Mục tiêu | Mô hình | MSE | RMSE | MAE | $R^2$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `average_rating` | Linear Regression | 0.0878 | 0.2962 | 0.2147 | 0.0688 |
| `average_rating` | **BookMLP** | **0.0841** | **0.2901** | **0.2088** | **0.1073** |
| `popularity_score` | Linear Regression | 5.2008 | 2.2805 | 1.8431 | 0.3081 |
| `popularity_score` | **BookMLP** | **0.8016** | **0.8953** | **0.6661** | **0.8934** |

- **Diễn giải bài toán 1 (`average_rating`):**
  - Sai số trung bình MAE ~ `0.21` sao là nhỏ, nhưng $R^2$ chỉ ~`0.107`.
  - Nguyên nhân: độ lệch chuẩn của `average_rating` vốn rất nhỏ (`0.296`, đa số sách tập trung quanh `3.7 – 4.2`), và điểm hay/dở của sách phụ thuộc chủ yếu vào **nội dung, văn phong, cảm nhận độc giả** chứ không phải số trang hay năm xuất bản. Dù vậy, MLP vẫn cải thiện $R^2$ từ `6.9%` lên `10.7%` so với Linear Regression.
- **Diễn giải bài toán 2 (`popularity_score`):**
  - MLP vượt trội hoàn toàn Baseline ($R^2$ từ `0.308` lên `0.893`, RMSE giảm hơn 2.5 lần).
  - Nguyên nhân: `text_reviews_count` và $\log(1 + \text{ratings\_count})$ có quan hệ **phi tuyến dạng đường cong logarit**; Linear Regression cố khớp bằng đường thẳng nên sai số rất lớn, còn MLP với ReLU xấp xỉ đường cong này rất tốt.

### 5.3. Biểu đồ & Phân tích lỗi
- **`plot_learning_curves()`:** Vẽ `Train Loss` và `Val Loss` theo epoch, kẻ đường đứt nét đỏ tại `Best Epoch` để kiểm chứng mô hình hội tụ và chưa bị overfit nặng.
- **`plot_prediction_scatter()`:** Vẽ thực tế $y$ (trục ngang) vs dự đoán $\hat{y}$ (trục dọc) kèm đường lý tưởng $y = \hat{y}$ để so trực quan độ bám sát giữa Baseline và BookMLP.
- **`build_error_analysis_table()`:** Sắp xếp giảm dần theo $|y - \hat{y}|$, lưu 10 cuốn sai nhất ra `outputs/error_analysis.csv`. Thực tế cho thấy **8/10 cuốn** có `ratings_count < 30` (nhiều cuốn chỉ 1–3 lượt đánh giá nên điểm rơi cực trị 1.0 hoặc 5.0), trong khi mô hình dự đoán an toàn quanh ~3.9.

---

## 6. Chi tiết File 5: `app.py`

- **`load_artifacts()`:** Dùng `@st.cache_resource` để chỉ nạp `scaler.pkl`, `baseline_*.pkl` và `mlp_*.pt` **1 lần duy nhất** khi khởi động app (tránh nạp lại mỗi lần người dùng bấm nút).
- **`predict_book_metrics()`:**
  - Từ input người dùng tạo 1 dòng `DataFrame` đúng định dạng, gọi lại đúng hàm `transform_features()` từ `src/preprocess.py` với `scaler.pkl` đã fit sẵn trên Train.
  - Chạy qua `BookMLP` (trong `with torch.no_grad():`) và `Baseline`.
- **Hậu xử lý hiển thị trong `main()`:**
  - Cắt ngưỡng điểm trung bình về `[1.0, 5.0]` bằng `np.clip`.
  - Quy đổi ngược từ `popularity_score` sang số lượt đánh giá ước lượng:
    $$\widehat{\text{ratings\_count}} = \text{expm1}(\hat{y}_{\text{pop}}) = e^{\hat{y}_{\text{pop}}} - 1$$

---

## 7. Các câu hỏi giảng viên hay hỏi khi bảo vệ

1. **Tại sao phải chia 3 tập Train / Validation / Test mà không chỉ chia Train / Test?**
   - Vì ta dùng tập **Validation** để theo dõi `val_loss` và quyết định thời điểm **Early Stopping** (chọn checkpoint tốt nhất). Nếu dùng tập Test để chọn epoch tốt nhất thì tập Test đã bị "nhìn thấy" gián tiếp, làm kết quả đánh giá cuối cùng bị lạc quan giả tạo.

2. **Nếu chỉ fit `StandardScaler` trên toàn bộ dữ liệu trước khi chia Train/Test thì sao?**
   - Sẽ gây **Data Leakage**: giá trị trung bình $\mu$ và độ lệch chuẩn $\sigma$ của tập Test bị lọt vào quá trình huấn luyện. Tương tự, việc chọn 42 NXB phổ biến cũng chỉ được đếm trên tập Train.

3. **Tại sao $R^2$ của `average_rating` chỉ đạt ~0.107? Mô hình có bị lỗi không?**
   - Không bị lỗi. Bản chất điểm đánh giá sách phụ thuộc lớn vào nội dung và trải nghiệm đọc — những thông tin không có trong siêu dữ liệu số trang/NXB/năm xuất bản. Ngoài ra phân phối `average_rating` rất hẹp (chủ yếu 3.7–4.2) và nhiều sách ít lượt đánh giá bị nhiễu mạnh.

4. **Tại sao `popularity_score` lại đạt $R^2 = 0.893$ rất cao? Có bị rò rỉ dữ liệu từ `text_reviews_count` không?**
   - *(Câu hỏi ăn điểm nếu trả lời thẳng thắn)*: `ratings_count` đã bị loại khỏi $X$, nhưng `text_reviews_count` (số bình luận chữ) có tương quan phi tuyến rất mạnh với `ratings_count` vì người viết review thường cũng để lại rating. Do đó, mô hình hiện tại phù hợp với kịch bản **dự đoán sau khi sách đã ra mắt** (đã có lượt bình luận); còn nếu muốn dự đoán **trước khi xuất bản**, cần loại bỏ `text_reviews_count` (khi đó $R^2$ sẽ giảm mạnh vì chỉ còn siêu dữ liệu tĩnh).

5. **Tại sao dùng MSELoss và Adam? Dropout hoạt động thế nào lúc đánh giá?**
   - `MSELoss` là hàm mất mát chuẩn cho hồi quy (khả vi trơn, đạo hàm tuyến tính theo sai số). `Adam` tự điều chỉnh tốc độ học theo từng tham số nhờ momentum bậc 1 và bậc 2 nên hội tụ nhanh hơn SGD thường. Lúc đánh giá (`model.eval()`), Dropout bị tắt (giữ 100% nơ-ron) để đầu ra cố định và chính xác nhất.
