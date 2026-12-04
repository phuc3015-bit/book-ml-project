"""Giai đoạn 4: Ứng dụng Web Demo tương tác bằng Streamlit.

Nạp bộ tiền xử lý (outputs/models/scaler.pkl) và các mô hình đã huấn luyện
(BookMLP & Baseline Linear Regression) để dự đoán tức thì:
1. Điểm đánh giá trung bình (average_rating)
2. Mức độ phổ biến (popularity_score = log(1 + ratings_count))
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import BookMLP
from src.preprocess import transform_features

MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@st.cache_resource
def load_artifacts() -> dict[str, Any]:
    """Nạp scaler, encoder và các mô hình đã huấn luyện (cache trong phiên)."""
    scaler_path = MODELS_DIR / "scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy '{scaler_path}'. Hãy chạy src/preprocess.py trước."
        )

    preprocessor = joblib.load(scaler_path)
    device = torch.device("cpu")

    artifacts: dict[str, Any] = {
        "preprocessor": preprocessor,
        "baselines": {},
        "mlps": {},
    }

    for target in ("average_rating", "popularity_score"):
        base_path = MODELS_DIR / f"baseline_{target}.pkl"
        mlp_path = MODELS_DIR / f"mlp_{target}.pt"

        if base_path.exists():
            artifacts["baselines"][target] = joblib.load(base_path)

        if not mlp_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy '{mlp_path}'. Hãy chạy src/train.py trước."
            )

        ckpt = torch.load(mlp_path, map_location=device, weights_only=False)
        model = BookMLP(
            input_dim=ckpt["input_dim"],
            hidden_dims=tuple(ckpt["hidden_dims"]),
            dropout_rate=float(ckpt["dropout_rate"]),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        artifacts["mlps"][target] = model

    return artifacts


def predict_book_metrics(
    book_input: dict[str, Any], artifacts: dict[str, Any]
) -> dict[str, dict[str, float]]:
    """Biến đổi đặc trưng từ thông tin sách mới và dự đoán bằng BookMLP & Baseline."""
    title = str(book_input["title"]).strip()
    authors = str(book_input["authors"]).strip()

    row_df = pd.DataFrame(
        [
            {
                "num_pages": int(book_input["num_pages"]),
                "text_reviews_count": int(book_input["text_reviews_count"]),
                "pub_year": int(book_input["pub_year"]),
                "title_length": len(title) if title else 1,
                "num_authors": len([a for a in authors.split("/") if a.strip()]) or 1,
                "language_code": str(book_input["language_code"]).strip(),
                "publisher": str(book_input["publisher"]).strip(),
            }
        ]
    )

    X_scaled = transform_features(row_df, artifacts["preprocessor"])
    x_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    results: dict[str, dict[str, float]] = {}
    for target in ("average_rating", "popularity_score"):
        mlp_model: BookMLP = artifacts["mlps"][target]
        with torch.no_grad():
            mlp_pred = float(mlp_model(x_tensor).item())

        base_pred = float("nan")
        if target in artifacts["baselines"]:
            base_pred = float(artifacts["baselines"][target].predict(X_scaled)[0])

        results[target] = {
            "mlp": mlp_pred,
            "baseline": base_pred,
        }

    return results


def main() -> None:
    """Giao diện chính của ứng dụng Streamlit."""
    st.set_page_config(
        page_title="Dự đoán Đánh giá & Phổ biến Sách (MLP)",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 Dự đoán Điểm đánh giá & Mức độ phổ biến của Sách")
    st.caption(
        "Mô hình Mạng Nơ-ron Đa Tầng (BookMLP - PyTorch) huấn luyện trên Goodreads Books Dataset"
    )

    try:
        artifacts = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    preprocessor = artifacts["preprocessor"]
    language_options = sorted(preprocessor["frequent_languages"]) + ["Other"]
    publisher_options = sorted(preprocessor["frequent_publishers"]) + ["Other"]

    tab_predict, tab_eval = st.tabs(["🔮 Dự đoán sách mới", "📊 Kết quả đánh giá & Phân tích lỗi"])

    with tab_predict:
        st.subheader("Nhập siêu dữ liệu cuốn sách")

        with st.form("book_prediction_form"):
            col1, col2 = st.columns(2)

            with col1:
                title = st.text_input(
                    "Tên sách (Title)",
                    value="The Pragmatic Programmer: Your Journey to Mastery",
                    help="Độ dài tiêu đề (title_length) được tự động trích xuất từ tên sách.",
                )
                authors = st.text_input(
                    "Tác giả (Authors — ngăn cách nhiều tác giả bằng dấu '/')",
                    value="Andrew Hunt/David Thomas",
                    help="Số lượng tác giả (num_authors) được tính tự động theo dấu '/'.",
                )
                num_pages = st.number_input(
                    "Số trang (num_pages)",
                    min_value=1,
                    max_value=10000,
                    value=352,
                    step=1,
                )
                pub_year = st.number_input(
                    "Năm xuất bản (pub_year)",
                    min_value=1900,
                    max_value=2030,
                    value=1999,
                    step=1,
                )

            with col2:
                text_reviews_count = st.number_input(
                    "Số lượng bình luận chữ (text_reviews_count)",
                    min_value=0,
                    max_value=500000,
                    value=450,
                    step=1,
                )
                default_lang_idx = (
                    language_options.index("eng") if "eng" in language_options else 0
                )
                language_code = st.selectbox(
                    "Mã ngôn ngữ (language_code)",
                    options=language_options,
                    index=default_lang_idx,
                )
                publisher_choice = st.selectbox(
                    "Nhà xuất bản (publisher)",
                    options=publisher_options,
                    index=len(publisher_options) - 1,
                    help="Các nhà xuất bản ít xuất hiện được gom về nhóm 'Other'.",
                )
                custom_publisher = st.text_input(
                    "Hoặc nhập tên nhà xuất bản tùy chỉnh (nếu chọn 'Other')",
                    value="",
                    placeholder="Ví dụ: Addison-Wesley Professional",
                )

            submitted = st.form_submit_button("🚀 Dự đoán ngay", use_container_width=True)

        effective_publisher = (
            custom_publisher.strip()
            if (publisher_choice == "Other" and custom_publisher.strip())
            else publisher_choice
        )

        if submitted or "last_prediction" not in st.session_state:
            preds = predict_book_metrics(
                {
                    "title": title,
                    "authors": authors,
                    "num_pages": num_pages,
                    "pub_year": pub_year,
                    "text_reviews_count": text_reviews_count,
                    "language_code": language_code,
                    "publisher": effective_publisher,
                },
                artifacts,
            )
            st.session_state["last_prediction"] = preds

        preds = st.session_state["last_prediction"]
        mlp_rating = float(np.clip(preds["average_rating"]["mlp"], 1.0, 5.0))
        base_rating = float(np.clip(preds["average_rating"]["baseline"], 1.0, 5.0))
        mlp_pop = float(max(0.0, preds["popularity_score"]["mlp"]))
        base_pop = float(max(0.0, preds["popularity_score"]["baseline"]))
        est_ratings_count = int(round(max(0.0, np.expm1(mlp_pop))))

        st.divider()
        st.subheader("Kết quả dự đoán (BookMLP)")

        m1, m2, m3 = st.columns(3)
        m1.metric(
            label="⭐ Điểm đánh giá trung bình (1.0 - 5.0)",
            value=f"{mlp_rating:.2f} / 5.00",
            delta=f"So với Baseline: {mlp_rating - base_rating:+.3f}",
        )
        m2.metric(
            label="📈 Mức độ phổ biến (popularity_score)",
            value=f"{mlp_pop:.3f}",
            delta=f"So với Baseline: {mlp_pop - base_pop:+.3f}",
            help="y_pop = log(1 + ratings_count)",
        )
        m3.metric(
            label="👥 Ước lượng số lượt đánh giá",
            value=f"~{est_ratings_count:,} lượt",
            help="Quy đổi ngược từ popularity_score: exp(y_pop) - 1",
        )

        with st.expander("Chi tiết đặc trưng đã trích xuất & đối chiếu Baseline"):
            title_len = len(title.strip()) if title.strip() else 1
            n_authors = len([a for a in authors.split("/") if a.strip()]) or 1
            mapped_pub = (
                effective_publisher
                if effective_publisher in set(preprocessor["frequent_publishers"])
                else "Other"
            )
            st.write(
                {
                    "title_length": title_len,
                    "num_authors": n_authors,
                    "num_pages": int(num_pages),
                    "pub_year": int(pub_year),
                    "text_reviews_count": int(text_reviews_count),
                    "language_code": language_code,
                    "publisher_nhận_dạng": mapped_pub,
                    "BookMLP_average_rating_raw": round(preds["average_rating"]["mlp"], 4),
                    "Baseline_average_rating": round(preds["average_rating"]["baseline"], 4),
                    "BookMLP_popularity_score": round(preds["popularity_score"]["mlp"], 4),
                    "Baseline_popularity_score": round(preds["popularity_score"]["baseline"], 4),
                }
            )

    with tab_eval:
        st.subheader("Biểu đồ huấn luyện & Tương quan trên tập Test")
        col_fig1, col_fig2 = st.columns(2)
        with col_fig1:
            lc_rat = FIGURES_DIR / "learning_curve_average_rating.png"
            sc_rat = FIGURES_DIR / "scatter_average_rating.png"
            if lc_rat.exists():
                st.image(str(lc_rat), caption="Learning Curves — average_rating")
            if sc_rat.exists():
                st.image(str(sc_rat), caption="Scatter Plot — average_rating")
        with col_fig2:
            lc_pop = FIGURES_DIR / "learning_curve_popularity_score.png"
            sc_pop = FIGURES_DIR / "scatter_popularity_score.png"
            if lc_pop.exists():
                st.image(str(lc_pop), caption="Learning Curves — popularity_score")
            if sc_pop.exists():
                st.image(str(sc_pop), caption="Scatter Plot — popularity_score")

        err_path = OUTPUTS_DIR / "error_analysis.csv"
        if err_path.exists():
            st.subheader("Top 10 cuốn sách dự đoán sai lệch nhất (average_rating)")
            st.dataframe(pd.read_csv(err_path), use_container_width=True)


if __name__ == "__main__":
    main()
