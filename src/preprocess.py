"""Giai đoạn 1: Khám phá, làm sạch, trích xuất đặc trưng, chia tập và chuẩn hóa dữ liệu.

Tuân thủ nghiêm ngặt quy tắc chống rò rỉ dữ liệu (Data Leakage):
- Không đưa `ratings_count` vào tập đặc trưng đầu vào X.
- Chia tập Train (70%) - Validation (15%) - Test (15%) với random_state=42 trước khi fit.
- Chỉ gọi .fit() cho bộ gom nhóm danh mục hiếm, OneHotEncoder và StandardScaler trên tập Train.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
PUBLISHER_MIN_FREQ = 30
LANGUAGE_MIN_FREQ = 10

NUMERIC_COLS = [
    "num_pages",
    "text_reviews_count",
    "pub_year",
    "title_length",
    "num_authors",
]
CATEGORICAL_COLS = ["language_code", "publisher"]


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định hạt giống ngẫu nhiên cho random và numpy."""
    random.seed(seed)
    np.random.seed(seed)


def load_raw_data(csv_path: str | Path) -> tuple[pd.DataFrame, int]:
    """Đọc file CSV thô và chuẩn hóa tên cột.

    Returns:
        Tuple gồm DataFrame đã chuẩn hóa tên cột và số dòng lỗi định dạng bị bỏ qua.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {csv_path}")

    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        total_lines = sum(1 for _ in f) - 1  # Trừ dòng tiêu đề

    df = pd.read_csv(csv_path, on_bad_lines="skip")
    # Một số cột trong file Goodreads có khoảng trắng thừa (ví dụ: '  num_pages')
    df.columns = df.columns.str.strip()
    skipped_lines = max(0, total_lines - len(df))
    return df, skipped_lines


def clean_and_engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Làm sạch dữ liệu nhiễu và trích xuất các đặc trưng theo từng dòng (row-wise).

    Lưu ý: Chỉ trích xuất đặc trưng độc lập theo từng mẫu (không dùng thống kê toàn tập)
    để đảm bảo không xảy ra rò rỉ dữ liệu trước khi chia Train/Val/Test.
    """
    stats: dict[str, int] = {"raw_rows": len(df)}

    required_cols = [
        "bookID",
        "title",
        "authors",
        "average_rating",
        "language_code",
        "num_pages",
        "ratings_count",
        "text_reviews_count",
        "publication_date",
        "publisher",
    ]
    df_clean = df.dropna(subset=required_cols).copy()
    stats["after_dropna"] = len(df_clean)

    # Ép kiểu số an toàn
    numeric_raw = ["average_rating", "num_pages", "ratings_count", "text_reviews_count"]
    for col in numeric_raw:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_clean = df_clean.dropna(subset=numeric_raw).copy()

    # Loại bỏ dữ liệu nhiễu bất hợp lý
    invalid_pages_mask = df_clean["num_pages"] <= 0
    invalid_rating_mask = (df_clean["average_rating"] <= 0) | (df_clean["average_rating"] > 5.0)
    invalid_counts_mask = (df_clean["ratings_count"] < 0) | (df_clean["text_reviews_count"] < 0)

    stats["removed_num_pages_le_0"] = int(invalid_pages_mask.sum())
    stats["removed_invalid_rating"] = int(invalid_rating_mask.sum())
    stats["removed_negative_counts"] = int(invalid_counts_mask.sum())

    df_clean = df_clean[
        (~invalid_pages_mask) & (~invalid_rating_mask) & (~invalid_counts_mask)
    ].copy()

    # Trích xuất năm xuất bản bằng regex để không mất các ngày không hợp lệ như 11/31/2000
    extracted_year = df_clean["publication_date"].astype(str).str.extract(r"(\d{4})")[0]
    df_clean["pub_year"] = pd.to_numeric(extracted_year, errors="coerce")
    invalid_year_mask = df_clean["pub_year"].isna()
    stats["removed_invalid_year"] = int(invalid_year_mask.sum())
    df_clean = df_clean[~invalid_year_mask].copy()
    df_clean["pub_year"] = df_clean["pub_year"].astype(int)

    # Trích xuất đặc trưng văn bản & siêu dữ liệu
    df_clean["title"] = df_clean["title"].astype(str).str.strip()
    df_clean["authors"] = df_clean["authors"].astype(str).str.strip()
    df_clean["language_code"] = df_clean["language_code"].astype(str).str.strip()
    df_clean["publisher"] = df_clean["publisher"].astype(str).str.strip()

    df_clean["title_length"] = df_clean["title"].str.len()
    df_clean["num_authors"] = df_clean["authors"].str.split("/").str.len()

    # Tạo 2 biến mục tiêu hồi quy
    df_clean["popularity_score"] = np.log1p(df_clean["ratings_count"].astype(np.float64))

    df_clean = df_clean.reset_index(drop=True)
    stats["clean_rows"] = len(df_clean)
    return df_clean, stats


def split_dataset(
    df: pd.DataFrame, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia dữ liệu thành 3 tập độc lập: Train (70%) - Validation (15%) - Test (15%)."""
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed)
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def fit_preprocessor(
    train_df: pd.DataFrame,
    publisher_min_freq: int = PUBLISHER_MIN_FREQ,
    language_min_freq: int = LANGUAGE_MIN_FREQ,
) -> dict[str, Any]:
    """Fit bộ gom nhóm danh mục hiếm, OneHotEncoder và StandardScaler CHỈ trên tập Train."""
    # Kiểm tra an toàn tuyệt đối chống rò rỉ ratings_count
    assert "ratings_count" not in NUMERIC_COLS, "Rò rỉ dữ liệu: ratings_count không được nằm trong X!"
    assert "ratings_count" not in CATEGORICAL_COLS, "Rò rỉ dữ liệu: ratings_count không được nằm trong X!"

    pub_counts = train_df["publisher"].value_counts()
    frequent_publishers = sorted(pub_counts[pub_counts >= publisher_min_freq].index.tolist())

    lang_counts = train_df["language_code"].value_counts()
    frequent_languages = sorted(lang_counts[lang_counts >= language_min_freq].index.tolist())

    train_cat = pd.DataFrame(
        {
            "language_code": train_df["language_code"].where(
                train_df["language_code"].isin(frequent_languages), "Other"
            ),
            "publisher": train_df["publisher"].where(
                train_df["publisher"].isin(frequent_publishers), "Other"
            ),
        }
    )

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(train_cat[CATEGORICAL_COLS])

    scaler = StandardScaler()
    scaler.fit(train_df[NUMERIC_COLS].astype(np.float64))

    cat_feature_names = encoder.get_feature_names_out(CATEGORICAL_COLS).tolist()
    feature_names = NUMERIC_COLS + cat_feature_names

    return {
        "scaler": scaler,
        "encoder": encoder,
        "frequent_publishers": frequent_publishers,
        "frequent_languages": frequent_languages,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "feature_names": feature_names,
        "publisher_min_freq": publisher_min_freq,
        "language_min_freq": language_min_freq,
    }


def transform_features(df: pd.DataFrame, preprocessor: dict[str, Any]) -> np.ndarray:
    """Biến đổi DataFrame thành ma trận đặc trưng chuẩn hóa X (float32) bằng preprocessor đã fit."""
    freq_langs = set(preprocessor["frequent_languages"])
    freq_pubs = set(preprocessor["frequent_publishers"])

    df_num = df[preprocessor["numeric_cols"]].astype(np.float64)
    X_num = preprocessor["scaler"].transform(df_num)

    df_cat = pd.DataFrame(
        {
            "language_code": df["language_code"].astype(str).str.strip().where(
                df["language_code"].astype(str).str.strip().isin(freq_langs), "Other"
            ),
            "publisher": df["publisher"].astype(str).str.strip().where(
                df["publisher"].astype(str).str.strip().isin(freq_pubs), "Other"
            ),
        }
    )
    X_cat = preprocessor["encoder"].transform(df_cat[preprocessor["categorical_cols"]])

    X = np.hstack([X_num, X_cat]).astype(np.float32)
    return X


def run_preprocessing(
    raw_csv_path: str | Path = "data/books.csv",
    models_dir: str | Path = "outputs/models",
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline tiền xử lý Giai đoạn 1 và lưu artifact."""
    set_seed(RANDOM_SEED)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GIAI ĐOẠN 1: KHÁM PHÁ & TIỀN XỬ LÝ DỮ LIỆU (GOODREADS BOOKS)")
    print("=" * 70)

    df_raw, skipped_lines = load_raw_data(raw_csv_path)
    print(f"[1] Đọc dữ liệu từ '{raw_csv_path}':")
    print(f"    - Số dòng hợp lệ đọc được : {len(df_raw):,}")
    print(f"    - Số dòng lỗi CSV bỏ qua  : {skipped_lines}")
    print(f"    - Danh sách cột sau chuẩn hóa: {list(df_raw.columns)}")

    df_clean, clean_stats = clean_and_engineer_features(df_raw)
    print("\n[2] Làm sạch dữ liệu & tạo đặc trưng:")
    print(f"    - Loại bỏ num_pages <= 0        : {clean_stats['removed_num_pages_le_0']:,} dòng")
    print(f"    - Loại bỏ average_rating <= 0   : {clean_stats['removed_invalid_rating']:,} dòng")
    print(f"    - Loại bỏ counts < 0            : {clean_stats['removed_negative_counts']:,} dòng")
    print(f"    - Loại bỏ năm xuất bản lỗi      : {clean_stats['removed_invalid_year']:,} dòng")
    print(f"    - Tổng số mẫu sạch còn lại      : {clean_stats['clean_rows']:,} dòng")

    print("\n[3] Thống kê mô tả các biến số & mục tiêu (trước khi chuẩn hóa):")
    summary_cols = NUMERIC_COLS + ["average_rating", "ratings_count", "popularity_score"]
    print(df_clean[summary_cols].describe().round(3).to_string())

    train_df, val_df, test_df = split_dataset(df_clean, seed=RANDOM_SEED)
    print("\n[4] Chia tập dữ liệu độc lập (seed=42):")
    total = len(df_clean)
    print(f"    - Train      : {len(train_df):,} mẫu ({len(train_df) / total * 100:.2f}%)")
    print(f"    - Validation : {len(val_df):,} mẫu ({len(val_df) / total * 100:.2f}%)")
    print(f"    - Test       : {len(test_df):,} mẫu ({len(test_df) / total * 100:.2f}%)")

    preprocessor = fit_preprocessor(train_df)
    X_train = transform_features(train_df, preprocessor)
    X_val = transform_features(val_df, preprocessor)
    X_test = transform_features(test_df, preprocessor)

    assert not np.isnan(X_train).any() and not np.isnan(X_val).any() and not np.isnan(X_test).any()

    print("\n[5] Chuẩn hóa & Mã hóa (CHỈ fit trên Train):")
    print(
        f"    - Số lượng ngôn ngữ giữ lại (>= {LANGUAGE_MIN_FREQ} mẫu trên Train): "
        f"{len(preprocessor['frequent_languages'])} (+ nhóm 'Other')"
    )
    print(
        f"    - Số lượng nhà xuất bản giữ lại (>= {PUBLISHER_MIN_FREQ} mẫu trên Train): "
        f"{len(preprocessor['frequent_publishers'])} (+ nhóm 'Other')"
    )
    print(f"    - Chiều đặc trưng đầu vào D = {X_train.shape[1]}")
    print(f"      + X_train shape: {X_train.shape}")
    print(f"      + X_val   shape: {X_val.shape}")
    print(f"      + X_test  shape: {X_test.shape}")
    print("    - Xác nhận chống rò rỉ: 'ratings_count' KHÔNG nằm trong tập đặc trưng X.")

    test_meta_cols = [
        "bookID",
        "title",
        "authors",
        "language_code",
        "publisher",
        "num_pages",
        "pub_year",
        "text_reviews_count",
        "ratings_count",
        "average_rating",
        "popularity_score",
    ]

    processed_bundle = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_rating_train": train_df["average_rating"].to_numpy(dtype=np.float32),
        "y_rating_val": val_df["average_rating"].to_numpy(dtype=np.float32),
        "y_rating_test": test_df["average_rating"].to_numpy(dtype=np.float32),
        "y_pop_train": train_df["popularity_score"].to_numpy(dtype=np.float32),
        "y_pop_val": val_df["popularity_score"].to_numpy(dtype=np.float32),
        "y_pop_test": test_df["popularity_score"].to_numpy(dtype=np.float32),
        "feature_names": preprocessor["feature_names"],
        "test_meta": test_df[test_meta_cols].copy(),
    }

    scaler_path = models_dir / "scaler.pkl"
    data_path = models_dir / "processed_data.pkl"
    joblib.dump(preprocessor, scaler_path)
    joblib.dump(processed_bundle, data_path)

    print("\n[6] Lưu kết quả tiền xử lý:")
    print(f"    - Bộ chuẩn hóa & mã hóa : {scaler_path}")
    print(f"    - Dữ liệu đã chia & X/y : {data_path}")
    print("=" * 70)

    return processed_bundle


if __name__ == "__main__":
    # Đảm bảo chạy đúng từ thư mục gốc dự án
    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)
    run_preprocessing()
