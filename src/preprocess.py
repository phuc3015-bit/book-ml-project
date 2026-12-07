"""Tiền xử lý dữ liệu Goodreads: làm sạch, trích xuất đặc trưng, chia tập và chuẩn hóa."""

import os
import random
from pathlib import Path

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


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)


def load_raw_data(csv_path):
    """Đọc file CSV gốc và xử lý tên cột có khoảng trắng thừa."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {csv_path}")

    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        total_lines = sum(1 for _ in f) - 1

    df = pd.read_csv(csv_path, on_bad_lines="skip")
    df.columns = df.columns.str.strip()
    skipped_lines = max(0, total_lines - len(df))
    return df, skipped_lines


def clean_and_engineer_features(df):
    """Lọc các dòng nhiễu và tạo thêm các đặc trưng cơ bản theo từng mẫu."""
    stats = {"raw_rows": len(df)}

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

    numeric_raw = ["average_rating", "num_pages", "ratings_count", "text_reviews_count"]
    for col in numeric_raw:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_clean = df_clean.dropna(subset=numeric_raw).copy()

    # Loại bỏ các mẫu có giá trị không hợp lệ
    invalid_pages = df_clean["num_pages"] <= 0
    invalid_rating = (df_clean["average_rating"] <= 0) | (df_clean["average_rating"] > 5.0)
    invalid_counts = (df_clean["ratings_count"] < 0) | (df_clean["text_reviews_count"] < 0)

    stats["removed_num_pages_le_0"] = int(invalid_pages.sum())
    stats["removed_invalid_rating"] = int(invalid_rating.sum())
    stats["removed_negative_counts"] = int(invalid_counts.sum())

    df_clean = df_clean[(~invalid_pages) & (~invalid_rating) & (~invalid_counts)].copy()

    # Dùng regex lấy năm xuất bản để tránh lỗi parse ở một số ngày không hợp lệ (vd: 11/31/2000)
    extracted_year = df_clean["publication_date"].astype(str).str.extract(r"(\d{4})")[0]
    df_clean["pub_year"] = pd.to_numeric(extracted_year, errors="coerce")
    invalid_year = df_clean["pub_year"].isna()
    stats["removed_invalid_year"] = int(invalid_year.sum())
    df_clean = df_clean[~invalid_year].copy()
    df_clean["pub_year"] = df_clean["pub_year"].astype(int)

    for col in ("title", "authors", "language_code", "publisher"):
        df_clean[col] = df_clean[col].astype(str).str.strip()

    df_clean["title_length"] = df_clean["title"].str.len()
    df_clean["num_authors"] = df_clean["authors"].str.split("/").str.len()

    # Biến mục tiêu mức độ phổ biến theo thang log để giảm độ lệch
    df_clean["popularity_score"] = np.log1p(df_clean["ratings_count"].astype(np.float64))

    df_clean = df_clean.reset_index(drop=True)
    stats["clean_rows"] = len(df_clean)
    return df_clean, stats


def split_dataset(df, seed=RANDOM_SEED):
    """Chia dữ liệu theo tỷ lệ 70% Train, 15% Validation, 15% Test."""
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed)
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def fit_preprocessor(
    train_df,
    publisher_min_freq=PUBLISHER_MIN_FREQ,
    language_min_freq=LANGUAGE_MIN_FREQ,
):
    """Fit bộ gom nhóm nhãn hiếm, OneHotEncoder và StandardScaler trên tập Train."""
    assert "ratings_count" not in NUMERIC_COLS and "ratings_count" not in CATEGORICAL_COLS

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


def transform_features(df, preprocessor):
    """Chuyển DataFrame thành ma trận đặc trưng đã chuẩn hóa (float32)."""
    freq_langs = set(preprocessor["frequent_languages"])
    freq_pubs = set(preprocessor["frequent_publishers"])

    df_num = df[preprocessor["numeric_cols"]].astype(np.float64)
    X_num = preprocessor["scaler"].transform(df_num)

    lang_series = df["language_code"].astype(str).str.strip()
    pub_series = df["publisher"].astype(str).str.strip()
    df_cat = pd.DataFrame(
        {
            "language_code": lang_series.where(lang_series.isin(freq_langs), "Other"),
            "publisher": pub_series.where(pub_series.isin(freq_pubs), "Other"),
        }
    )
    X_cat = preprocessor["encoder"].transform(df_cat[preprocessor["categorical_cols"]])

    return np.hstack([X_num, X_cat]).astype(np.float32)


def run_preprocessing(raw_csv_path="data/books.csv", models_dir="outputs/models"):
    set_seed(RANDOM_SEED)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    df_raw, skipped_lines = load_raw_data(raw_csv_path)
    print(f"Đọc dữ liệu từ {raw_csv_path}: {len(df_raw):,} dòng hợp lệ (bỏ qua {skipped_lines} dòng lỗi)")

    df_clean, clean_stats = clean_and_engineer_features(df_raw)
    print(
        f"Sau khi làm sạch: còn {clean_stats['clean_rows']:,} mẫu "
        f"(loại {clean_stats['removed_num_pages_le_0']} trang<=0, "
        f"{clean_stats['removed_invalid_rating']} rating lỗi, "
        f"{clean_stats['removed_invalid_year']} năm lỗi)"
    )

    summary_cols = NUMERIC_COLS + ["average_rating", "ratings_count", "popularity_score"]
    print("\nThống kê mô tả:")
    print(df_clean[summary_cols].describe().round(3).to_string())

    train_df, val_df, test_df = split_dataset(df_clean, seed=RANDOM_SEED)
    total = len(df_clean)
    print(
        f"\nChia tập (seed={RANDOM_SEED}): "
        f"Train={len(train_df):,} ({len(train_df)/total*100:.1f}%), "
        f"Val={len(val_df):,} ({len(val_df)/total*100:.1f}%), "
        f"Test={len(test_df):,} ({len(test_df)/total*100:.1f}%)"
    )

    # Chỉ fit trên tập Train để tránh rò rỉ dữ liệu
    preprocessor = fit_preprocessor(train_df)
    X_train = transform_features(train_df, preprocessor)
    X_val = transform_features(val_df, preprocessor)
    X_test = transform_features(test_df, preprocessor)

    assert not np.isnan(X_train).any() and not np.isnan(X_val).any() and not np.isnan(X_test).any()

    print(
        f"Số ngôn ngữ giữ lại: {len(preprocessor['frequent_languages'])} (+ Other), "
        f"nhà xuất bản: {len(preprocessor['frequent_publishers'])} (+ Other)"
    )
    print(f"Kích thước đặc trưng: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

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
    print(f"Đã lưu scaler tại {scaler_path} và dữ liệu tại {data_path}")

    return processed_bundle


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)
    run_preprocessing()
