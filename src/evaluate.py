"""Giai đoạn 3: Đánh giá tập Test (chỉ dùng duy nhất 1 lần), vẽ biểu đồ và phân tích lỗi.

Thực hiện:
- Đánh giá Baseline (Linear Regression) và BookMLP trên tập Test qua 4 chỉ số: MSE, RMSE, MAE, R^2.
- Vẽ biểu đồ Learning Curves (đánh dấu epoch tốt nhất) và lưu vào outputs/figures/.
- Vẽ Scatter Plot tương quan (y thực tế vs y dự đoán, kèm đường y = y_hat) và lưu vào outputs/figures/.
- Trích xuất 10 cuốn sách sai số tuyệt đối |y - y_hat| lớn nhất ra CSV và phân tích nguyên nhân.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import BookMLP


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính 4 chỉ số hồi quy: MSE, RMSE, MAE và R^2."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def load_mlp_and_predict(
    checkpoint_path: Path, X_test: np.ndarray, device: torch.device
) -> np.ndarray:
    """Nạp checkpoint BookMLP tốt nhất và dự đoán trên tập Test."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = BookMLP(
        input_dim=ckpt["input_dim"],
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout_rate=float(ckpt["dropout_rate"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        x_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
        preds = model(x_tensor).cpu().numpy()
    return preds


def plot_learning_curves(
    history: dict[str, Any],
    target_label: str,
    save_path: Path,
) -> None:
    """Vẽ Learning Curves (Train Loss vs Validation Loss) và đánh dấu Best Epoch."""
    train_losses = history["train_losses"]
    val_losses = history["val_losses"]
    best_epoch = int(history["best_epoch"])
    best_val_loss = float(history["best_val_loss"])
    epochs = np.arange(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(epochs, train_losses, label="Train Loss (MSE)", linewidth=2.0, color="#1f77b4")
    ax.plot(epochs, val_losses, label="Validation Loss (MSE)", linewidth=2.0, color="#ff7f0e")

    ax.axvline(
        x=best_epoch,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Early Stopping Best Epoch = {best_epoch}",
    )
    ax.scatter(
        [best_epoch],
        [best_val_loss],
        color="#d62728",
        zorder=5,
        s=65,
    )
    ax.annotate(
        f"Best Epoch {best_epoch}\nVal MSE = {best_val_loss:.4f}",
        xy=(best_epoch, best_val_loss),
        xytext=(max(1, best_epoch - len(epochs) * 0.25), best_val_loss * 1.15 + 0.01),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#d62728", "alpha": 0.9},
    )

    ax.set_title(f"Learning Curves — {target_label}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_prediction_scatter(
    y_true: np.ndarray,
    y_pred_baseline: np.ndarray,
    y_pred_mlp: np.ndarray,
    metrics_baseline: dict[str, float],
    metrics_mlp: dict[str, float],
    target_label: str,
    save_path: Path,
) -> None:
    """Vẽ Scatter Plot thực tế vs dự đoán (Baseline và MLP) kèm đường y = y_hat."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharex=True, sharey=True)

    min_val = float(min(y_true.min(), y_pred_baseline.min(), y_pred_mlp.min()))
    max_val = float(max(y_true.max(), y_pred_baseline.max(), y_pred_mlp.max()))
    pad = (max_val - min_val) * 0.04
    lims = (min_val - pad, max_val + pad)

    panels = [
        (axes[0], y_pred_baseline, metrics_baseline, "Baseline (Linear Regression)", "#7f7f7f"),
        (axes[1], y_pred_mlp, metrics_mlp, "BookMLP (PyTorch)", "#1f77b4"),
    ]

    for ax, y_pred, metrics, title, color in panels:
        ax.scatter(y_true, y_pred, alpha=0.35, s=18, color=color, edgecolors="none")
        ax.plot(lims, lims, "r--", linewidth=1.8, label="Lý tưởng ($y = \\hat{y}$)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(
            f"{title}\nRMSE={metrics['RMSE']:.4f} | MAE={metrics['MAE']:.4f} | $R^2$={metrics['R2']:.4f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Giá trị thực tế ($y$)", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", frameon=True)

    axes[0].set_ylabel("Giá trị dự đoán ($\\hat{y}$)", fontsize=10.5)
    fig.suptitle(
        f"Tương quan Dự đoán vs Thực tế trên tập Test — {target_label}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_error_analysis_table(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str,
    top_k: int = 10,
) -> pd.DataFrame:
    """Trích xuất top_k cuốn sách có sai số tuyệt đối |y - y_hat| lớn nhất."""
    df_err = test_meta.copy()
    df_err["target"] = target_name
    df_err["actual_value"] = y_true
    df_err["predicted_value"] = y_pred
    df_err["abs_error"] = np.abs(df_err["actual_value"] - df_err["predicted_value"])
    df_err["signed_error"] = df_err["predicted_value"] - df_err["actual_value"]

    df_top = (
        df_err.sort_values(by="abs_error", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    df_top.insert(0, "rank", np.arange(1, len(df_top) + 1))

    ordered_cols = [
        "rank",
        "target",
        "bookID",
        "title",
        "authors",
        "publisher",
        "language_code",
        "num_pages",
        "pub_year",
        "ratings_count",
        "text_reviews_count",
        "actual_value",
        "predicted_value",
        "abs_error",
        "signed_error",
    ]
    return df_top[ordered_cols]


def summarize_error_causes(df_top: pd.DataFrame, target_name: str) -> None:
    """In tóm tắt top 10 lỗi và phân tích nguyên nhân dựa trên dữ liệu thực tế."""
    print(f"\n[Phân tích Top 10 lỗi lớn nhất — BookMLP | {target_name}]")
    display_cols = [
        "rank",
        "bookID",
        "title",
        "ratings_count",
        "text_reviews_count",
        "num_pages",
        "actual_value",
        "predicted_value",
        "abs_error",
    ]
    short_df = df_top[display_cols].copy()
    short_df["title"] = short_df["title"].str.slice(0, 40)
    print(short_df.to_string(index=False))

    low_ratings_count = int((df_top["ratings_count"] < 30).sum())
    zero_reviews_count = int((df_top["text_reviews_count"] == 0).sum())
    extreme_pages_count = int(((df_top["num_pages"] < 50) | (df_top["num_pages"] > 800)).sum())

    print(f"\n  Nhận định nguyên nhân ({target_name}):")
    print(f"    - Số sách có lượt đánh giá rất ít (ratings_count < 30): {low_ratings_count}/10")
    print(f"    - Số sách không có bình luận chữ (text_reviews_count = 0): {zero_reviews_count}/10")
    print(f"    - Số sách có độ dài trang bất thường (<50 hoặc >800 trang): {extreme_pages_count}/10")
    if target_name == "average_rating":
        print(
            "    - Điểm trung bình của các sách ít lượt đánh giá dễ bị nhiễu cực trị "
            "(ví dụ 1.0 hoặc 5.0 tuyệt đối) hoặc lệch mạnh so với trung bình ~3.94 của tập dữ liệu."
        )
    else:
        print(
            "    - Mức độ phổ biến thực tế có thể chịu tác động của các yếu tố ngoài siêu dữ liệu "
            "(độ nổi tiếng tác giả, giải thưởng, chuyển thể phim, hoặc sách có ratings_count = 0/rất thấp)."
        )


def run_evaluation(
    models_dir: str | Path = "outputs/models",
    figures_dir: str | Path = "outputs/figures",
    outputs_dir: str | Path = "outputs",
) -> None:
    """Chạy toàn bộ Giai đoạn 3 trên tập Test (dùng duy nhất 1 lần)."""
    models_dir = Path(models_dir)
    figures_dir = Path(figures_dir)
    outputs_dir = Path(outputs_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data_path = models_dir / "processed_data.pkl"
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy '{data_path}'.")

    data = joblib.load(data_path)
    X_test: np.ndarray = data["X_test"]
    test_meta: pd.DataFrame = data["test_meta"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    targets = [
        ("average_rating", "Điểm đánh giá trung bình (average_rating)", data["y_rating_test"]),
        ("popularity_score", "Mức độ phổ biến (popularity_score)", data["y_pop_test"]),
    ]

    print("=" * 84)
    print("GIAI ĐOẠN 3: ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST (SỬ DỤNG DUY NHẤT 1 LẦN)")
    print("=" * 84)
    print(f"Kích thước tập Test: X_test={X_test.shape} ({len(X_test):,} mẫu)")

    comparison_rows: list[dict[str, Any]] = []

    for target_name, target_label, y_test in targets:
        baseline_model = joblib.load(models_dir / f"baseline_{target_name}.pkl")
        y_pred_base = baseline_model.predict(X_test)
        metrics_base = compute_regression_metrics(y_test, y_pred_base)

        y_pred_mlp = load_mlp_and_predict(models_dir / f"mlp_{target_name}.pt", X_test, device)
        metrics_mlp = compute_regression_metrics(y_test, y_pred_mlp)

        comparison_rows.append({"Mục tiêu": target_name, "Mô hình": "Baseline (Linear)", **metrics_base})
        comparison_rows.append({"Mục tiêu": target_name, "Mô hình": "BookMLP (PyTorch)", **metrics_mlp})

        # Vẽ biểu đồ Learning Curves & Scatter Plot
        history = joblib.load(models_dir / f"history_{target_name}.pkl")
        lc_path = figures_dir / f"learning_curve_{target_name}.png"
        sc_path = figures_dir / f"scatter_{target_name}.png"

        plot_learning_curves(history, target_label, lc_path)
        plot_prediction_scatter(
            y_test, y_pred_base, y_pred_mlp, metrics_base, metrics_mlp, target_label, sc_path
        )

        # Phân tích lỗi Top 10
        df_top_err = build_error_analysis_table(test_meta, y_test, y_pred_mlp, target_name, top_k=10)
        if target_name == "average_rating":
            err_csv_path = outputs_dir / "error_analysis.csv"
        else:
            err_csv_path = outputs_dir / "error_analysis_popularity.csv"
        df_top_err.to_csv(err_csv_path, index=False, encoding="utf-8-sig")

        summarize_error_causes(df_top_err, target_name)
        print(f"    - Đã lưu bảng lỗi   : {err_csv_path}")
        print(f"    - Learning Curve    : {lc_path}")
        print(f"    - Scatter Plot      : {sc_path}")

    print("\n" + "=" * 84)
    print("BẢNG SO SÁNH HIỆU NĂNG TRÊN TẬP TEST (BASELINE vs BookMLP)")
    print("=" * 84)
    df_comp = pd.DataFrame(comparison_rows)
    print(df_comp.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("=" * 84)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    run_evaluation()
