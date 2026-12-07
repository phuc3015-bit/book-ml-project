"""Đánh giá mô hình trên tập Test, vẽ biểu đồ và xuất danh sách lỗi lớn nhất."""

import os
import sys
from pathlib import Path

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


def compute_regression_metrics(y_true, y_pred):
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_mlp_and_predict(checkpoint_path, X_test, device):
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


def plot_learning_curves(history, target_label, save_path):
    """Vẽ đường cong Train Loss và Validation Loss theo epoch."""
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
        label=f"Best Epoch = {best_epoch}",
    )
    ax.scatter([best_epoch], [best_val_loss], color="#d62728", zorder=5, s=60)
    ax.annotate(
        f"Epoch {best_epoch}\nVal MSE = {best_val_loss:.4f}",
        xy=(best_epoch, best_val_loss),
        xytext=(max(1, best_epoch - len(epochs) * 0.25), best_val_loss * 1.15 + 0.01),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#d62728", "alpha": 0.9},
    )

    ax.set_title(f"Learning Curves: {target_label}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_prediction_scatter(
    y_true,
    y_pred_baseline,
    y_pred_mlp,
    metrics_baseline,
    metrics_mlp,
    target_label,
    save_path,
):
    """Vẽ biểu đồ tương quan giữa giá trị thực tế và dự đoán trên tập Test."""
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
        ax.plot(lims, lims, "r--", linewidth=1.8, label="Đường y = y_hat")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(
            f"{title}\nRMSE={metrics['RMSE']:.4f} | MAE={metrics['MAE']:.4f} | R2={metrics['R2']:.4f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Giá trị thực tế (y)", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", frameon=True)

    axes[0].set_ylabel("Giá trị dự đoán (y_hat)", fontsize=10.5)
    fig.suptitle(
        f"Dự đoán vs Thực tế trên tập Test ({target_label})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_error_analysis_table(test_meta, y_true, y_pred, target_name, top_k=10):
    """Lọc ra top_k mẫu có sai số tuyệt đối |y - y_hat| lớn nhất."""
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


def print_error_summary(df_top, target_name):
    """In bảng top 10 lỗi lớn nhất và một vài thống kê nhanh để đối chiếu."""
    print(f"\nTop 10 mẫu sai số lớn nhất ({target_name}):")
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

    low_ratings = int((df_top["ratings_count"] < 30).sum())
    zero_reviews = int((df_top["text_reviews_count"] == 0).sum())
    extreme_pages = int(((df_top["num_pages"] < 50) | (df_top["num_pages"] > 800)).sum())
    print(
        f"Thống kê nhanh top 10 ({target_name}): "
        f"ratings_count < 30: {low_ratings}/10 | "
        f"text_reviews_count == 0: {zero_reviews}/10 | "
        f"số trang <50 hoặc >800: {extreme_pages}/10"
    )


def run_evaluation(
    models_dir="outputs/models",
    figures_dir="outputs/figures",
    outputs_dir="outputs",
):
    models_dir = Path(models_dir)
    figures_dir = Path(figures_dir)
    outputs_dir = Path(outputs_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data_path = models_dir / "processed_data.pkl"
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {data_path}.")

    data = joblib.load(data_path)
    X_test = data["X_test"]
    test_meta = data["test_meta"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    targets = [
        ("average_rating", "average_rating", data["y_rating_test"]),
        ("popularity_score", "popularity_score", data["y_pop_test"]),
    ]

    print(f"Đánh giá trên tập Test: {len(X_test):,} mẫu ({X_test.shape[1]} đặc trưng)")

    comparison_rows = []
    for target_name, target_label, y_test in targets:
        baseline_model = joblib.load(models_dir / f"baseline_{target_name}.pkl")
        y_pred_base = baseline_model.predict(X_test)
        metrics_base = compute_regression_metrics(y_test, y_pred_base)

        y_pred_mlp = load_mlp_and_predict(models_dir / f"mlp_{target_name}.pt", X_test, device)
        metrics_mlp = compute_regression_metrics(y_test, y_pred_mlp)

        comparison_rows.append({"Mục tiêu": target_name, "Mô hình": "Linear Regression", **metrics_base})
        comparison_rows.append({"Mục tiêu": target_name, "Mô hình": "BookMLP", **metrics_mlp})

        history = joblib.load(models_dir / f"history_{target_name}.pkl")
        lc_path = figures_dir / f"learning_curve_{target_name}.png"
        sc_path = figures_dir / f"scatter_{target_name}.png"

        plot_learning_curves(history, target_label, lc_path)
        plot_prediction_scatter(
            y_test, y_pred_base, y_pred_mlp, metrics_base, metrics_mlp, target_label, sc_path
        )

        df_top_err = build_error_analysis_table(test_meta, y_test, y_pred_mlp, target_name, top_k=10)
        err_csv_path = (
            outputs_dir / "error_analysis.csv"
            if target_name == "average_rating"
            else outputs_dir / "error_analysis_popularity.csv"
        )
        df_top_err.to_csv(err_csv_path, index=False, encoding="utf-8-sig")
        print_error_summary(df_top_err, target_name)

    print("\nBảng so sánh trên tập Test:")
    df_comp = pd.DataFrame(comparison_rows)
    print(df_comp.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    run_evaluation()
