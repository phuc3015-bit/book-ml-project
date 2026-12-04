"""Giai đoạn 2: Huấn luyện mô hình Baseline (Linear Regression) và BookMLP (PyTorch).

Tuân thủ các ràng buộc trong AGENT.md:
- Cố định hạt giống ngẫu nhiên (seed = 42) cho random, numpy, torch.
- KHÔNG sử dụng tập Test trong suốt quá trình huấn luyện và chọn mô hình.
- Hàm mất mát: nn.MSELoss(); Tối ưu hóa: Adam kèm weight_decay (L2).
- Ghi nhận train_loss, val_loss sau mỗi epoch và áp dụng Early Stopping (patience=15).
- Lưu mô hình tốt nhất vào outputs/models/ để phục vụ Giai đoạn 3 & 4.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

# Cho phép import src.models dù chạy từ thư mục gốc hoặc thư mục src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import BookMLP, build_baseline_model, count_and_print_model_parameters

RANDOM_SEED = 42
HIDDEN_DIMS = (64, 32)
DROPOUT_RATE = 0.2
BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định hạt giống ngẫu nhiên cho random, numpy và torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def evaluate_predictions_mse_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Tính MSE và RMSE."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    return mse, rmse


def train_baseline_for_target(
    target_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_dir: Path,
) -> dict[str, float]:
    """Huấn luyện mô hình Baseline Linear Regression và lưu lại."""
    baseline = build_baseline_model()
    baseline.fit(X_train, y_train)

    train_pred = baseline.predict(X_train)
    val_pred = baseline.predict(X_val)

    train_mse, train_rmse = evaluate_predictions_mse_rmse(y_train, train_pred)
    val_mse, val_rmse = evaluate_predictions_mse_rmse(y_val, val_pred)

    baseline_path = models_dir / f"baseline_{target_name}.pkl"
    joblib.dump(baseline, baseline_path)

    print(f"\n[Baseline - Linear Regression | {target_name}]")
    print(f"    - Train MSE : {train_mse:.6f} | Train RMSE : {train_rmse:.6f}")
    print(f"    - Val   MSE : {val_mse:.6f} | Val   RMSE : {val_rmse:.6f}")
    print(f"    - Đã lưu mô hình tại: {baseline_path}")

    return {
        "train_mse": train_mse,
        "train_rmse": train_rmse,
        "val_mse": val_mse,
        "val_rmse": val_rmse,
    }


def train_mlp_for_target(
    target_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_dir: Path,
    print_summary: bool = True,
) -> dict[str, Any]:
    """Huấn luyện mạng BookMLP với Adam + weight_decay và Early Stopping theo val_loss."""
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = X_train.shape[1]
    model = BookMLP(
        input_dim=input_dim,
        hidden_dims=HIDDEN_DIMS,
        dropout_rate=DROPOUT_RATE,
    ).to(device)

    param_stats = count_and_print_model_parameters(
        model, model_name=f"BookMLP ({target_name})"
    ) if print_summary else {
        "total_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
    }

    # Chuẩn bị DataLoader với seed cố định để tái lập thứ tự mini-batch
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32, device=device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve_count = 0
    min_delta = 1e-6

    checkpoint_path = models_dir / f"mlp_{target_name}.pt"

    print(
        f"\n[Huấn luyện BookMLP | {target_name}] "
        f"device={device}, epochs={MAX_EPOCHS}, batch_size={BATCH_SIZE}, "
        f"lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}, patience={PATIENCE}"
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        # 1. Pha huấn luyện
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            batch_len = batch_x.size(0)
            running_loss += loss.item() * batch_len
            total_samples += batch_len

        epoch_train_loss = running_loss / total_samples

        # 2. Pha kiểm định (Validation)
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_tensor)
            epoch_val_loss = criterion(val_preds, y_val_tensor).item()

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        # Kiểm tra Early Stopping
        if epoch_val_loss < best_val_loss - min_delta:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            no_improve_count = 0

            torch.save(
                {
                    "target_name": target_name,
                    "input_dim": input_dim,
                    "hidden_dims": list(HIDDEN_DIMS),
                    "dropout_rate": DROPOUT_RATE,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        else:
            no_improve_count += 1

        if epoch == 1 or epoch % 10 == 0 or no_improve_count == 0:
            marker = " *" if no_improve_count == 0 else ""
            if epoch == 1 or epoch % 10 == 0 or epoch == best_epoch:
                print(
                    f"    Epoch {epoch:03d}/{MAX_EPOCHS} | "
                    f"Train MSE: {epoch_train_loss:.6f} | "
                    f"Val MSE: {epoch_val_loss:.6f}{marker}"
                )

        if no_improve_count >= PATIENCE:
            print(
                f"    --> Early Stopping kích hoạt tại epoch {epoch} "
                f"(không cải thiện sau {PATIENCE} epoch). "
                f"Best epoch: {best_epoch} (Val MSE = {best_val_loss:.6f})."
            )
            break
    else:
        print(
            f"    --> Hoàn thành tối đa {MAX_EPOCHS} epoch. "
            f"Best epoch: {best_epoch} (Val MSE = {best_val_loss:.6f})."
        )

    # Nạp lại trọng số tốt nhất để đánh giá trên Train và Validation
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
        best_train_preds = model(X_train_tensor).cpu().numpy()
        best_val_preds = model(X_val_tensor).cpu().numpy()

    best_train_mse, best_train_rmse = evaluate_predictions_mse_rmse(y_train, best_train_preds)
    best_val_mse, best_val_rmse = evaluate_predictions_mse_rmse(y_val, best_val_preds)

    history = {
        "target_name": target_name,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stopped_epoch": len(train_losses),
    }
    history_path = models_dir / f"history_{target_name}.pkl"
    joblib.dump(history, history_path)

    print(f"    - Checkpoint tốt nhất : {checkpoint_path}")
    print(f"    - Lịch sử huấn luyện  : {history_path}")
    print(f"    - Best Train MSE: {best_train_mse:.6f} | RMSE: {best_train_rmse:.6f}")
    print(f"    - Best Val   MSE: {best_val_mse:.6f} | RMSE: {best_val_rmse:.6f}")

    return {
        "best_epoch": best_epoch,
        "stopped_epoch": len(train_losses),
        "train_mse": best_train_mse,
        "train_rmse": best_train_rmse,
        "val_mse": best_val_mse,
        "val_rmse": best_val_rmse,
        "param_stats": param_stats,
    }


def run_training(models_dir: str | Path = "outputs/models") -> None:
    """Chạy toàn bộ quy trình huấn luyện Giai đoạn 2 cho cả 2 mục tiêu."""
    set_seed(RANDOM_SEED)
    models_dir = Path(models_dir)
    data_path = models_dir / "processed_data.pkl"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy '{data_path}'. Hãy chạy src/preprocess.py (Giai đoạn 1) trước."
        )

    data = joblib.load(data_path)
    X_train: np.ndarray = data["X_train"]
    X_val: np.ndarray = data["X_val"]

    targets = [
        ("average_rating", data["y_rating_train"], data["y_rating_val"]),
        ("popularity_score", data["y_pop_train"], data["y_pop_val"]),
    ]

    print("=" * 78)
    print("GIAI ĐOẠN 2: KIẾN TRÚC MÔ HÌNH & HUẤN LUYỆN (BASELINE vs BookMLP)")
    print("=" * 78)
    print(f"Dữ liệu sử dụng: X_train={X_train.shape}, X_val={X_val.shape} (Tập Test được giữ kín)")

    summary_rows: list[dict[str, Any]] = []

    for idx, (target_name, y_train, y_val) in enumerate(targets):
        print("\n" + "#" * 78)
        print(f"MỤC TIÊU {idx + 1}: {target_name}")
        print("#" * 78)

        base_res = train_baseline_for_target(
            target_name=target_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            models_dir=models_dir,
        )

        mlp_res = train_mlp_for_target(
            target_name=target_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            models_dir=models_dir,
            print_summary=True,
        )

        summary_rows.append(
            {
                "target": target_name,
                "baseline_val_mse": base_res["val_mse"],
                "baseline_val_rmse": base_res["val_rmse"],
                "mlp_val_mse": mlp_res["val_mse"],
                "mlp_val_rmse": mlp_res["val_rmse"],
                "best_epoch": mlp_res["best_epoch"],
                "stopped_epoch": mlp_res["stopped_epoch"],
            }
        )

    print("\n" + "=" * 78)
    print("TỔNG KẾT GIAI ĐOẠN 2 TRÊN TẬP VALIDATION (CHƯA ĐỤNG TẬP TEST)")
    print("=" * 78)
    for row in summary_rows:
        print(
            f"- {row['target']:<18} | "
            f"Baseline Val MSE={row['baseline_val_mse']:.4f} (RMSE={row['baseline_val_rmse']:.4f}) | "
            f"MLP Val MSE={row['mlp_val_mse']:.4f} (RMSE={row['mlp_val_rmse']:.4f}) | "
            f"Best Epoch={row['best_epoch']}/{row['stopped_epoch']}"
        )
    print("=" * 78)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    run_training()
