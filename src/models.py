"""Giai đoạn 2: Định nghĩa mô hình Baseline (Linear Regression) và kiến trúc MLP (PyTorch).

Bao gồm:
- Hàm tạo mô hình hồi quy tuyến tính cơ sở (scikit-learn).
- Lớp mạng nơ-ron đa tầng BookMLP(nn.Module) với ReLU ở tầng ẩn và Linear ở đầu ra.
- Hàm thống kê chi tiết từng tầng và đếm chính xác số lượng trọng số W và độ lệch b.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression


def build_baseline_model() -> LinearRegression:
    """Khởi tạo mô hình cơ sở Hồi quy tuyến tính (Linear Regression)."""
    return LinearRegression()


class BookMLP(nn.Module):
    """Mạng nơ-ron đa tầng (MLP) cho bài toán hồi quy dự đoán siêu dữ liệu sách."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout_rate: float = 0.2,
    ) -> None:
        """Khởi tạo kiến trúc BookMLP linh hoạt.

        Kiến trúc mặc định:
            Input(D) -> Linear(64) -> ReLU -> Dropout(0.2) -> Linear(32) -> ReLU -> Linear(1)
        Tầng đầu ra là hàm tuyến tính (Linear), không dùng Sigmoid hay ReLU.
        """
        super().__init__()
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims phải chứa ít nhất một tầng ẩn.")

        layers: list[nn.Module] = []
        in_features = input_dim

        for idx, out_features in enumerate(hidden_dims):
            layers.append(nn.Linear(in_features, out_features))
            layers.append(nn.ReLU())
            # Áp dụng Dropout sau tầng ẩn đầu tiên (hoặc các tầng ẩn trước tầng ẩn cuối)
            if dropout_rate > 0 and idx < len(hidden_dims) - 1:
                layers.append(nn.Dropout(p=dropout_rate))
            in_features = out_features

        # Tầng đầu ra tuyến tính (Linear) cho bài toán hồi quy
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền xuôi, trả về tensor kích thước (batch_size,)."""
        return self.network(x).squeeze(-1)


def count_and_print_model_parameters(model: nn.Module, model_name: str = "BookMLP") -> dict[str, int]:
    """In bảng thống kê chi tiết từng tầng và tính chính xác tổng tham số (W và b).

    Returns:
        Dictionary chứa tổng số trọng số W, tổng độ lệch b và tổng tham số huấn luyện.
    """
    print("-" * 78)
    print(f"THỐNG KÊ KIẾN TRÚC & THAM SỐ MẠNG: {model_name}")
    print("-" * 78)
    header = (
        f"{'Tầng (Layer)':<28} {'Hình dạng (Shape)':<20} "
        f"{'Trọng số (W)':>10} {'Độ lệch (b)':>10} {'Tổng':>10}"
    )
    print(header)
    print("-" * 78)

    total_weights = 0
    total_biases = 0
    total_trainable = 0
    layer_idx = 0

    for layer in model.modules():
        if layer is model or isinstance(layer, nn.Sequential):
            continue
        layer_idx += 1

        layer_type = layer.__class__.__name__
        w_count = 0
        b_count = 0
        shape_str = "-"

        if isinstance(layer, nn.Linear):
            w_count = layer.weight.numel() if layer.weight.requires_grad else 0
            b_count = layer.bias.numel() if (layer.bias is not None and layer.bias.requires_grad) else 0
            shape_str = f"({layer.in_features} -> {layer.out_features})"
        elif isinstance(layer, nn.Dropout):
            shape_str = f"(p={layer.p})"
        else:
            # Xử lý tổng quát nếu có các loại tầng khác
            for param_name, param in layer.named_parameters(recurse=False):
                if not param.requires_grad:
                    continue
                if "bias" in param_name:
                    b_count += param.numel()
                else:
                    w_count += param.numel()

        layer_total = w_count + b_count
        total_weights += w_count
        total_biases += b_count
        total_trainable += layer_total

        label = f"[{layer_idx}] {layer_type}"
        print(f"{label:<28} {shape_str:<20} {w_count:>10,} {b_count:>10,} {layer_total:>10,}")

    # Kiểm chứng chéo bằng tổng số phần tử từ model.parameters()
    verified_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_trainable == verified_total, (
        f"Sai lệch đếm tham số: {total_trainable} != {verified_total}"
    )

    print("-" * 78)
    print(
        f"{'TỔNG CỘNG (Trainable)':<49} "
        f"{total_weights:>10,} {total_biases:>10,} {total_trainable:>10,}"
    )
    print("-" * 78)

    return {
        "total_weights": total_weights,
        "total_biases": total_biases,
        "total_parameters": total_trainable,
    }
