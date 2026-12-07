"""Định nghĩa mô hình cơ sở (Linear Regression) và mạng MLP (PyTorch)."""

import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression


def build_baseline_model():
    return LinearRegression()


class BookMLP(nn.Module):
    """Mạng MLP cho bài toán hồi quy từ siêu dữ liệu sách."""

    def __init__(self, input_dim, hidden_dims=(64, 32), dropout_rate=0.2):
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims phải có ít nhất 1 tầng ẩn.")

        layers = []
        in_features = input_dim

        for idx, out_features in enumerate(hidden_dims):
            layers.append(nn.Linear(in_features, out_features))
            layers.append(nn.ReLU())
            if dropout_rate > 0 and idx < len(hidden_dims) - 1:
                layers.append(nn.Dropout(p=dropout_rate))
            in_features = out_features

        # Đầu ra tuyến tính cho hồi quy
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


def count_and_print_model_parameters(model, model_name="BookMLP"):
    """In bảng cấu trúc từng tầng và đếm số lượng trọng số W, độ lệch b."""
    print(f"\nKiến trúc & tham số: {model_name}")
    print(f"{'Layer':<24} {'Shape':<18} {'Weights (W)':>12} {'Bias (b)':>10} {'Total':>10}")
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

        layer_total = w_count + b_count
        total_weights += w_count
        total_biases += b_count
        total_trainable += layer_total

        print(f"{f'[{layer_idx}] {layer_type}':<24} {shape_str:<18} {w_count:>12,} {b_count:>10,} {layer_total:>10,}")

    verified_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_trainable == verified_total

    print("-" * 78)
    print(f"{'Tổng tham số huấn luyện':<43} {total_weights:>12,} {total_biases:>10,} {total_trainable:>10,}")

    return {
        "total_weights": total_weights,
        "total_biases": total_biases,
        "total_parameters": total_trainable,
    }
