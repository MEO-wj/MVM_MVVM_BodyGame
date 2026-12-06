# -*- coding: utf-8 -*-
"""手势分类模型：42 维关键点 → 7 类手势的 MLP。"""

import torch
from torch import nn

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..", "..")
_CODE = os.path.join(_ROOT, "code")
sys.path.insert(0, os.path.abspath(_CODE))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))

from backend_gesture.dataset import GESTURE_CLASSES  # noqa: E402


class GestureMLP(nn.Sequential):
    """42 → 128 → 64 → NUM_CLASSES 的多层感知机。"""

    def __init__(self, num_classes=len(GESTURE_CLASSES), input_dim=42):
        super().__init__(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return super().forward(x)

    def predict(self, features) -> tuple:
        """单样本推理：42 维特征 → (类别名, 置信度)。推理便捷入口。"""
        self.eval()
        with torch.no_grad():
            x = torch.as_tensor(features, dtype=torch.float32).reshape(1, -1)
            prob = torch.softmax(self(x), dim=1)[0]
            idx = int(prob.argmax())
        return GESTURE_CLASSES[idx], float(prob[idx])


if __name__ == "__main__":
    model = GestureMLP()
    fake = torch.randn(4, 42)
    out = model(fake)
    print(f"输出 shape: {tuple(out.shape)}（应为 4×{len(GESTURE_CLASSES)}）")
    total = sum(p.numel() for p in model.parameters())
    print(f"参数量: {total/1e3:.1f}K")
