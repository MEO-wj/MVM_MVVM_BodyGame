# -*- coding: utf-8 -*-
"""手势分类数据集：HaGRID 图像 → MediaPipe 关键点 → 42 维特征。"""

import os
import sys

import torch
from torch.utils.data import Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..", "..")
_CODE = os.path.join(_ROOT, "code")
sys.path.insert(0, os.path.abspath(_CODE))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))

# 7 类手势（HaGRID 标签 → 我们的标签名）
GESTURE_CLASSES = ("palm", "fist", "like", "point", "peace", "three", "call")
CLASS_TO_INDEX = {name: i for i, name in enumerate(GESTURE_CLASSES)}

PROCESSED_DIR = os.path.join(_ROOT, "dataset", "processed")


class GestureDataset(Dataset):
    """42 维关键点手势分类数据集（读预处理产物）。"""

    def __init__(self, path=PROCESSED_DIR, classes=GESTURE_CLASSES):
        super().__init__()
        self.path = path
        self.classes = tuple(classes)
        self.features = []   # list[torch.Tensor(42)]
        self.labels = []     # list[int]
        self._count_per_class = {}
        self._load()

    def _load(self):
        for name in self.classes:
            file = os.path.join(self.path, f"{name}.pt")
            if not os.path.exists(file):
                continue  # 缺失类别跳过（预处理时可只处理部分类）
            data = torch.load(file, weights_only=True)  # float32 (N, 42)
            self.features.append(data)
            self.labels.extend([CLASS_TO_INDEX[name]] * data.shape[0])
            self._count_per_class[name] = int(data.shape[0])
        if self.features:
            self.features = torch.cat(self.features, dim=0)
        else:
            self.features = torch.zeros(0, 42)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return int(self.features.shape[0])

    def __getitem__(self, index):
        return self.features[index], self.labels[index]

    def class_counts(self):
        """每类样本数（打印数据分布用）。"""
        return dict(self._count_per_class)


if __name__ == "__main__":
    ds = GestureDataset()
    print(f"样本总数: {len(ds)}")
    print(f"类别分布: {ds.class_counts()}")
    if len(ds):
        x, y = ds[0]
        print(f"单样本: features shape={tuple(x.shape)} dtype={x.dtype}, label={y}")
