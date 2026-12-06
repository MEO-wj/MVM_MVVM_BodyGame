# -*- coding: utf-8 -*-
"""手势分类模型训练：42 维关键点 → 7 类手势。"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..", "..")
_CODE = os.path.join(_ROOT, "code")
sys.path.insert(0, os.path.abspath(_CODE))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))

from torch.utils.data import random_split, DataLoader

import torch
from tqdm import tqdm

from backend_gesture.classifier import GestureMLP
from backend_gesture.dataset import GestureDataset


def get_args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-data_path", dest="data_path", default="../dataset/processed",
                        type=str, help="预处理特征目录（GestureDataset 读取）")
    parser.add_argument("-lr", dest="lr", default=1e-3, type=float,
                        help="Learning rate for the training process")
    parser.add_argument("-bs", dest="bs", default=128, type=int,
                        help="Batch size")
    parser.add_argument("-epoch", dest="epoch", default=30, type=int,
                        help="Number of epoch")
    parser.add_argument("-test", dest="test", default=False, action="store_true",
                        help="Enable testing mode")
    parser.add_argument("-device", dest="device", default="auto",
                        choices=["auto", "mps", "cuda", "cpu"],
                        help="训练设备：auto 优先 MPS（Apple Silicon）/ cuda / cpu")
    parser.add_argument("-workers", dest="workers", default=0, type=int,
                        help="DataLoader 进程数（macOS spawn 模型下 0 即可，小数据集无收益）")
    parser.add_argument("-model_path", dest="model_path",
                        default=os.path.join(_CODE, "assets", "mlp.pth"),
                        type=str, help="The model file to save or load")
    return parser.parse_args()


def pick_device(choice="auto"):
    """Apple Silicon 优先 MPS：统一内存下 MLP 小模型收益主要来自避免 CPU 调度。"""
    if choice == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(choice)


def train(train_dataloader, val_dataloader, device, args):
    torch.manual_seed(42)  # MPS 上部分算子非确定性，固定种子保证可复现
    model = GestureMLP().to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(args.epoch):
        print(f"Epoch {epoch + 1}/{args.epoch}...")
        model.train()
        train_loss_sum = 0
        for X, y in tqdm(train_dataloader, total=len(train_dataloader)):
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            train_loss_sum += loss.item() / len(train_dataloader)

        print(f"Loss: {train_loss_sum:.4f}")
        print(f"Accuracy on training set: {check_accuracy(train_dataloader, model=model, device=device):.4f}")
        print(f"Accuracy on validation set: {check_accuracy(val_dataloader, model=model, device=device):.4f}")

    return model


def check_accuracy(data_loader, model, device):
    num_correct = 0
    num_sample = 0
    model.eval()
    with torch.no_grad():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            y_hat = torch.argmax(pred, dim=1)
            num_correct += (y_hat == y).sum()
            num_sample += pred.shape[0]
    return float(num_correct) / float(num_sample)


if __name__ == "__main__":
    args = get_args_parser()
    device = pick_device(args.device)
    print(f"Device: {device}"
          + (f"（Apple Silicon GPU 加速）" if device.type == "mps" else ""))

    # MPS 注意：float64 不受支持，Dataset 已保证 float32；
    # small-tensor 频繁 H2D 传输反而慢，因此 batch_size 默认从 64 提到 128
    dataset = GestureDataset(path=args.data_path)
    print(f"样本总数: {len(dataset)}  类别分布: {dataset.class_counts()}")
    if len(dataset) == 0:
        print("数据为空——请先运行 backend_gesture/extract_features.py 预处理 HaGRID",
              file=sys.stderr)
        sys.exit(1)

    if args.test:
        dataloader = DataLoader(dataset=dataset, batch_size=args.bs, shuffle=True)
        model = GestureMLP()
        state = torch.load(args.model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state) if isinstance(state, dict) else None
        model = (model if isinstance(state, dict) else state).to(device)
        print("Testing...")
        print(f"Accuracy on testing set: "
              f"{check_accuracy(data_loader=dataloader, model=model, device=device):.4f}")
    else:
        val_size = max(1, int(len(dataset) * 0.1))
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(
            dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42))
        train_dataloader = DataLoader(train_dataset, batch_size=args.bs,
                                      shuffle=True, num_workers=args.workers,
                                      persistent_workers=args.workers > 0)
        val_dataloader = DataLoader(val_dataset, batch_size=args.bs,
                                    num_workers=args.workers)

        model = train(train_dataloader, val_dataloader, device, args)

        # 保存 state_dict（而非整个模型对象）：推理侧可用本地定义的等价网络
        # 结构恢复权重，无需 import 本训练包的类——训练与推理在架构上解耦。
        # MPS 张量先回落 CPU，避免加载端无 MPS 时报错。
        torch.save(model.cpu().state_dict(), args.model_path)
        print(f"Model saved to {args.model_path}")
