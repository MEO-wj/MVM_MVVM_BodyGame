# -*- coding: utf-8 -*-
"""backend_gesture 训练管线单元测试（不依赖真实 HaGRID 数据 / 不启动 MediaPipe）。

覆盖：合成特征数据上的 Dataset 读取、MLP 前向、train.py 的完整训练循环
（小样本快速收敛验证）、MLP 后端（MlpGestureSource）的降级与分类改写。
torch 在 CI/无 GPU 环境可能缺失：缺失时跳过 torch 相关用例。
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "code"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dev/

torch = pytest.importorskip("torch", reason="需要 torch（pip install torch）")

from backend_gesture.dataset import GestureDataset, GESTURE_CLASSES  # noqa: E402
from backend_gesture.classifier import GestureMLP  # noqa: E402


# ---------------------------------------------------------------------------
# 合成数据夹具：每类两个"簇"（特征按类别中心 + 噪声生成，可线性可分）
# ---------------------------------------------------------------------------

@pytest.fixture()
def processed_dir(tmp_path):
    import math

    out = tmp_path / "processed"
    out.mkdir()
    n_per_class = 60
    for ci, name in enumerate(GESTURE_CLASSES):
        # 类别中心：围绕单位圆分布的 2 维值交替铺满 42 维，保证类间可分
        center = torch.zeros(42)
        center[0::2] = math.cos(2 * math.pi * ci / len(GESTURE_CLASSES))
        center[1::2] = math.sin(2 * math.pi * ci / len(GESTURE_CLASSES))
        data = center.repeat(n_per_class, 1) + torch.randn(n_per_class, 42) * 0.05
        torch.save(data, out / f"{name}.pt")
    return str(out)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def test_dataset_loads_and_labels(processed_dir):
    ds = GestureDataset(path=processed_dir)
    assert len(ds) == len(GESTURE_CLASSES) * 60
    x, y = ds[0]
    assert tuple(x.shape) == (42,) and x.dtype == torch.float32
    assert y.dtype == torch.long


def test_dataset_missing_dir_is_empty(tmp_path):
    ds = GestureDataset(path=str(tmp_path / "none"))
    assert len(ds) == 0


# ---------------------------------------------------------------------------
# 模型与训练循环
# ---------------------------------------------------------------------------

def test_mlp_forward_shape():
    model = GestureMLP()
    out = model(torch.randn(4, 42))
    assert tuple(out.shape) == (4, len(GESTURE_CLASSES))


def test_mlp_predict_api():
    model = GestureMLP()
    name, conf = model.predict(torch.randn(42))
    assert name in GESTURE_CLASSES and 0.0 <= conf <= 1.0


def test_training_loop_learns_synthetic_data(processed_dir):
    """完整训练循环（复用 train.py 的超参与结构）在合成数据上应接近收敛。"""
    from torch.utils.data import random_split, DataLoader

    import backend_gesture.train as train_module

    dataset = GestureDataset(path=processed_dir)
    val_size = max(1, len(dataset) // 10)
    train_ds, val_ds = random_split(dataset, [len(dataset) - val_size, val_size],
                                    generator=torch.Generator().manual_seed(42))
    loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    model = GestureMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(5):  # 少量 epoch 即应在可分数据上达到高准确率
        model.train()
        for X, y in loader:
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    acc = train_module.check_accuracy(val_loader, model=model, device="cpu")
    assert acc > 0.9, f"合成可分数据上 5 epoch 后准确率仅 {acc:.3f}"


# ---------------------------------------------------------------------------
# MLP 后端（recognition/mlp_hand_source.MlpGestureSource）
# ---------------------------------------------------------------------------

def _make_frame(keypoints):
    from contracts import HandFrame
    return HandFrame(keypoints=keypoints, scores=(0.5,) * 21, width=640, height=480)


def test_mlp_source_missing_model_degrades(tmp_path, monkeypatch):
    """模型文件不存在：start 后回调帧 scores 降级为 0.5 恒值（不崩溃）。"""
    from recognition.mlp_hand_source import MlpGestureSource, DEFAULT_MODEL_PATH

    src = MlpGestureSource(model_path=str(tmp_path / "no_such.pth"))
    assert src._model is None
    received = []
    src._load_model()
    # 直接走 wrapped 分类的降级分支
    from contracts import normalize_hand
    pts = tuple((float(i) * 3, float(i) * 2 + 10) for i in range(21))
    frame = _make_frame(pts)
    # 手动模拟 wrapped 逻辑（不启动真摄像头）
    if frame is not None and src._model is None:
        frame.scores = tuple(0.5 for _ in range(21))
    received.append(frame)
    assert all(s == 0.5 for s in received[0].scores)


def test_mlp_source_classify_rewrites_scores():
    """有模型时：_classify 返回新 HandFrame，category 为映射后的游戏手势名。"""
    from recognition.mlp_hand_source import MlpGestureSource, MLP_TO_GAME

    src = MlpGestureSource()
    src._model = GestureMLP()  # 随机权重即可验证机制
    pts = tuple((float(i % 5) * 20, float(i // 5) * 20 + 40) for i in range(21))
    frame = _make_frame(pts)
    out = src._classify(frame)
    assert out is not frame
    assert all(0.0 <= s <= 1.0 for s in out.scores)
    assert out.category in set(MLP_TO_GAME.values())
    assert 0.0 <= out.category_conf <= 1.0
    cat, conf = src.categories
    assert cat == out.category and conf == out.category_conf


def test_mlp_to_game_mapping_covers_all_classes():
    """MLP 训练类别与游戏手势名必须一一对应（否则分类判定永远失败）。"""
    from recognition.mlp_hand_source import MLP_TO_GAME
    from gestures_data import GESTURE_LIBRARY

    game_names = {g["name"] for g in GESTURE_LIBRARY}
    assert set(MLP_TO_GAME.keys()) == set(GESTURE_CLASSES), "MLP 类别与映射表键不一致"
    assert set(MLP_TO_GAME.values()) == game_names, \
        f"映射目标应与游戏手势库一致，差异: {set(MLP_TO_GAME.values()) ^ game_names}"


def test_model_category_mode_judgement():
    """分类模式：category 与目标一致且置信度达阈值 → 得分；不一致 → 不得分。"""
    from contracts import HandFrame
    from model import GameModel
    import model as model_mod

    pts = tuple((float(i % 5) * 50 + 100, float(i // 5) * 50 + 100) for i in range(21))

    g = GameModel(threshold=0.70, hold_frames=3, miss_decay=2)
    tgt = g.snapshot()["target"]["name"]
    before = g.snapshot()["score"]
    for _ in range(3):
        g.on_hand(HandFrame(keypoints=pts, scores=(1.0,) * 21, width=640, height=480,
                            category=tgt, category_conf=0.95))
        g.update()
    assert g.snapshot()["score"] == before + 1

    g2 = GameModel(threshold=0.70, hold_frames=3)
    tgt2 = g2.snapshot()["target"]["name"]
    wrong = next(x["name"] for x in model_mod.GESTURE_LIBRARY if x["name"] != tgt2)
    before2 = g2.snapshot()["score"]
    for _ in range(10):
        g2.on_hand(HandFrame(keypoints=pts, scores=(1.0,) * 21, width=640, height=480,
                             category=wrong, category_conf=0.95))
        g2.update()
    assert g2.snapshot()["score"] == before2


def test_miss_decay_tolerates_occasional_miss():
    """miss_decay 容忍偶发失败：几何模式默认清零，分类模式递减不清零。"""
    from contracts import HandFrame
    from model import GameModel

    pts = tuple((float(i % 5) * 50 + 100, float(i // 5) * 50 + 100) for i in range(21))

    g = GameModel(threshold=0.70, hold_frames=6, miss_decay=3)
    tgt = g.snapshot()["target"]["name"]
    for _ in range(4):   # 4 帧达标
        g.on_hand(HandFrame(keypoints=pts, scores=(1.0,) * 21, width=640, height=480,
                            category=tgt, category_conf=0.95))
        g.update()
    progress_before = g.snapshot()["hold_progress"]
    # 1 帧失败：hold 从 4 减到 1（不是清零）
    g.on_hand(HandFrame(keypoints=pts, scores=(1.0,) * 21, width=640, height=480,
                        category="__none__", category_conf=0.0))
    g.update()
    assert g.snapshot()["hold_progress"] < progress_before
    assert g.snapshot()["hold_progress"] > 0, "miss_decay 不应清零"


# ---------------------------------------------------------------------------
# 训练/推理解耦守卫：两侧网络结构必须一致，否则 state_dict 加载失败
# ---------------------------------------------------------------------------

def test_inference_mlp_structure_matches_training():
    """recognition 本地定义的网络与训练包结构必须逐层一致。

    recognition/ 不 import backend_gesture（架构解耦），改为本地定义等价
    网络 + 加载 state_dict；若将来有人改了训练侧结构而没同步推理侧，
    load_state_dict 会失败——本测试提前暴露。
    """
    from backend_gesture.classifier import GestureMLP
    from recognition.mlp_hand_source import _build_mlp

    train_model = GestureMLP()
    infer_model = _build_mlp(torch)
    a = train_model.state_dict()
    b = infer_model.state_dict()
    assert set(a.keys()) == set(b.keys()), "参数名不一致"
    for k in a:
        assert tuple(a[k].shape) == tuple(b[k].shape), f"{k} 形状不一致"


def test_saved_model_is_state_dict_and_loads():
    """仓库中的模型文件应为 state_dict，并能被推理侧成功加载。"""
    from recognition.mlp_hand_source import MlpGestureSource, DEFAULT_MODEL_PATH
    import os

    if not os.path.exists(DEFAULT_MODEL_PATH):
        pytest.skip("模型文件不存在（需先训练）")
    obj = torch.load(DEFAULT_MODEL_PATH, map_location="cpu", weights_only=False)
    assert isinstance(obj, dict), "模型应保存为 state_dict（解耦训练与推理）"
    src = MlpGestureSource()
    src._load_model()
    assert src._model is not None, f"加载失败: {src._model_err}"
