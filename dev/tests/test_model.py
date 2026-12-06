# -*- coding: utf-8 -*-
"""Model 层单元测试（无限手势匹配）：通过 / 不通过 / 换目标 / 重开。

姿势构造策略（内容无关）：
- "正确手势"= 当前目标的归一化坐标反变换为像素坐标的 HandFrame
  （任意平移/旋转/缩放，归一化后与目标完全一致，相似度≈1）；
- "错误手势"= 与当前目标不同的另一个库内手势（同理构造）；
- hold_frames=5 缩短测试循环（30 只是运行参数）。
"""

import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "code"))

from contracts import HandFrame, hand_confidence, normalize_hand  # noqa: E402
from gestures_data import GESTURE_LIBRARY  # noqa: E402
from model import DEFAULT_HOLD_FRAMES, GameModel  # noqa: E402

W, H = 800, 300
SCALE = 60.0
ANGLE = 1.0
OX, OY = 400.0, 150.0


def _norm_to_frame(norm_pts, scores=(0.9,) * 21):
    """归一化坐标 → 任意位置/旋转/大小的像素 HandFrame（同手必然匹配）。"""
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    pts = tuple(((x * c - y * s) * SCALE + OX, (x * s + y * c) * SCALE + OY)
                for x, y in norm_pts)
    return HandFrame(keypoints=pts, scores=scores, width=W, height=H)


def _frame_for(name):
    entry = next(g for g in GESTURE_LIBRARY if g["name"] == name)
    return _norm_to_frame(entry["keypoints"])


def _any_other_frame(name):
    other = next(g for g in GESTURE_LIBRARY if g["name"] != name)
    return _norm_to_frame(other["keypoints"])


@pytest.fixture()
def model():
    random.seed(42)
    return GameModel(width=W, height=H, threshold=0.78, hold_frames=5)


# ---------------------------------------------------------------------------
# 初始状态
# ---------------------------------------------------------------------------

def test_initial_snapshot(model):
    snap = model.snapshot()
    assert snap["score"] == 0
    assert snap["passed"] == []
    assert snap["hold_progress"] == 0.0
    assert snap["similarity"] is None
    assert snap["player"] is None
    assert snap["target"]["name"] in {g["name"] for g in GESTURE_LIBRARY}
    assert snap["target_total"] == len(GESTURE_LIBRARY)


def test_default_hold_frames_constant():
    assert DEFAULT_HOLD_FRAMES == 30


# ---------------------------------------------------------------------------
# 通过判定（连续达标帧）
# ---------------------------------------------------------------------------

def test_hold_progress_accumulates_then_passes(model):
    name = model.snapshot()["target"]["name"]
    frame = _frame_for(name)
    for _ in range(4):
        model.on_hand(frame)
        model.update()
    snap = model.snapshot()
    assert snap["score"] == 0
    assert snap["hold_progress"] == pytest.approx(0.8)
    model.on_hand(frame)
    model.update()
    snap = model.snapshot()
    assert snap["score"] == 1
    assert snap["passed"] == [name]
    assert snap["hold_progress"] == 0.0  # 通过后保持计数清零


def test_pass_spawns_new_target_not_repeating(model):
    first = model.snapshot()["target"]["name"]
    frame = _frame_for(first)
    for _ in range(5):
        model.on_hand(frame)
        model.update()
    second = model.snapshot()["target"]["name"]
    assert second != first, "换目标不应与上一个重复"


def test_similarity_is_one_for_exact_same_gesture(model):
    name = model.snapshot()["target"]["name"]
    model.on_hand(_frame_for(name))
    model.update()
    assert model.snapshot()["similarity"] > 0.99


# ---------------------------------------------------------------------------
# 不通过路径
# ---------------------------------------------------------------------------

def test_wrong_gesture_never_passes(model):
    name = model.snapshot()["target"]["name"]
    frame = _any_other_frame(name)
    for _ in range(30):
        model.on_hand(frame)
        model.update()
    assert model.snapshot()["score"] == 0
    assert model.snapshot()["hold_progress"] == 0.0


def test_broken_streak_resets_hold(model):
    name = model.snapshot()["target"]["name"]
    frame = _frame_for(name)
    other = _any_other_frame(name)
    for _ in range(3):        # 连续 3 帧
        model.on_hand(frame)
        model.update()
    model.on_hand(other)      # 断掉一帧
    model.update()
    assert model.snapshot()["hold_progress"] == 0.0
    for _ in range(3):        # 重新只保持 3 帧不应通过
        model.on_hand(frame)
        model.update()
    assert model.snapshot()["score"] == 0


def test_no_hand_resets_hold_and_similarity_zero(model):
    name = model.snapshot()["target"]["name"]
    model.on_hand(_frame_for(name))
    model.update()
    model.on_hand(None)       # 本帧未检出手
    model.update()
    snap = model.snapshot()
    assert snap["hold_progress"] == 0.0
    assert snap["similarity"] == 0.0
    assert snap["score"] == 0


def test_low_confidence_hand_is_rejected(model):
    name = model.snapshot()["target"]["name"]
    frame = _norm_to_frame(
        next(g for g in GESTURE_LIBRARY if g["name"] == name)["keypoints"],
        scores=(0.1,) * 21)  # 全部低置信度
    for _ in range(10):
        model.on_hand(frame)
        model.update()
    assert model.snapshot()["score"] == 0


def test_hand_confidence_used_by_model_gate():
    scores = (0.9,) * 21
    assert hand_confidence(scores, 0.5) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 重开
# ---------------------------------------------------------------------------

def test_reset_clears_score_and_retargets(model):
    name = model.snapshot()["target"]["name"]
    frame = _frame_for(name)
    for _ in range(5):
        model.on_hand(frame)
        model.update()
    assert model.snapshot()["score"] >= 1
    model.reset()
    snap = model.snapshot()
    assert snap["score"] == 0
    assert snap["passed"] == []
    assert snap["hold_progress"] == 0.0
    assert snap["target"]["name"] in {g["name"] for g in GESTURE_LIBRARY}


# ---------------------------------------------------------------------------
# snapshot 结构
# ---------------------------------------------------------------------------

def test_snapshot_player_payload(model):
    name = model.snapshot()["target"]["name"]
    frame = _frame_for(name)
    model.on_hand(frame)
    model.update()
    player = model.snapshot()["player"]
    assert player is not None
    assert player["frame_size"] == (W, H)
    assert len(player["keypoints"]) == 21
    assert player["preview"] is None  # 测试帧无预览
    assert "preview_encoding" not in player


# ---------------------------------------------------------------------------
# 标定（C 键）：用真手样本替换合成目标
# ---------------------------------------------------------------------------

def _noise(pts, dx=1.5, dy=-1.0):
    """给归一化坐标加小幅扰动（模拟真手抖动）。"""
    return tuple((x + dx, y + dy) for x, y in pts)


def test_calibration_replaces_target_with_player_hand():
    """标定后：目标 = 玩家手均值，自身相似度≈1，立即可通过。"""
    import math
    random.seed(7)
    m = GameModel(threshold=0.78, hold_frames=3, calib_frames=5)
    # 玩家"手"：目标的扰动版本（模拟真手与合成目标的偏差）
    tgt_pts = m.snapshot()["target"]["keypoints"]
    jittered = [_noise(tgt_pts, 0.02, -0.015) for _ in range(10)]

    m.start_calibration()
    assert m.snapshot()["calibrating"] is True
    for i in range(5):
        m.on_hand(HandFrame(keypoints=jittered[i], width=W, height=H))
        m.update()
    snap = m.snapshot()
    assert snap["calibrating"] is False, "采满 5 帧应结束标定"
    assert snap["target"]["hint"].endswith("（已标定）")
    # 标定后，同一手势的相似度应大幅提升（≥0.99）
    m.on_hand(HandFrame(keypoints=jittered[6], width=W, height=H))
    m.update()
    assert m.snapshot()["similarity"] > 0.99


def test_calibration_ignores_missing_frames():
    """标定期间未检出手不计数，采满才结束。"""
    random.seed(7)
    m = GameModel(calib_frames=3)
    pts = m.snapshot()["target"]["keypoints"]
    m.start_calibration()
    m.on_hand(HandFrame(keypoints=_noise(pts), width=W, height=H))
    m.update()
    m.on_hand(None)          # 未检出：不采样
    m.update()
    assert m.snapshot()["calibrating"] is True
    m.on_hand(HandFrame(keypoints=_noise(pts), width=W, height=H))
    m.update()
    m.on_hand(HandFrame(keypoints=_noise(pts), width=W, height=H))
    m.update()
    assert m.snapshot()["calibrating"] is False  # 3 帧采满


def test_calibration_no_hand_does_not_crash():
    """空手进入标定、直接 reset 也不崩。"""
    m = GameModel(calib_frames=3)
    m.start_calibration()
    for _ in range(10):
        m.on_hand(None)
        m.update()
    assert m.snapshot()["calibrating"] is True  # 没样本就一直等待
    m.reset()
    assert m.snapshot()["calibrating"] is False


# ---------------------------------------------------------------------------
# 通关：全部手势各通过一次即结束，R 重开
# ---------------------------------------------------------------------------

def test_complete_after_all_gestures_passed():
    """一局内出题不重复，全部通过后进入通关态并停止推进。"""
    from gestures_data import GESTURE_LIBRARY as LIB
    random.seed(3)
    m = GameModel(threshold=0.70, hold_frames=2, miss_decay=2)
    pts = tuple((float(i % 5) * 50 + 100, float(i // 5) * 50 + 100) for i in range(21))

    for _ in range(len(LIB) * 2):
        snap = m.snapshot()
        if snap["completed"]:
            break
        tgt = snap["target"]["name"]
        for _ in range(2):
            m.on_hand(HandFrame(keypoints=pts, scores=(1.0,) * 21, width=W, height=H,
                                category=tgt, category_conf=0.95))
            m.update()

    snap = m.snapshot()
    assert snap["completed"] is True
    assert len(set(snap["passed"])) == len(LIB)
    assert snap["score"] == len(LIB)
    assert snap["target"] is None, "通关后不应再出题"


def test_no_target_repetition_within_round():
    """一局内不重复出同一道题（保证最多 len(库) 次通关）。"""
    from gestures_data import GESTURE_LIBRARY as LIB
    random.seed(5)
    m = GameModel(threshold=0.70, hold_frames=1, miss_decay=1)
    pts = tuple((float(i % 5) * 50 + 100, float(i // 5) * 50 + 100) for i in range(21))
    seen = []
    for _ in range(len(LIB)):
        tgt = m.snapshot()["target"]["name"]
        seen.append(tgt)
        m.on_hand(HandFrame(keypoints=pts, scores=(1.0,) * 21, width=W, height=H,
                            category=tgt, category_conf=0.95))
        m.update()
    assert len(set(seen)) == len(seen), f"一局内出现重复题目: {seen}"


def test_reset_after_complete_allows_new_round():
    """通关后 reset 应能开新的一局。"""
    random.seed(7)
    m = GameModel(threshold=0.70, hold_frames=1, miss_decay=1)
    pts = tuple((float(i % 5) * 50 + 100, float(i // 5) * 50 + 100) for i in range(21))
    from gestures_data import GESTURE_LIBRARY as LIB
    for _ in range(len(LIB)):
        snap = m.snapshot()
        if snap["completed"]:
            break
        tgt = snap["target"]["name"]
        m.on_hand(HandFrame(keypoints=pts, scores=(1.0,) * 21, width=W, height=H,
                            category=tgt, category_conf=0.95))
        m.update()
    assert m.snapshot()["completed"] is True

    m.reset()
    snap = m.snapshot()
    assert snap["completed"] is False
    assert snap["score"] == 0
    assert snap["passed"] == []
    assert snap["target"] is not None, "重开后应出新题"
