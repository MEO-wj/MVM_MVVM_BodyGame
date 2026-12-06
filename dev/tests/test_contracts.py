# -*- coding: utf-8 -*-
"""契约层单元测试：归一化不变性 / 逐指相似度 / HandFrame 校验 / 接口完整性。

- normalize_hand：平移、旋转、缩放不变性（判定可比对的数学前提）；
- hand_similarity：同手≈1、不同手势区分度、置信度加权、退化输入；
- HandFrame：21 点长度校验、normalized() 与 normalize_hand 一致；
- 常量：KEYPOINT_COUNT / HAND_CONNECTIONS 拓扑自洽。
"""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "code"))

import contracts  # noqa: E402
from contracts import (  # noqa: E402
    HAND_CONNECTIONS,
    KEYPOINT_COUNT,
    PINKY_MCP,
    INDEX_MCP,
    HandFrame,
    hand_confidence,
    hand_similarity,
    normalize_hand,
)

# 一个几何稳定的手型占位（21 点，掌宽 > 0）：五指张开的近似网格
BASE_HAND = tuple(
    (float(i % 5) * 0.2, float(i // 5) * 0.4 + (0.1 if i % 5 == 0 else 0.0))
    for i in range(KEYPOINT_COUNT)
)


def _transform(points, angle=0.0, scale=1.0, dx=0.0, dy=0.0):
    """对点集做 旋转(angle) → 缩放(scale) → 平移(dx,dy)。"""
    c, s = math.cos(angle), math.sin(angle)
    return tuple(((x * c - y * s) * scale + dx,
                  (x * s + y * c) * scale + dy) for x, y in points)


# ---------------------------------------------------------------------------
# 常量与拓扑
# ---------------------------------------------------------------------------

def test_keypoint_count_and_connections_consistent():
    assert contracts.KEYPOINT_COUNT == 21
    for a, b in HAND_CONNECTIONS:
        assert 0 <= a < KEYPOINT_COUNT and 0 <= b < KEYPOINT_COUNT


def test_all_indices_covered_by_skeleton():
    """21 个关键点都应出现在骨架连线中（无孤立点，保证可绘制）。"""
    seen = set()
    for a, b in HAND_CONNECTIONS:
        seen.add(a)
        seen.add(b)
    assert seen == set(range(KEYPOINT_COUNT))


# ---------------------------------------------------------------------------
# normalize_hand 不变性
# ---------------------------------------------------------------------------

def test_normalize_translation_invariant():
    base = normalize_hand(BASE_HAND)
    moved = normalize_hand(_transform(BASE_HAND, dx=320.0, dy=240.0))
    sim = hand_similarity(base, moved)
    assert sim > 0.999


def test_normalize_rotation_invariant():
    base = normalize_hand(BASE_HAND)
    for angle in (0.5, 1.2, 2.7, -1.9, math.pi):
        rot = normalize_hand(_transform(BASE_HAND, angle=angle))
        assert hand_similarity(base, rot) > 0.999, f"角度 {angle} 后相似度不足"


def test_normalize_scale_invariant():
    base = normalize_hand(BASE_HAND)
    for scale in (0.5, 1.0, 42.0, 200.0):
        scaled = normalize_hand(_transform(BASE_HAND, scale=scale))
        assert hand_similarity(base, scaled) > 0.999


def test_normalize_wrist_at_origin():
    pts = normalize_hand(BASE_HAND)
    assert pts[0] == (0.0, 0.0)


def test_normalize_degenerate_returns_input():
    """掌宽≈0（所有点重合）等退化输入原样返回，不抛异常。"""
    degenerate = tuple((100.0, 100.0) for _ in range(KEYPOINT_COUNT))
    assert normalize_hand(degenerate) == degenerate


# ---------------------------------------------------------------------------
# hand_similarity
# ---------------------------------------------------------------------------

def test_similarity_self_is_one():
    norm = normalize_hand(BASE_HAND)
    assert hand_similarity(norm, norm) > 0.999


def test_similarity_symmetric():
    a = normalize_hand(BASE_HAND)
    b = normalize_hand(_transform(BASE_HAND, angle=0.4))
    assert hand_similarity(a, b) == pytest.approx(hand_similarity(b, a))


def test_similarity_bounded():
    a = normalize_hand(BASE_HAND)
    b = tuple((-x, -y) for x, y in a)  # 中心对称的最不相似手
    s = hand_similarity(a, b)
    assert 0.0 <= s <= 1.0


def test_similarity_confidence_weighting_skips_low_score_finger():
    """任一侧某指全部关节置信度低于阈值时跳过该指（不拖累总分）。"""
    a = normalize_hand(BASE_HAND)
    scores_ok = (1.0,) * KEYPOINT_COUNT
    # 食指链（5-8）置信度置 0：跳过食指后其余四指一致 → 相似度应接近 1
    scores_bad = list(scores_ok)
    for j in (5, 6, 7, 8):
        scores_bad[j] = 0.0
    s = hand_similarity(a, a, tuple(scores_bad), scores_ok, threshold=0.5)
    assert s > 0.99


def test_similarity_all_low_confidence_returns_zero():
    a = normalize_hand(BASE_HAND)
    zeros = (0.0,) * KEYPOINT_COUNT
    assert hand_similarity(a, a, zeros, zeros, threshold=0.5) == 0.0


def test_hand_confidence_ratio():
    scores = (1.0, 1.0, 0.0, 0.0, 1.0) + (0.0,) * 16
    assert hand_confidence(scores, 0.5) == pytest.approx(3.0 / 21.0)
    assert hand_confidence((), 0.5) == 0.0


# ---------------------------------------------------------------------------
# HandFrame
# ---------------------------------------------------------------------------

def test_handframe_rejects_wrong_length():
    with pytest.raises(ValueError):
        HandFrame(keypoints=tuple(BASE_HAND[:20]))
    with pytest.raises(ValueError):
        HandFrame(keypoints=BASE_HAND, scores=(1.0,) * 20)


def test_handframe_normalized_matches_normalize_hand():
    frame = HandFrame(keypoints=_transform(BASE_HAND, angle=0.9, scale=33.0,
                                           dx=10.0, dy=20.0))
    assert frame.normalized() == normalize_hand(frame.keypoints)


def test_handframe_default_scores_all_one():
    frame = HandFrame(keypoints=BASE_HAND)
    assert frame.scores == (1.0,) * KEYPOINT_COUNT
    assert frame.preview is None


# ---------------------------------------------------------------------------
# 手性归一化（真实 bug 回归守卫：镜像手曾无法通过判定）
# ---------------------------------------------------------------------------

def test_normalize_mirror_invariant():
    """镜像输入（y → -y）归一化后必须与原手一致（手性统一）。

    背景：镜像摄像头中手心朝镜头时拇指投影方向与构造数据相反，手性
    不归一时任何镜像手相似度仅 0.64~0.84，永远无法通过 0.87 阈值。
    """
    mirrored = tuple((x, -y) for x, y in BASE_HAND)
    a = normalize_hand(BASE_HAND)
    b = normalize_hand(mirrored)
    assert hand_similarity(a, b) > 0.999


def test_normalize_unifies_chirality_thumb_side():
    """归一化结果的拇指应统一在同一侧（pinky_mcp - index_mcp 的 y ≤ 0）。"""
    for pts in (BASE_HAND, tuple((x, -y) for x, y in BASE_HAND)):
        norm = normalize_hand(pts)
        assert norm[PINKY_MCP][1] - norm[INDEX_MCP][1] <= 1e-9


def test_gesture_library_chirality_consistent():
    """库内全部手势应已统一手性（幂等：再归一化不变）。"""
    from gestures_data import GESTURE_LIBRARY
    for g in GESTURE_LIBRARY:
        again = normalize_hand(g["keypoints"])
        for (ax, ay), (bx, by) in zip(g["keypoints"], again):
            assert (ax, ay) == pytest.approx((bx, by), abs=1e-9)
