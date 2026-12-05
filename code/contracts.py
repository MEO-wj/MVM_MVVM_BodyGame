# -*- coding: utf-8 -*-
"""接口契约层：前后端接口、数据类与共享几何函数。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import acos, sqrt
from typing import Optional, Tuple

KEYPOINT_COUNT = 21

KEYPOINT_ORDER: Tuple[str, ...] = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20

# 骨架连线（五指链 + 掌弧）
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
)

Point = Tuple[float, float]
PREVIEW_ENCODING_BGR = "bgr24"


@dataclass
class HandFrame:
    """一帧手部检测结果。"""
    keypoints: Tuple[Point, ...]
    scores: Tuple[float, ...] = field(default_factory=lambda: (1.0,) * KEYPOINT_COUNT)
    width: int = 0
    height: int = 0
    preview: Optional[object] = None
    category: Optional[str] = None
    category_conf: float = 0.0

    def __post_init__(self):
        if len(self.keypoints) != KEYPOINT_COUNT:
            raise ValueError(f"keypoints 需要 {KEYPOINT_COUNT} 个，实际 {len(self.keypoints)}")
        if len(self.scores) != KEYPOINT_COUNT:
            raise ValueError(f"scores 需要 {KEYPOINT_COUNT} 个，实际 {len(self.scores)}")

    def normalized(self) -> Tuple[Point, ...]:
        """返回归一化关键点。"""
        return normalize_hand(self.keypoints)


def normalize_hand(keypoints: Tuple[Point, ...]) -> Tuple[Point, ...]:
    """归一化手势：平移、旋转、缩放、手性均不变。"""
    wx, wy = keypoints[WRIST]
    mx, my = keypoints[MIDDLE_MCP]
    ix, iy = keypoints[INDEX_MCP]
    px, py = keypoints[PINKY_MCP]

    d = sqrt((mx - wx) ** 2 + (my - wy) ** 2)
    palm = sqrt((ix - px) ** 2 + (iy - py) ** 2)
    if d <= 1e-6 or palm <= 1e-6:
        return keypoints

    translated = tuple((x - wx, y - wy) for x, y in keypoints)
    c, s = (mx - wx) / d, (my - wy) / d

    def rot(x, y):
        return (x * c + y * s, -x * s + y * c)

    scaled = tuple((rx / palm, ry / palm)
                   for rx, ry in (rot(x, y) for x, y in translated))

    # 手性归一化：镜像摄像头下拇指朝向相反，统一到同一侧
    if scaled[PINKY_MCP][1] - scaled[INDEX_MCP][1] > 0:
        return tuple((x, -y) for x, y in scaled)
    return scaled


def hand_confidence(scores: Tuple[float, ...], threshold: float = 0.5) -> float:
    """有效关键点占比。"""
    if not scores:
        return 0.0
    return sum(1 for s in scores if s >= threshold) / len(scores)


_FINGER_JOINTS: Tuple[Tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
    (13, 14, 15, 16), (17, 18, 19, 20),
)


def _finger_features(keypoints: Tuple[Point, ...]):
    """逐指特征 [(伸直度, 方向 x, 方向 y)] × 5。"""
    feats = []
    for root, _mcp, _pip, tip in _FINGER_JOINTS:
        rx, ry = keypoints[root]
        tx, ty = keypoints[tip]
        dx, dy = tx - rx, ty - ry
        span = sqrt(dx * dx + dy * dy)
        chain, prev = 0.0, keypoints[root]
        for j in (_mcp, _pip, tip):
            cx, cy = keypoints[j]
            chain += sqrt((cx - prev[0]) ** 2 + (cy - prev[1]) ** 2)
            prev = (cx, cy)
        ext = span / chain if chain > 1e-9 else 0.0
        if span > 1e-9:
            feats.append((ext, dx / span, dy / span))
        else:
            feats.append((0.0, 0.0, 0.0))
    return feats


def hand_similarity(a: Tuple[Point, ...], b: Tuple[Point, ...],
                    scores_a: Optional[Tuple[float, ...]] = None,
                    scores_b: Optional[Tuple[float, ...]] = None,
                    threshold: float = 0.5) -> float:
    """两个已归一化手势的相似度 [0, 1]。"""
    feats_a = _finger_features(a)
    feats_b = _finger_features(b)

    def finger_ok(idxs, scores):
        if scores is None:
            return True
        return all(scores[j] >= threshold for j in idxs)

    sims = []
    for fi, joints in enumerate(_FINGER_JOINTS):
        if not (finger_ok(joints, scores_a) and finger_ok(joints, scores_b)):
            continue  # 置信度不足的手指不参与
        ext_a, ux_a, uy_a = feats_a[fi]
        ext_b, ux_b, uy_b = feats_b[fi]

        ext_diff = abs(ext_a - ext_b)
        ext_term = 0.0 if ext_diff <= 0.12 else ext_diff - 0.12

        dot = max(-1.0, min(1.0, ux_a * ux_b + uy_a * uy_b))
        ang_term = 0.0 if ext_a <= 1e-6 or ext_b <= 1e-6 \
            else acos(dot) / 3.141592653589793
        finger_sim = 1.0 - 0.7 * ext_term - 0.3 * ang_term

        # 指型门：该伸的弯了 / 该弯的伸了，直接封顶
        if (ext_a >= 0.5) != (ext_b >= 0.5):
            finger_sim = min(finger_sim, 0.68)
        sims.append(finger_sim)

    if not sims:
        return 0.0
    return 0.3 * (sum(sims) / len(sims)) + 0.7 * min(sims)


# snapshot 字典（model.snapshot() 产出，view.update() 消费）：
#   width, height, target{name,hint,keypoints,scores}|None, target_total,
#   player{keypoints,frame_size,preview,preview_encoding,category,category_conf}|None,
#   similarity, hold_progress, score, passed, completed, calibrating, calib_progress


class IGameView(ABC):
    """前端接口：被动视图。"""

    @abstractmethod
    def update(self, snapshot: dict) -> None:
        """按 snapshot 渲染一帧。"""
        ...

    @abstractmethod
    def on_key(self, handler) -> None:
        """订阅键盘事件。"""
        ...

    @abstractmethod
    def run(self) -> None:
        """进入界面主循环（GUI 版由 app.exec 驱动）。"""
        ...


class IHandSource(ABC):
    """后端接口：手部识别源。"""

    @abstractmethod
    def start(self, handler) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...
