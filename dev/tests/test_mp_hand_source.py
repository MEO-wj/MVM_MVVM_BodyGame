# -*- coding: utf-8 -*-
"""后端识别源单元测试：MediaPipeHandSource（无 mediapipe 环境，测纯函数与线程语义）。

landmarks_to_hand / 置信度映射用 dict landmarks 验证（MediaPipe Landmark
是带属性对象，_field 已兼容两种）；线程语义与回放源同构。
"""

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "code"))

from contracts import (  # noqa: E402
    KEYPOINT_COUNT,
    HandFrame,
    IHandSource,
)
from recognition.mp_hand_source import (  # noqa: E402
    MediaPipeHandSource,
    landmarks_to_hand,
)

W, H = 640, 480


def _lm(x=0.1, y=0.2, visibility=0.99):
    return {"x": x, "y": y, "visibility": visibility}


# ---------------------------------------------------------------------------
# landmarks_to_hand 纯函数
# ---------------------------------------------------------------------------

def test_landmarks_to_hand_maps_coordinates():
    lms = [_lm(x=0.5, y=0.25)] * KEYPOINT_COUNT
    frame = landmarks_to_hand(lms, W, H)
    assert isinstance(frame, HandFrame)
    assert frame.keypoints[0] == (0.5 * W, 0.25 * H)
    # Hands 不输出有效 visibility：检出即全点有效（默认 1.0）
    assert frame.scores[0] == pytest.approx(1.0)
    assert all(s == 1.0 for s in frame.scores)
    assert frame.width == W and frame.height == H


def test_landmarks_to_hand_visibility_field_is_ignored():
    """回归守卫：landmark 自带的 visibility 字段不得影响 scores。

    背景（真实 bug）：MediaPipe Hands 不输出有效 visibility（恒 0.0），
    旧实现直接读该字段导致 scores 全 0 → Model 置信度门槛判每帧未检出
    → 相似度恒 0.00 而 View 照常画骨架。置信度语义由检测层
    （min_detection/min_tracking_confidence）承担。
    """
    lms = [{"x": 0.1, "y": 0.1, "visibility": 0.0}] * KEYPOINT_COUNT
    frame = landmarks_to_hand(lms, W, H)
    assert all(s == 1.0 for s in frame.scores), "visibility=0 不应污染 scores"
    # 显式 score 参数透传
    frame2 = landmarks_to_hand(lms, W, H, score=0.8)
    assert frame2.scores[0] == pytest.approx(0.8)


def test_landmarks_to_hand_missing_points_zero_filled():
    lms = [_lm()] * 10  # 不足 21
    frame = landmarks_to_hand(lms, W, H)
    assert len(frame.keypoints) == KEYPOINT_COUNT
    assert frame.keypoints[20] == (0.0, 0.0)
    assert frame.scores[20] == 0.0  # 缺失点置 0，交上层置信度门槛兜底
    assert frame.scores[0] == 1.0   # 存在点仍有效


def test_landmarks_to_hand_accepts_attribute_objects():
    """兼容 MediaPipe 真实类型（带属性对象，多余字段被忽略）。"""
    class LM:
        def __init__(self, x, y, v):
            self.x, self.y, self.visibility = x, y, v

    frame = landmarks_to_hand([LM(0.25, 0.75, 0.88)] * KEYPOINT_COUNT, W, H)
    assert frame.keypoints[10] == (0.25 * W, 0.75 * H)
    assert frame.scores[10] == pytest.approx(1.0)  # visibility 被忽略


# ---------------------------------------------------------------------------
# 线程语义（不进入真实识别循环：不开摄像头、不导入 mediapipe）
# ---------------------------------------------------------------------------

def test_source_implements_contract():
    assert issubclass(MediaPipeHandSource, IHandSource)


def test_stop_before_start_is_safe():
    source = MediaPipeHandSource(camera_index=0)
    source.stop()  # 未 start 时 stop 必须安全（幂等）


def test_lazy_import_no_error_on_construct():
    """无 mediapipe 环境下构造实例不报错（惰性导入约定）。"""
    source = MediaPipeHandSource(camera_index=9, fps=1)
    assert source.thread is None


# ---------------------------------------------------------------------------
# 并发竞态回归：start 后立即 stop（真实 bug：2026-11-28 替换矩阵验证时触发）
# ---------------------------------------------------------------------------

def test_stop_during_lazy_import_does_not_crash_thread(monkeypatch):
    """stop() 在识别线程仍在惰性导入依赖时被调用：线程必须安静退出。

    复现路径：start() 起线程 → 线程进入 _capture_loop 真实惰性导入
    mediapipe/cv2（耗时秒级）→ 主线程 stop() 置 _stop_event=None 并
    join(5s) → 线程随后的 stop_event 读取若晚于置空则曾崩溃
    （AttributeError: 'NoneType' object has no attribute 'is_set'）。
    """
    source = MediaPipeHandSource(camera_index=9)
    received = []
    source.start(received.append)
    thread = source.thread
    deadline = time.time() + 3.0
    while time.time() < deadline and not (thread is not None and thread.is_alive()):
        time.sleep(0.01)
    assert thread is not None and thread.is_alive()

    # 主线程立刻 stop：与线程内"惰性导入→取 stop_event 引用"存在竞态窗口
    source.stop()
    thread.join(timeout=10.0)
    assert not thread.is_alive(), "识别线程应在竞态兜底分支干净退出"
