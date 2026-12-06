# -*- coding: utf-8 -*-
"""alt 替换扩展单元测试（pytest）：CLI 前端 + 手势帧回放后端。

- CliView：喂合法 snapshot 能渲染字符串且不崩溃、on_key 分发正确；
- ReplayHandSource：start 后能收到回调、stop 后线程干净退出；
- make_sample_frames：生成的帧通过 HandFrame 构造校验。

只依赖 contracts + 被测模块，不导入 model/presenter/view/recognition，
与 alt 实现的硬约束保持同口径。
"""

import io
import json
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "code"))

import contracts  # noqa: E402
from contracts import KEYPOINT_COUNT, HandFrame  # noqa: E402
from alt.cli_view import CliView  # noqa: E402
from alt.replay_hand_source import (  # noqa: E402
    ReplayHandSource,
    make_sample_frames,
)

W, H = 900, 320


def _snapshot(**over):
    """构造一份符合 contracts snapshot schema 的最小合法快照。"""
    from gestures_data import GESTURE_LIBRARY
    g = GESTURE_LIBRARY[0]
    snap = {
        "width": W,
        "height": H,
        "target": {
            "name": g["name"],
            "hint": g["hint"],
            "keypoints": list(g["keypoints"]),
            "scores": list(g["scores"]),
        },
        "target_total": len(GESTURE_LIBRARY),
        "player": {
            "keypoints": [(float(i) * 10.0, 100.0 + float(i)) for i in range(21)],
            "frame_size": (640, 480),
            "preview": None,
        },
        "similarity": 0.87,
        "hold_progress": 0.4,
        "score": 2,
        "passed": ["Open"],
        "other": "unknown-key-tolerance",  # schema 外键不应致命
    }
    snap.update(over)
    return snap


# ---------------------------------------------------------------------------
# CliView
# ---------------------------------------------------------------------------

def _make_view(interactive=False):
    buf = io.StringIO()
    return CliView(out=buf, interactive=interactive), buf


def test_cli_view_render_does_not_crash_and_contains_markers():
    view, buf = _make_view()
    view.update(_snapshot())
    text = buf.getvalue()
    assert isinstance(text, str) and len(text) > 0
    assert "o" in text                # 骨架关键点
    assert "*" in text                # 骨架连线
    assert "Open" in text             # 目标名
    assert "sim 0.87" in text         # 相似度
    assert "score:2" in text          # 分数


def test_cli_view_no_hand_and_none_similarity():
    """未检出手、无相似度时也应正常渲染（缺失字段不崩溃）。"""
    view, buf = _make_view()
    snap = _snapshot(player=None, similarity=None)
    view.update(snap)
    text = buf.getvalue()
    assert "NO HAND" in text
    assert "sim --" in text


def test_cli_view_no_target():
    view, buf = _make_view()
    view.update(_snapshot(target=None, target_total=0))
    text = buf.getvalue()
    assert "NO TARGET" in text


def test_cli_view_on_key_dispatch():
    view, _ = _make_view()
    received = []
    view.on_key(received.append)
    view._key_handler("R")  # 直接分发语义
    assert received == ["R"]


def test_cli_view_run_dispatches_step_r_q(monkeypatch):
    view, _ = _make_view()
    received = []
    view.on_key(received.append)
    answers = iter(["", "r", "q"])   # 空回车=STEP
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    view.run()
    assert received == ["STEP", "R", "Q"]


def test_cli_view_run_eof_reports_q(monkeypatch):
    """stdin 关闭（EOF）时应上报 Q 退出，不挂死。"""
    view, _ = _make_view()
    received = []
    view.on_key(received.append)
    monkeypatch.setattr("builtins.input",
                        lambda: (_ for _ in ()).throw(EOFError()))
    view.run()
    assert received == ["Q"]


# ---------------------------------------------------------------------------
# ReplayHandSource
# ---------------------------------------------------------------------------

def _write_hand_file(tmp_path, frames, width=640, height=480):
    path = os.path.join(str(tmp_path), "hands.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"width": width, "height": height, "frames": frames}, f)
    return path


def test_make_sample_frames_pass_handframe_validation():
    """样本帧必须能通过 HandFrame 构造校验（21 点/21 分、尺寸合法）。"""
    frames = make_sample_frames(10)
    assert len(frames) == 10
    for fr in frames:
        hf = HandFrame(
            keypoints=tuple((float(x), float(y)) for x, y in fr["keypoints"]),
            scores=tuple(float(s) for s in fr["scores"]),
            width=640, height=480,
        )
        assert len(hf.keypoints) == KEYPOINT_COUNT
        assert len(hf.scores) == KEYPOINT_COUNT


def test_make_sample_frames_animates():
    """张合动画：首尾帧指尖位置应有变化（确实在动）。"""
    frames = make_sample_frames(8)
    assert frames[0]["keypoints"][8] != frames[-1]["keypoints"][8]


def test_replay_source_callbacks_and_clean_stop(tmp_path):
    """start 后能收到 HandFrame 回调；stop 后线程退出、不再回调。"""
    frames = make_sample_frames(6)
    path = _write_hand_file(tmp_path, frames)
    source = ReplayHandSource(path, fps=60)

    received = []
    lock = threading.Lock()

    def handler(frame):
        with lock:
            received.append(frame)

    source.start(handler)
    deadline = time.time() + 5.0
    while time.time() < deadline:
        with lock:
            if len(received) >= 5:
                break
        time.sleep(0.02)
    with lock:
        assert len(received) >= 5
        assert all(isinstance(p, HandFrame) for p in received)
        assert received[0].width == 640 and received[0].height == 480

    source.stop()
    source.stop()  # 重复 stop 应无害
    assert not source._thread.is_alive()
    with lock:
        n_before = len(received)
    time.sleep(0.15)
    with lock:
        assert len(received) == n_before  # stop 后不再回调


def test_replay_source_loops_and_start_is_idempotent(tmp_path):
    """播完一轮应循环；重复 start 无害。"""
    frames = make_sample_frames(4)
    path = _write_hand_file(tmp_path, frames)
    source = ReplayHandSource(path, fps=120)
    received = []
    lock = threading.Lock()

    def handler(frame):
        with lock:
            received.append(frame)

    source.start(handler)
    source.start(handler)  # 重复 start 无害
    deadline = time.time() + 5.0
    while time.time() < deadline:
        with lock:
            if len(received) >= 8:  # 超过一轮 ⇒ 循环回放生效
                break
        time.sleep(0.02)
    with lock:
        assert len(received) >= 8
    source.stop()


def test_replay_source_missing_frame_reports_none(tmp_path):
    """miss 帧按契约回调 handler(None)（本帧未检出手）。"""
    path = _write_hand_file(tmp_path, [{"miss": True}])
    source = ReplayHandSource(path, fps=60)
    received = []
    source.start(received.append)
    deadline = time.time() + 5.0
    while time.time() < deadline and len(received) < 2:
        time.sleep(0.02)
    source.stop()
    assert received, "miss 帧也应触发回调"
    assert all(p is None for p in received)


def test_replay_source_bad_file_raises(tmp_path):
    """keypoints 数量不对的坏文件：构造期就抛 ValueError。"""
    path = os.path.join(str(tmp_path), "bad.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"frames": [{"keypoints": [[0, 0]] * 3,
                               "scores": [1.0] * 3}]}, f)
    with pytest.raises(ValueError):
        ReplayHandSource(path)


def test_alt_implements_contracts():
    """替换实现必须与主实现遵守同一契约。"""
    assert issubclass(CliView, contracts.IGameView)
    assert issubclass(ReplayHandSource, contracts.IHandSource)
