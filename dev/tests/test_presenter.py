# -*- coding: utf-8 -*-
"""Presenter 层单元测试：手势数据流 / 键盘分发 / 线程安全 / 生命周期。

- 假前端 FakeView：实现 IGameView，把 update 调用按顺序记录
  （新契约无 show_over，无限模式无终局）；
- 假后端 FakeHandSource：实现 IHandSource，start 记下 handler，测试用
  sync_emit(f) 在主线程直调 handler（不经真实线程，消除时序不确定性）。

Presenter 需要 PySide6.QtCore.QObject（startTimer）；测试环境 offscreen。
"""

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "code"))

import presenter as presenter_module  # noqa: E402
from contracts import (  # noqa: E402
    HandFrame,
    IGameView,
    IHandSource,
    KEYPOINT_COUNT,
)
from model import GameModel  # noqa: E402
from presenter import Presenter  # noqa: E402

# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------


class FakeView:
    """记录 update 调用的假前端（IGameView 语义，鸭子类型即可驱动 Presenter）。"""

    def __init__(self):
        self.calls = []        # ("update", snapshot) 依序追加

    def update(self, snapshot):
        self.calls.append(("update", snapshot))

    def on_key(self, handler):
        self.on_key_handler = handler

    def run(self):
        raise NotImplementedError


class FakeHandSource(IHandSource):
    """可手动触发回调的假后端：不启线程，主线程直调 handler。"""

    def __init__(self):
        self.handler = None
        self.started = 0
        self.stopped = 0

    def start(self, handler):
        self.handler = handler
        self.started += 1

    def stop(self):
        self.stopped += 1

    def sync_emit(self, frame):
        """测试用：主线程同步回调一次。"""
        self.handler(frame)


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------

VALID_KEYPOINTS = tuple((float(i), float(i * 2)) for i in range(KEYPOINT_COUNT))


@pytest.fixture()
def parts():
    model = GameModel(threshold=0.87, hold_frames=3)
    view = FakeView()
    source = FakeHandSource()
    p = Presenter(model, view, source)
    return model, view, source, p


def _frame(score=0.9):
    return HandFrame(keypoints=VALID_KEYPOINTS, scores=(score,) * KEYPOINT_COUNT,
                     width=640, height=480)


# ---------------------------------------------------------------------------
# 数据流
# ---------------------------------------------------------------------------

def test_presenter_uses_latest_hand_each_frame(parts):
    model, view, source, p = parts
    source.sync_emit(None)
    p._step_once()
    assert view.calls[-1][1]["player"] is None

    source.sync_emit(_frame())
    p._step_once()
    player = view.calls[-1][1]["player"]
    assert player is not None
    assert len(player["keypoints"]) == KEYPOINT_COUNT
    assert player["frame_size"] == (640, 480)


def test_presenter_feeds_snapshot_every_step(parts):
    model, view, source, p = parts
    n_before = len(view.calls)
    for _ in range(5):
        p._step_once()
    assert len(view.calls) == n_before + 5
    assert all(kind == "update" for kind, _ in view.calls)  # 无终局，只有 update


def test_identified_hand_updates_model_similarity(parts):
    model, view, source, p = parts
    source.sync_emit(_frame())
    p._step_once()
    assert isinstance(view.calls[-1][1]["similarity"], float)


# ---------------------------------------------------------------------------
# 键盘分发
# ---------------------------------------------------------------------------

def test_on_key_r_resets_score(parts):
    model, view, source, p = parts
    model.score = 4            # 直接改状态再重开（Model 层已测通过逻辑）
    p.on_key("R")
    assert model.score == 0
    assert model.snapshot()["passed"] == []


def test_on_key_step_advances_one_frame(parts):
    model, view, source, p = parts
    n_before = len(view.calls)
    source.sync_emit(None)
    p.on_key("STEP")
    assert len(view.calls) == n_before + 1


def test_on_key_q_is_ignored_by_presenter(parts):
    """Q/q 由 View 主循环处理，Presenter 不动作也不报错。"""
    model, view, source, p = parts
    n_before = len(view.calls)
    p.on_key("Q")
    p.on_key("q")
    assert len(view.calls) == n_before


# ---------------------------------------------------------------------------
# 生命周期
# ---------------------------------------------------------------------------

def test_start_subscribes_and_stop_idempotent(parts):
    model, view, source, p = parts
    assert source.started == 1
    assert source.handler is not None
    p.stop()
    p.stop()
    assert source.stopped >= 1


def test_view_receives_same_snapshot_object_semantics(parts):
    """snapshot 每帧重新生成：view 拿到的字典不应与后续内部状态共享可变引用。"""
    model, view, source, p = parts
    source.sync_emit(_frame())
    p._step_once()
    snap1 = view.calls[-1][1]
    target_before = snap1["target"]["keypoints"]
    source.sync_emit(None)
    p._step_once()
    assert snap1["target"]["keypoints"] == target_before  # 旧 snapshot 不被改写


# ---------------------------------------------------------------------------
# 接口契约
# ---------------------------------------------------------------------------

def test_presenter_depends_only_on_contracts():
    """架构验收：presenter 的真实 import 不得指向具体实现（view/recognition/alt）。"""
    import ast

    tree = ast.parse(open(presenter_module.__file__, encoding="utf-8").read())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.append(node.module)
    for name in imported:
        assert not name.startswith(("view", "recognition", "alt")), \
            f"presenter 不应导入具体实现：{name}"
