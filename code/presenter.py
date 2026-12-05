"""Presenter 层：居中协调 Model 与 View 的游戏循环。"""

import threading
from typing import Optional

from PySide6.QtCore import QObject

from contracts import HandFrame, IGameView, IHandSource
from model import GameModel

# 30fps
TIMER_INTERVAL_MS = 33


class Presenter(QObject):
    """游戏主循环协调者：手部帧 → Model → View 的每帧粘合层。"""

    def __init__(self, model: GameModel, view: IGameView, hand_source: IHandSource):
        super().__init__()
        self._model = model
        self._view = view
        self._source = hand_source
        self._latest_hand = None                  # Optional[HandFrame]：识别源上报的最新帧
        self._hand_lock = threading.Lock()        # 保护 _latest_hand 的读写
        self._timer_id = None                     # startTimer 返回值；None = 未启动

        # 订阅识别回调（不用 .connect()，直接传方法引用）；start 内部持有
        # handler 引用，Presenter 无需保存返回值。
        self._source.start(self._on_hand)
        self._timer_id = self.startTimer(TIMER_INTERVAL_MS)

    # -- 识别回调（可能在识别子线程被调用） -----------------------------------

    def _on_hand(self, frame: Optional[HandFrame]) -> None:
        """IHandSource 回调：只保存最新帧，任何重活都留给主循环定时器。"""
        with self._hand_lock:
            self._latest_hand = frame

    def _get_latest_hand(self):
        """主线程取最新帧的统一入口（与 _on_hand 共用同一把锁）。"""
        with self._hand_lock:
            return self._latest_hand

    # -- 输入 ----------------------------------------------------------------

    def on_key(self, key: str) -> None:
        """View 上报的按键：R/r 重开一局；C/c 标定当前目标；STEP 单帧推进（CLI）。"""
        if key in ("R", "r"):
            self._model.reset()  # 无限模式无终局标志，重置即新一局
        elif key in ("C", "c"):
            # 标定：用接下来约 1 秒的真手样本替换当前目标的合成骨架
            self._model.start_calibration()
        elif key == "STEP":
            self._step_once()             # CLI 无事件循环时的手动单帧驱动
        # "Q"/"q"（退出请求）到此被忽略：由 View 主循环 / main.py 处理

    # -- 游戏循环（startTimer / timerEvent，禁用 QTimer） ---------------------

    def _step_once(self) -> None:
        """推进一帧：最新手部帧 → Model → View（无限模式，无终局分支）。"""
        self._model.on_hand(self._get_latest_hand())
        self._model.update()
        self._view.update(self._model.snapshot())

    def timerEvent(self, event) -> None:
        """GUI 模式每帧由 Qt 定时器驱动（约 30fps）；CLI 模式改由 STEP 键驱动。"""
        self._step_once()

    # -- 生命周期 ------------------------------------------------------------

    def stop(self) -> None:
        """停止识别源与定时器（View.run() 退出后由 main.py 调用）；可重复调用。"""
        self._source.stop()
        if self._timer_id is not None:
            self.killTimer(self._timer_id)
            self._timer_id = None
