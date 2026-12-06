# -*- coding: utf-8 -*-
"""演示用后端：新增一个 IHandSource 实现只需要这些（约 20 行）。

用途：答辩或录屏时演示"如何扩展后端"——把这个类接到 main.py 里，
游戏无需其他改动即可运行（不需要摄像头与模型，每帧给出固定手势）。

它实现了 contracts.IHandSource 的两个方法：
    start(handler)  起线程，按 fps 持续回调 handler(HandFrame)
    stop()          停止线程
"""

import threading

from contracts import HandFrame, IHandSource
from model import GESTURE_LIBRARY


class FixedGestureSource(IHandSource):
    """依次循环七个手势（每个保持约 1.5 秒），用于演示后端扩展。

    因为它会遍历全部手势，游戏里能真的看到逐题通过直到通关——
    说明新后端只要符合 IHandSource 契约，游戏逻辑无需任何改动。
    """

    def __init__(self, hold_seconds=1.5, fps=30):
        self._hold = hold_seconds
        self._fps = fps
        self._thread = None
        self._stop = None

    def start(self, handler):
        # 预先把手势库里每个手势的归一化坐标转成像素坐标帧
        frames = []
        for g in GESTURE_LIBRARY:
            pts = tuple((x * 100.0 + 320.0, y * 100.0 + 240.0)
                        for x, y in g["keypoints"])
            frames.append(HandFrame(keypoints=pts, width=640, height=480,
                                    category=g["name"], category_conf=0.99))
        per = max(1, int(self._hold * self._fps))
        self._stop = threading.Event()

        def loop():
            i = 0
            while not self._stop.is_set():
                handler(frames[(i // per) % len(frames)])
                i += 1
                self._stop.wait(1.0 / self._fps)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
