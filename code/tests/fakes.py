# -*- coding: utf-8 -*-
"""测试替身（Fake）：不依赖摄像头/mediapipe 的 IHandSource 实现。

FakeHandSource：daemon 线程按固定帧率循环回调 canned HandFrame 列表
（播完从头循环），start/stop 语义与 MediaPipeHandSource 一致——
供 Presenter / View 联调与单元测试使用，替代真实后端。
"""

import threading
import time

from contracts import KEYPOINT_COUNT, IHandSource


class FakeHandSource(IHandSource):
    """按固定帧率循环播放 canned 帧列表的假后端。

    - start(handler)：启动 daemon 线程，每 1/fps 秒回调
      handler(frames[i])，i 递增、到末尾回 0（循环播放）。
    - stop()：置事件标志 + join，干净退出；幂等，未 start 时调用安全。
    - frames 为空时不回调（线程空转等待 stop），仍保证可正常 stop。
    """

    def __init__(self, frames, fps=30):
        self._frames = list(frames)
        self._fps = max(1, int(fps))
        self._handler = None
        self._thread = None
        self._stop_event = None
        self._count = 0

    @property
    def thread(self):
        """最近一次 start 创建的回调线程（未启动过为 None）。"""
        return self._thread

    @property
    def callback_count(self):
        """已回调次数（测试断言用；跨线程读，仅作量级参考）。"""
        return self._count

    # -- IHandSource --------------------------------------------------------

    def start(self, handler):
        """启动回调线程（幂等）。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._handler = handler
        self._count = 0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop,
                                        name="FakeHandSource", daemon=True)
        self._thread.start()

    def stop(self):
        """置停止标志 + join，干净退出（幂等；未 start 时调用安全）。"""
        if self._stop_event is not None:
            self._stop_event.set()
        thread = self._thread
        self._stop_event = None
        if thread is not None and thread.is_alive() \
                and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    # -- 回调线程 ------------------------------------------------------------

    def _loop(self):
        """固定帧率循环回调 canned 帧（子线程内运行）。"""
        stop_event = self._stop_event  # 线程内固定引用，防 stop() 清空属性
        handler = self._handler
        interval = 1.0 / self._fps
        index = 0
        while not stop_event.is_set():
            if self._frames:
                handler(self._frames[index % len(self._frames)])
                index += 1
                self._count += 1
            # 按 fps 限速，stop 后最多再等一个周期即退出
            stop_event.wait(interval)


def make_hand_frame(keypoints=None, width=640, height=480, score=0.9):
    """构造一个 HandFrame（默认：全部关键点等距排列的占位手型）。

    keypoints 为 None 时生成一个几何上稳定的手型占位（关键点等距网格），
    归一化可正常计算（掌宽 > 0）。测试/联调通用。
    """
    from contracts import HandFrame

    if keypoints is None:
        keypoints = tuple((float(i % 5) * 20.0 + 100.0,
                           float(i // 5) * 20.0 + 100.0)
                          for i in range(KEYPOINT_COUNT))
    scores = (score,) * KEYPOINT_COUNT
    return HandFrame(keypoints=tuple(keypoints), scores=scores,
                     width=width, height=height)
