# -*- coding: utf-8 -*-
"""扩展 B：手势帧回放后端，实现 contracts.IHandSource。"""

import json
import math
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contracts import (  # noqa: E402
    KEYPOINT_COUNT,
    IHandSource,
    normalize_hand,
)

# 手部关键点下标（取值与 contracts 常量一致，仅为可读性重复书写）
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

DEFAULT_FPS = 30
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480

# 演示动画用的手型骨架（构造坐标系：腕=原点，指向上）
_MCP_POS = ((-0.38, 1.10), (-0.05, 1.15), (0.28, 1.12), (0.62, 1.00))
_SEG_FINGERS = (0.42, 0.32, 0.26)
_SEG_THUMB = (0.30, 0.28, 0.24)
_THUMB_ROOT = (-0.45, 0.35)


def _finger_chain(mcp, angle_deg, curl_deg, segments):
    """从指根沿 angle_deg 方向放样指骨链，每节方向累加 curl_deg。"""
    pts = []
    ang = angle_deg
    x, y = mcp
    for seg_len in segments:
        rad = math.radians(ang)
        x += seg_len * math.cos(rad)
        y += seg_len * math.sin(rad)
        pts.append((x, y))
        ang += curl_deg
    return pts


def _hand_at(openness: float) -> tuple:
    """构造 openness∈[0,1] 的手（1=全张开，0=握拳），构造坐标系。"""
    curl = (1.0 - openness) * 80.0
    pts = [(0.0, 0.0)]  # wrist
    # 拇指链 4 点：根锚点 + 三节
    thumb = [_THUMB_ROOT]
    thumb.extend(_finger_chain(_THUMB_ROOT, 150.0, curl * 0.7, _SEG_THUMB))
    pts.extend(thumb)
    # 四指各 4 点（MCP + 三节）
    for i, mcp in enumerate(_MCP_POS):
        pts.append(mcp)
        pts.extend(_finger_chain(mcp, 78.0 + 12.0 * i, curl, _SEG_FINGERS))
    assert len(pts) == KEYPOINT_COUNT, f"手型构造 {len(pts)} 点，应为 {KEYPOINT_COUNT}"
    return tuple(pts)


def make_sample_frames(frame_count=60, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT,
                       mirrored=True):
    """生成 frame_count 帧五指张合动画（21 关键点像素坐标）。"""
    cx, cy = width / 2.0, height / 2.0
    scale = width / 6.0
    frames = []
    for i in range(frame_count):
        openness = (1.0 + math.sin(2.0 * math.pi * i / max(1, frame_count))) / 2.0
        pts = _hand_at(openness)
        # 构造坐标系（+y 向下为屏幕习惯）→ 像素：y 翻转 + 缩放 + 平移
        pix = [(cx + x * scale, cy - y * scale) for x, y in pts]
        if mirrored:
            pix = [(width - x, y) for x, y in pix]
        frames.append({
            "keypoints": [[round(x, 2), round(y, 2)] for x, y in pix],
            "scores": [1.0] * KEYPOINT_COUNT,
        })
    return frames


def save_json(frames, path, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT):
    """把帧序列写成 ReplayHandSource 可读的帧序列 JSON 文件。"""
    payload = {"width": int(width), "height": int(height), "frames": frames}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return path


def _validate_frame(raw, index, width, height):
    """校验并转换一帧原始 dict → HandFrame；格式不符抛 ValueError。"""
    if not isinstance(raw, dict):
        raise ValueError("帧 %d 不是对象（应为 {keypoints, scores}）" % index)

    keypoints = raw.get("keypoints")
    if not isinstance(keypoints, list) or len(keypoints) != KEYPOINT_COUNT:
        raise ValueError("帧 %d keypoints 需要 %d 个，实际 %s"
                         % (index, KEYPOINT_COUNT,
                            len(keypoints) if isinstance(keypoints, list) else keypoints))

    pts = []
    for i, kp in enumerate(keypoints):
        if (not isinstance(kp, (list, tuple)) or len(kp) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           for v in kp)):
            raise ValueError("帧 %d 关键点 %d 应为 [x, y] 数字对，实际 %r" % (index, i, kp))
        pts.append((float(kp[0]), float(kp[1])))

    scores = raw.get("scores", [1.0] * KEYPOINT_COUNT)
    if not isinstance(scores, list) or len(scores) != KEYPOINT_COUNT:
        raise ValueError("帧 %d scores 需要 %d 个，实际 %s"
                         % (index, KEYPOINT_COUNT,
                            len(scores) if isinstance(scores, list) else scores))
    for i, s in enumerate(scores):
        if not isinstance(s, (int, float)) or isinstance(s, bool):
            raise ValueError("帧 %d scores[%d] 应为数字，实际 %r" % (index, i, s))

    from contracts import HandFrame
    return HandFrame(keypoints=tuple(pts),
                     scores=tuple(float(s) for s in scores),
                     width=width, height=height)


class ReplayHandSource(IHandSource):
    """从 JSON 帧序列文件回放 HandFrame 的 IHandSource 实现（daemon 线程驱动）。"""

    def __init__(self, path, fps=DEFAULT_FPS, loop=True):
        """载入帧序列文件并校验格式（坏文件在构造期就失败）。"""
        self._path = path
        self._fps = max(1.0, float(fps))
        self._loop = bool(loop)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("帧序列文件顶层应为 JSON 对象")

        self._width = int(data.get("width", DEFAULT_WIDTH))
        self._height = int(data.get("height", DEFAULT_HEIGHT))
        frames_raw = data.get("frames")
        if not isinstance(frames_raw, list):
            raise ValueError('帧序列文件缺少 "frames" 数组')

        miss = [None] * len(frames_raw)
        self._frames = tuple(
            miss[i] if isinstance(raw, dict) and raw.get("miss")
            else _validate_frame(raw, i, self._width, self._height)
            for i, raw in enumerate(frames_raw)
        )

        self._handler = None
        self._thread = None
        self._stop_event = threading.Event()

    # -- IHandSource -------------------------------------------------------

    def start(self, handler):
        """启动回放线程：按 fps 逐帧回调 handler(HandFrame | None)。重复调用无害。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._handler = handler
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="ReplayHandSource",
                                        daemon=True)
        self._thread.start()

    def stop(self):
        """请求退出并等待回放线程结束（干净停止，可重复调用）。"""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    # -- 内部 ---------------------------------------------------------------

    def _run(self):
        """回放循环（子线程）：逐帧回调，loop=True 时从头循环。"""
        interval = 1.0 / self._fps
        handler = self._handler
        playing = True
        while playing and not self._stop_event.is_set():
            for frame in self._frames:
                if self._stop_event.is_set():
                    break
                try:
                    handler(frame)
                except Exception:
                    pass  # 上游回调异常不终止回放线程
                if self._stop_event.wait(interval):
                    break
            if not self._loop:
                playing = False


# 手动验收入口（不参与自动化测试）

if __name__ == "__main__":
    import tempfile
    frames = make_sample_frames(30)
    path = os.path.join(tempfile.mkdtemp(), "sample_hands.json")
    save_json(frames, path)
    print("示例帧已写入", path)
    src = ReplayHandSource(path, fps=10)
    n = []
    src.start(n.append)
    import time as _t
    _t.sleep(1.5)
    src.stop()
    print("回放 %d 帧回调完成" % len(n))
