# -*- coding: utf-8 -*-
"""后端识别源：MediaPipe Hands 实现 contracts.IHandSource。"""

import sys
import threading
import time

from contracts import IHandSource, KEYPOINT_COUNT, HandFrame

# MediaPipe Hands 21 landmark 顺序与 contracts.KEYPOINT_ORDER 完全一致，
# 无需映射表；置信度取 landmark.visibility（Hands 模型恒 ≈0.99，正常现象）。

DEFAULT_FPS = 30
VISIBILITY_THRESHOLD = 0.5


# 纯函数：landmarks → HandFrame（不依赖 mediapipe 类型，便于无依赖环境测试）

def _field(landmark, name, default=0.0):
    """读 landmark 字段：兼容 dict 与带属性对象（MediaPipe Landmark 属后者）。"""
    if isinstance(landmark, dict):
        return landmark.get(name, default)
    return getattr(landmark, name, default)


def landmarks_to_hand(landmarks, width, height, score=1.0):
    """MediaPipe Hands 21 landmarks → HandFrame（纯函数）。"""
    keypoints = []
    scores = []
    total = len(landmarks)
    for i in range(KEYPOINT_COUNT):
        if 0 <= i < total:
            lm = landmarks[i]
            x = float(_field(lm, "x")) * width
            y = float(_field(lm, "y")) * height
            pts_score = float(score)
        else:  # 越界/缺失：坐标与置信度归零
            x = y = 0.0
            pts_score = 0.0
        keypoints.append((x, y))
        scores.append(pts_score)
    return HandFrame(keypoints=tuple(keypoints), scores=tuple(scores),
                     width=int(width), height=int(height))


# 后端实现

class MediaPipeHandSource(IHandSource):
    """摄像头 + MediaPipe Hands 后端。"""

    def __init__(self, camera_index=0, fps=DEFAULT_FPS,
                 detection_confidence=VISIBILITY_THRESHOLD,
                 tracking_confidence=VISIBILITY_THRESHOLD,
                 model_complexity=1, attach_preview=True):
        self._camera_index = camera_index
        self._fps = max(1, int(fps))
        self._detection_confidence = detection_confidence
        self._tracking_confidence = tracking_confidence
        self._model_complexity = model_complexity
        self._attach_preview = attach_preview  # True 时 HandFrame 附带 BGR 预览帧
        self._handler = None
        self._thread = None
        self._stop_event = None

    @property
    def thread(self):
        """最近一次 start 创建的识别线程（未启动过为 None）。"""
        return self._thread

    # -- IHandSource --------------------------------------------------------

    def start(self, handler):
        """启动后台识别线程（幂等；本方法不触发 mediapipe 导入）。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._handler = handler
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._capture_loop, name="MediaPipeHandSource", daemon=True)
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

    # -- 后台识别线程 --------------------------------------------------------

    def _capture_loop(self):
        """识别主循环（子线程内运行；mediapipe/cv2 惰性导入在此发生）。"""
        try:
            import cv2
            import mediapipe as mp
        except ImportError as exc:  # 未安装依赖：报错收线程，绝不崩进程
            print("[mp_hand_source] 缺少依赖，请 pip install mediapipe "
                  "opencv-python：{}".format(exc), file=sys.stderr)
            return

        stop_event = self._stop_event  # 线程内固定引用，防 stop() 清空属性
        handler = self._handler
        if stop_event is None:
            # 竞态兜底：start 后线程还在导入 mediapipe（耗时数秒）时被 stop()，
            # stop 的 join(5s) 超时后会把 _stop_event 置 None；此时直接退出。
            return
        interval = 1.0 / self._fps
        try:
            hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=self._detection_confidence,
                min_tracking_confidence=self._tracking_confidence,
                model_complexity=self._model_complexity,
            )
        except Exception as exc:
            print("[mp_hand_source] Hands 初始化失败: {}".format(exc),
                  file=sys.stderr)
            return
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            print("[mp_hand_source] 摄像头 {} 打开失败".format(self._camera_index),
                  file=sys.stderr)
            hands.close()
            self._emit(handler, None)
            return
        try:
            while not stop_event.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._emit(handler, None)  # 取帧失败按"未检出"上报
                    stop_event.wait(interval)
                    continue
                frame = cv2.flip(frame, 1)  # 水平镜像：自拍镜子模式
                height, width = frame.shape[:2]
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.multi_hand_landmarks:
                    hand_frame = landmarks_to_hand(
                        result.multi_hand_landmarks[0].landmark, width, height)
                    if self._attach_preview:
                        # 镜像 BGR 帧按引用携带（只读约定）；View 解码显示
                        hand_frame.preview = frame
                    self._emit(handler, hand_frame)
                else:
                    self._emit(handler, None)  # 本帧未检出手
                remaining = interval - (time.monotonic() - t0)
                if remaining > 0:
                    stop_event.wait(remaining)  # 按 fps 限速，可被 stop 打断
        finally:
            cap.release()
            hands.close()

    @staticmethod
    def _emit(handler, frame):
        """回调兜底：handler 异常不能拖垮识别线程（回调来自子线程）。"""
        try:
            handler(frame)
        except Exception as exc:
            print("[mp_hand_source] handler 回调异常: {}".format(exc),
                  file=sys.stderr)


# 手动验收入口（不参与自动化测试）

def _preview():
    """打印实时检出状态（每秒一次），Ctrl+C 退出并干净 stop。"""
    latest = []
    source = MediaPipeHandSource()
    source.start(latest.append)  # latest[-1] 恒为最新回调（None 或 HandFrame）
    print("识别运行中，Ctrl+C 退出……")
    try:
        while True:
            time.sleep(1.0)
            frame = latest[-1] if latest else None
            if frame is None:
                print("  未检出手")
            else:
                wrist = frame.keypoints[0]
                print("  检出: wrist=({:.0f},{:.0f}) 帧尺寸={}x{} preview={}".format(
                    wrist[0], wrist[1], frame.width, frame.height,
                    "有" if frame.preview is not None else "无"))
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        print("已停止。")


if __name__ == "__main__":
    _preview()
