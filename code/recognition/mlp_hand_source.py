# -*- coding: utf-8 -*-
"""第三后端：自训练 MLP 手势分类器（实现 contracts.IHandSource 装饰器）。"""

import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contracts import IHandSource, KEYPOINT_COUNT, normalize_hand

def _build_mlp(torch, num_classes=len(("palm","fist","like","point","peace","three","call")),
               input_dim=KEYPOINT_COUNT * 2):
    """构造与 backend_gesture.classifier.GestureMLP **结构一致**的网络。"""
    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, 128), torch.nn.ReLU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(64, num_classes),
    )


# MLP 训练时的类别顺序（必须与 backend_gesture/dataset.py 的 GESTURE_CLASSES
# 完全一致——模型输出第 i 维对应本元组第 i 项）。在此本地声明，使识别后端
# 不依赖训练包（recognition 与 backend_gesture 是并列的后端实现，互不引用）。
GESTURE_CLASSES = ("palm", "fist", "like", "point", "peace", "three", "call")

# 模型与手势模板同为 assets/ 下的运行时资源
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets", "mlp.pth")

# MLP 训练类别（HaGRID 命名） → 游戏手势库名（gestures_data.GESTURE_LIBRARY）。
# 两套命名源于数据源与游戏语义的差异，在此统一——Model 判定用游戏名比较。
MLP_TO_GAME = {
    "palm": "Open",       # 张掌
    "fist": "Fist",       # 拳头
    "like": "ThumbsUp",   # 点赞
    "point": "Point",     # 点指
    "peace": "Victory",   # 剪刀手
    "three": "Three",     # 三
    "call": "Six",        # 拇指+小指（打电话）
}


class MlpGestureSource(IHandSource):
    """MediaPipe 识别 + 自训练 MLP 分类的组合后端（装饰器模式）。"""

    def __init__(self, camera_index=0, fps=30, model_path=DEFAULT_MODEL_PATH,
                 confidence_gain=2.0):
        self._inner = None          # MediaPipeHandSource，惰性构造
        self._camera_index = camera_index
        self._fps = fps
        self._model_path = model_path
        self._confidence_gain = confidence_gain  # 命中类时置信度放大系数
        self._model = None
        self._model_err = None
        self._categories = (None, 0.0)   # 最近一帧 (类别, 置信度)
        self._lock = threading.Lock()

    @property
    def categories(self):
        """最近一帧的 MLP 分类结果 (类别名或 None, 置信度 0~1)。"""
        with self._lock:
            return self._categories

    def _load_model(self):
        """惰性加载 torch 与模型权重（未训练/缺依赖时降级为纯 MediaPipe）。"""
        try:
            import torch
            if not os.path.exists(self._model_path):
                self._model_err = f"模型文件不存在: {self._model_path}"
                return
            obj = torch.load(self._model_path, map_location="cpu",
                             weights_only=False)
            if isinstance(obj, dict) and obj and all(
                    isinstance(k, str) for k in obj.keys()):
                # state_dict：用本地网络结构 + 恢复权重
                model = _build_mlp(torch)
                model.load_state_dict(obj)
            else:
                # 兼容：整模型对象（早期产物）
                model = obj
            model.eval()
            self._model = model
        except Exception as exc:  # torch 缺失或模型损坏：记录原因并降级
            self._model_err = str(exc)

    def start(self, handler):
        """包装内部识别源：每帧先分类，再改写 scores 后回调。"""
        if self._inner is not None:
            return
        self._load_model()

        from .mp_hand_source import MediaPipeHandSource  # 同包内导入

        inner = MediaPipeHandSource(camera_index=self._camera_index, fps=self._fps)
        self._inner = inner

        def wrapped(frame):
            if frame is not None and self._model is not None:
                frame = self._classify(frame)
            elif frame is not None:
                # 无模型（未训练/缺依赖）：透传原始 scores，并附错误提示一次
                frame.scores = tuple(0.5 for _ in range(KEYPOINT_COUNT))
            handler(frame)

        self._wrapped = wrapped
        inner.start(wrapped)

    def stop(self):
        if self._inner is not None:
            self._inner.stop()
            self._inner = None

    # -- 分类 ---------------------------------------------------------------

    def _classify(self, frame):
        """HandFrame → 用 MLP 概率改写 scores 的 HandFrame（返回新对象）。"""
        import torch

        norm = normalize_hand(frame.keypoints)
        feats = torch.tensor([c for p in norm for c in p],
                             dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            prob = torch.softmax(self._model(feats), dim=1)[0]
        idx = int(prob.argmax())
        conf = float(prob[idx])
        game_name = MLP_TO_GAME.get(GESTURE_CLASSES[idx], GESTURE_CLASSES[idx])
        with self._lock:
            self._categories = (game_name, conf)

        from contracts import HandFrame
        # 把分类结果放进 HandFrame：Model 优先用 category 判定（类别相等
        # 即匹配），置信度直接作为相似度。scores 同时置为置信度，
        # 兼容只读 scores 的旧判定路径。
        return HandFrame(keypoints=frame.keypoints,
                         scores=tuple(conf for _ in range(KEYPOINT_COUNT)),
                         width=frame.width, height=frame.height,
                         preview=frame.preview,
                         category=game_name,
                         category_conf=conf)


if __name__ == "__main__":
    # 手动验收入口：打印每秒分类结果，Ctrl+C 退出
    import time

    src = MlpGestureSource()
    latest = []
    src.start(latest.append)
    if src._model is None:
        print(f"[warn] 模型未加载（{src._model_err}），运行在降级模式")
    print("分类运行中，Ctrl+C 退出……")
    try:
        while True:
            time.sleep(1.0)
            frame = latest[-1] if latest else None
            cat = src.categories
            status = f"{cat[0]} {cat[1]:.2f}" if cat[0] else "未检出"
            print(f"  手: {'检出' if frame is not None else '无'}  分类: {status}")
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
