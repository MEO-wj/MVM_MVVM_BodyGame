# -*- coding: utf-8 -*-
"""报告插图生成工具：架构图 + GUI/CLI 运行截图（offscreen 渲染）。"""

import os
import sys

CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "code")
sys.path.insert(0, os.path.abspath(CODE))

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "..", "figures")


def _ensure_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)


# fig1：架构图（matplotlib 绘制 MVP 分层与替换实现）

def _trim_whitespace(path, pad=16):
    """裁掉图片四周白边（报告里同样宽度下图更大）。"""
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(path).convert("RGB")
        a = np.array(im)
        mask = (a < 245).any(axis=2)
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        if len(rows) == 0 or len(cols) == 0:
            return path
        box = (max(0, cols[0] - pad), max(0, rows[0] - pad),
               min(im.width, cols[-1] + pad), min(im.height, rows[-1] + pad))
        im.crop(box).save(path)
    except Exception:
        pass
    return path


def gen_architecture():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    # 中文渲染：按优先级探测本机 CJK 字体（macOS/Linux/Windows 通吃）
    available = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("PingFang SC", "Hiragino Sans GB", "Arial Unicode MS",
                      "STHeiti", "Microsoft YaHei", "Noto Sans CJK SC",
                      "WenQuanYi Zen Hei"):
        if candidate in available:
            matplotlib.rcParams["font.family"] = [candidate, "DejaVu Sans"]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, text, fc, fontsize=10.5, style="round,pad=0.6"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle=style, linewidth=1.2,
                                    edgecolor="#444444", facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize)

    def arrow(x0, y0, x1, y1, dashed=False, color="#333333"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                     arrowstyle="-|>", mutation_scale=16,
                                     linewidth=1.6, color=color,
                                     linestyle="--" if dashed else "-"))

    # 顶层：组装入口
    box(33, 52, 34, 7, "main.py  组装入口\n（唯一知道具体类的地方，依赖注入）", "#ffe9a8")
    # 契约层（横跨）
    ax.text(50, 47.5, "contracts.py  契约层：IGameView / IHandSource / HandFrame / 归一化·相似度",
            ha="center", fontsize=9.5, color="#7a4f00",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff3cd", edgecolor="#d0a800"))
    # 中层：View 与 三个后端实现
    box(2, 33, 24, 9, "view.py  View\nIGameView 实现\n(被动视图)", "#bcd9f7")
    box(29, 33, 20, 9, "MediaPipeHandSource\n几何模板匹配", "#bcd9f7")
    box(51, 33, 20, 9, "MlpGestureSource\n自训练分类器", "#bcd9f7")
    box(73, 33, 25, 9, "ReplayHandSource\nJSON 帧回放", "#bcd9f7")
    # Presenter
    box(30, 18, 40, 7.5, "presenter.py  Presenter\n（只依赖契约抽象，30fps startTimer）", "#d4f0c0")
    # 底层：Model + 手势库 / 训练包 / 替换前端
    box(30, 4, 19, 8, "model.py  Model\n（规则 + 手势模板）", "#f3c9c0")
    box(52, 4, 20, 8, "backend_gesture/  训练\n(HaGRID + PyTorch MPS)", "#e6d5f2")
    box(2, 18, 24, 8, "alt/cli_view.py  CliView\n（替换前端，终端字符）", "#e8e8e8")

    # 依赖箭头
    arrow(40, 52, 14, 42)      # main → View
    arrow(50, 52, 39, 42)      # main → MediaPipe
    arrow(55, 52, 61, 42)      # main → MLP
    arrow(62, 52, 82, 42)      # main → Replay
    arrow(14, 33, 34, 25)      # View → Presenter
    arrow(39, 33, 44, 25)      # MediaPipe → Presenter
    arrow(61, 33, 56, 25)      # MLP → Presenter
    arrow(82, 33, 66, 25)      # Replay → Presenter
    arrow(40, 18, 39, 12)      # Presenter → Model
    arrow(14, 26, 14, 33, dashed=True)   # CliView ⇒ View（同契约）
    arrow(62, 12, 62, 18, dashed=True)   # 训练 → 产物供推理
    ax.text(68, 15, "产出\nstate_dict", fontsize=8, color="#6b4c8a", ha="center")

    ax.set_title("体感手势匹配游戏 · MVP 架构与替换扩展（虚线 = 同一契约的替换实现）",
                 fontsize=12.5)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "系统架构图.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return _trim_whitespace(path)


# fig2/fig3：GUI / CLI 运行截图（同一 snapshot 喂两个前端 = 可替换性直接证据）

CAM_FRAME_PATH = "/tmp/cam_frame.npy"   # 可选：真实摄像头帧
DEMO_IMAGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "dataset", "hagrid_7cls")     # HaGRID 真实手势照片（可选）


def _detect_hand_from_image(path):
    """用 MediaPipe Hands 从真实照片提取 21 关键点（返回 (img_bgr, keypoints)）。"""
    try:
        import cv2
        import mediapipe as mp
        img = cv2.imread(path)
        if img is None:
            return None, None
        hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                         min_detection_confidence=0.5)
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        hands.close()
        if not res.multi_hand_landmarks:
            return None, None
        h, w = img.shape[:2]
        lms = res.multi_hand_landmarks[0].landmark
        return img, [(lm.x * w, lm.y * h) for lm in lms]
    except Exception:
        return None, None


def _make_snapshot():
    """构造报告用 snapshot：真实手势照片 + MediaPipe 真实骨架。"""
    import os
    from model import GESTURE_LIBRARY
    g = next(x for x in GESTURE_LIBRARY if x["name"] == "Victory")
    # 程序化构造一个玩家手（剪刀手），像素坐标在 640x480 帧内
    import math
    from alt.replay import _hand_at
    pts = _hand_at(0.75)
    cx, cy, scale = 320.0, 240.0, 90.0
    pix = [(cx + x * scale, cy - y * scale) for x, y in pts]

    # 首选：HaGRID 真实手势照片 + MediaPipe 真实检测骨架
    preview = None
    frame_size = (640, 480)
    # 依次尝试各手势目录（HaGRID 原文目录名），取第一张能检出完整手的照片
    for cls_dir in ("peace", "palm", "point", "like", "three", "call", "fist"):
        demo_dir = os.path.join(DEMO_IMAGE_DIR, cls_dir)
        if not os.path.isdir(demo_dir):
            continue
        for fname in sorted(os.listdir(demo_dir))[:20]:
            if not fname.endswith((".jpg", ".png")):
                continue
            img, kps = _detect_hand_from_image(os.path.join(demo_dir, fname))
            if img is not None and kps:
                preview = img
                frame_size = (img.shape[1], img.shape[0])
                pix = kps          # 真实检测结果，与照片中的手完全贴合
                break
        if preview is not None:
            break
    return {
        "width": 800, "height": 640,
        "target": {"name": g["name"], "hint": g["hint"],
                   "keypoints": list(g["keypoints"]), "scores": list(g["scores"])},
        "target_total": len(GESTURE_LIBRARY),
        "player": {"keypoints": pix, "frame_size": frame_size, "preview": preview,
                   "preview_encoding": "bgr24", "category": "Victory",
                   "category_conf": 0.92},
        "similarity": 0.93, "hold_progress": 0.72,
        "score": 5, "passed": ["Open", "Fist", "ThumbsUp", "Point", "Three"],
        "completed": False,
    }


def gen_gui_screenshot():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from view import MainView
    view = MainView()
    view.update(_make_snapshot())

    path = os.path.join(OUT_DIR, "游戏主界面.png")
    view.grab().save(path)
    return path


def gen_cli_screenshot():
    import io
    from alt.cli_view import CliView
    buf = io.StringIO()
    view = CliView(out=buf, interactive=False)
    view.update(_make_snapshot())   # 单帧（多帧会重叠打印）

    # 用 matplotlib 把终端文本渲染成图（等宽字体 + 深色底）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text = buf.getvalue()
    lines = text.splitlines()
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=150)
    fig.patch.set_facecolor("#101418")
    ax.set_facecolor("#101418")
    ax.axis("off")
    ax.text(0.01, 0.99, "\n".join(lines), family="monospace", fontsize=8.6,
            color="#dddddd", va="top", ha="left", linespacing=1.08)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    path = os.path.join(OUT_DIR, "终端界面.png")
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main():
    _ensure_out_dir()
    for fn in (gen_architecture, gen_gui_screenshot, gen_cli_screenshot):
        path = fn()
        print("已生成:", os.path.normpath(path))


if __name__ == "__main__":
    main()
