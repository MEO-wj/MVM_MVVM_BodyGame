# -*- coding: utf-8 -*-
"""View 层：PySide6 双栏被动视图（手势匹配游戏前端）。"""

import os
import shutil
import subprocess

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMainWindow, QWidget

from contracts import (
    HAND_CONNECTIONS,
    IGameView,
    KEYPOINT_COUNT,
    PREVIEW_ENCODING_BGR,
)

# 布局尺寸（像素）：4:3 竖版，摄像头画面铺满，目标手势为左上浮层卡片
WINDOW_WIDTH = 800
HUD_HEIGHT = 44
FIELD_HEIGHT = 596                      # 游戏区高：800×596 ≈ 4:3
WINDOW_HEIGHT = FIELD_HEIGHT + HUD_HEIGHT  # 总高 640

# 目标手势浮层卡片（左上角，半透明圆角）
CARD_X = 16
CARD_Y = 16
CARD_W = 218
CARD_H = 268
CARD_PADDING = 12


class _SoundPlayer:
    """极简音效播放器：程序化 wav + 系统播放器（非阻塞、失败静默）。"""

    _CMDS = ("afplay", "paplay", "aplay", "ffplay")

    def __init__(self):
        # 音效为预生成的 wav（tools/gen_sfx.py 一键重建）；文件缺失则静默，
        # 本层不负责生成——保持 View 只依赖 contracts + 标准库 + PySide6。
        sfx_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "assets", "sfx")
        self._paths = {
            name: os.path.join(sfx_dir, f"{name}.wav")
            for name in ("pass", "complete")
        }
        self._player = None
        for cmd in self._CMDS:
            if shutil.which(cmd):
                self._player = cmd
                break
        self._enabled = bool(self._player and self._paths)

    def play(self, name: str) -> None:
        """播放指定音效（异步，不阻塞渲染）。"""
        if not self._enabled:
            return
        path = self._paths.get(name)
        if not path or not os.path.exists(path):
            return
        try:
            if self._player == "ffplay":
                args = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]
            else:
                args = [self._player, path]
            subprocess.Popen(args, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        except Exception:
            pass  # 播放失败不影响游戏


def _key_name(event: QKeyEvent) -> str:
    """把键盘事件转成键名字符串：可打印字符取大写（如 "R"），"""
    text = event.text().strip()
    if text:
        return text.upper()
    return Qt.Key(event.key()).name


def _normalized_bbox(points):
    """归一化点集的外接矩形 (min_x, min_y, max_x, max_y)。"""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _display_orientation(points):
    """归一化坐标 → 显示坐标：旋转到指尖朝上，并用屏幕习惯（y 向下）绘制。"""
    return tuple((ny, -nx) for nx, ny in points)


class GameWidget(QWidget):
    """游戏画面控件：持有一份 snapshot 字典并整体重绘（被动视图的"画"部分）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)  # 保证能接收键盘事件
        self.setFixedSize(WINDOW_WIDTH, WINDOW_HEIGHT)
        self._snapshot = None       # Presenter 每帧喂入的纯数据字典
        self._key_handler = None    # on_key 订阅的 handler(key)
        self._sound = _SoundPlayer()  # 通过/通关音效（无播放器时静默）
        self._last_score = 0        # 上一帧分数（用于检测“刚通过”）
        self._last_completed = False  # 上一帧通关状态（用于检测“刚通关”）
        self._shown_progress = 0.0  # 进度条当前显示值（平滑动画用）

    # -- 数据入口（由 MainView 转发） --------------------------------------

    def render(self, snapshot: dict) -> None:
        """保存 snapshot 并请求重绘。命名避开 QWidget.update，"""
        self._snapshot = snapshot
        score = int(snapshot.get("score", 0))
        completed = bool(snapshot.get("completed", False))

        if completed and not self._last_completed:
            self._sound.play("complete")
        elif score > self._last_score:
            self._sound.play("pass")

        # 通关进度条平滑动画：显示值向目标值靠近（每帧 18%）
        target_ratio = 0.0
        total = int(snapshot.get("target_total") or 0)
        if total > 0:
            target_ratio = len(set(snapshot.get("passed") or [])) / total
        if completed:
            target_ratio = 1.0
        if self._shown_progress < target_ratio:
            self._shown_progress += (target_ratio - self._shown_progress) * 0.18
            if target_ratio - self._shown_progress < 0.002:
                self._shown_progress = target_ratio

        self._last_score = score
        self._last_completed = completed
        self.update()  # QWidget.update：仅请求异步重绘

    def on_key(self, handler) -> None:
        """订阅键盘事件：保存 handler，keyPressEvent 时调用 handler(key)。"""
        self._key_handler = handler

    # -- 绘制 ---------------------------------------------------------------

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101418"))  # 背景清屏
        snap = self._snapshot
        if snap is None:
            painter.setPen(QColor("#aaaaaa"))
            painter.setFont(QFont("Sans", 14))
            painter.drawText(self.rect(), Qt.AlignCenter, "等待 Presenter 喂数据…")
            painter.end()
            return
        self._draw_player_panel(painter, snap)   # 全屏：摄像头画面 + 骨架
        self._draw_target_card(painter, snap)    # 浮层：目标手势卡片
        self._draw_hud(painter, snap)            # 底部 HUD
        if snap.get("completed"):
            self._draw_complete_mask(painter, snap)   # 通关遮罩
        painter.end()

    def _draw_complete_mask(self, painter: QPainter, snap: dict) -> None:
        """通关遮罩：半透明黑底 + 通关祝贺 + 成绩 + 按 R 再来一局。"""
        painter.fillRect(QRectF(0, 0, WINDOW_WIDTH, FIELD_HEIGHT),
                         QColor(0, 0, 0, 222))
        painter.setPen(QColor("#4cc38a"))
        painter.setFont(QFont("Sans", 30, QFont.Bold))
        cy = FIELD_HEIGHT / 2.0
        painter.drawText(QRectF(0, cy - 108, WINDOW_WIDTH, 60),
                         Qt.AlignCenter, "🎉 通关！")
        painter.setPen(QColor("#ffffff"))
        painter.setFont(QFont("Sans", 15))
        passed = snap.get("passed") or []
        painter.drawText(QRectF(0, cy - 40, WINDOW_WIDTH, 34),
                         Qt.AlignCenter,
                         f"全部 {len(set(passed))} 个手势已通过 · 得分 {snap.get('score', 0)}")
        painter.setPen(QColor("#bbbbbb"))
        painter.setFont(QFont("Sans", 13))
        painter.drawText(QRectF(0, cy + 10, WINDOW_WIDTH, 30),
                         Qt.AlignCenter, "按 R 再来一局")

    # -- 浮层卡片：目标手势 ----------------------------------------------

    def _draw_target_card(self, painter: QPainter, snap: dict) -> None:
        """左上浮层卡片：目标手势名 + 骨架 + 提示（叠在摄像头画面上）。"""
        target = snap.get("target")
        card = QRectF(CARD_X, CARD_Y, CARD_W, CARD_H)

        # 半透明圆角卡片背景 + 细边框
        painter.setPen(QPen(QColor(255, 255, 255, 40), 1))
        painter.setBrush(QColor(16, 20, 24, 205))
        painter.drawRoundedRect(card, 12, 12)

        inner = card.adjusted(CARD_PADDING, CARD_PADDING, -CARD_PADDING, -CARD_PADDING)

        if not target:
            painter.setPen(QColor("#8b949e"))
            painter.setFont(QFont("Sans", 12))
            painter.drawText(inner, Qt.AlignCenter, "无目标手势")
            return

        # 标题：手势名（大）
        name = str(target.get("name", ""))
        painter.setPen(QColor("#ffd166"))
        painter.setFont(QFont("Sans", 19, QFont.Bold))
        painter.drawText(QRectF(inner.x(), inner.y(), inner.width(), 26),
                         Qt.AlignLeft | Qt.AlignVCenter, name)

        # 骨架区（卡片中部）
        pts = target.get("keypoints") or []
        if len(pts) == KEYPOINT_COUNT:
            skel = QRectF(inner.x(), inner.y() + 32,
                          inner.width(), inner.height() - 32 - 40)
            pix = self._fit_normalized(_display_orientation(pts), skel)
            painter.setPen(QPen(QColor("#ffd166"), 2))
            painter.setBrush(Qt.NoBrush)
            for a, b in HAND_CONNECTIONS:
                painter.drawLine(QPointF(*pix[a]), QPointF(*pix[b]))
            painter.setBrush(QColor("#ffd166"))
            painter.setPen(Qt.NoPen)
            for p in pix:
                painter.drawEllipse(QPointF(*p), 3.2, 3.2)

        # 提示文字（卡片底部，可换行）
        painter.setPen(QColor("#8b949e"))
        painter.setFont(QFont("Sans", 9))
        painter.drawText(
            QRectF(inner.x(), card.bottom() - CARD_PADDING - 38,
                   inner.width(), 38),
            Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
            str(target.get("hint", "")))

    def _fit_normalized(self, points, rect: QRectF):
        """归一化点集 → 在 rect 内等比缩放居中（保留手势朝向，不旋转）。"""
        min_x, min_y, max_x, max_y = _normalized_bbox(points)
        w = max(1e-6, max_x - min_x)
        h = max(1e-6, max_y - min_y)
        scale = min(rect.width() / w, rect.height() / h) * 0.98
        cx = rect.x() + rect.width() / 2.0
        cy = rect.y() + rect.height() / 2.0
        mid_x = (min_x + max_x) / 2.0
        mid_y = (min_y + max_y) / 2.0
        return [(cx + (x - mid_x) * scale, cy + (y - mid_y) * scale) for x, y in points]

    # -- 全屏：摄像头画面 + 玩家骨架 ----------------------------------------

    def _draw_player_panel(self, painter: QPainter, snap: dict) -> None:
        """摄像头画面铺满游戏区（等比居中）+ 玩家骨架叠加。"""
        field = QRectF(0, 0, WINDOW_WIDTH, FIELD_HEIGHT)
        painter.fillRect(field, QColor("#0b0e12"))

        player = snap.get("player")
        if player is None:
            painter.setPen(QColor("#5b6672"))
            painter.setFont(QFont("Sans", 15))
            painter.drawText(field, Qt.AlignCenter,
                             "未检测到手\n请把手举到摄像头前")
            return

        frame_w, frame_h = player.get("frame_size", (0, 0))
        if frame_w <= 0 or frame_h <= 0:
            return

        if player.get("preview") is not None \
                and player.get("preview_encoding") == PREVIEW_ENCODING_BGR:
            disp_rect = self._draw_preview(painter, player["preview"],
                                           frame_w, frame_h, field)
        else:
            disp_rect = self._letterbox_rect(frame_w, frame_h, field)

        # 玩家骨架：像素坐标 → 显示矩形
        pts = player.get("keypoints") or []
        if len(pts) == KEYPOINT_COUNT and disp_rect is not None:
            sx = disp_rect.width() / frame_w
            sy = disp_rect.height() / frame_h
            pix = [(disp_rect.x() + x * sx, disp_rect.y() + y * sy) for x, y in pts]
            painter.setPen(QPen(QColor("#35c4ff"), 2))
            painter.setBrush(Qt.NoBrush)
            for a, b in HAND_CONNECTIONS:
                painter.drawLine(QPointF(*pix[a]), QPointF(*pix[b]))
            painter.setBrush(QColor("#35c4ff"))
            painter.setPen(Qt.NoPen)
            for p in pix:
                painter.drawEllipse(QPointF(*p), 3.0, 3.0)

        # 右上角：模型分类结果（mlp 后端时显示，让玩家知道模型认成了什么）
        category = player.get("category")
        if category:
            conf = float(player.get("category_conf") or 0.0)
            text = f"识别：{category} {conf:.0%}"
            painter.setFont(QFont("Sans", 12, QFont.Bold))
            metrics = painter.fontMetrics()
            tw = metrics.horizontalAdvance(text) + 20
            box = QRectF(WINDOW_WIDTH - tw - 16, 16, tw, 30)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(16, 20, 24, 190))
            painter.drawRoundedRect(box, 8, 8)
            painter.setPen(QColor("#35c4ff"))
            painter.drawText(box, Qt.AlignCenter, text)

    def _letterbox_rect(self, frame_w, frame_h, field: QRectF) -> QRectF:
        """相机帧在 field 内的等比居中矩形。"""
        scale = min(field.width() / frame_w, field.height() / frame_h)
        w = frame_w * scale
        h = frame_h * scale
        return QRectF(field.x() + (field.width() - w) / 2.0,
                      field.y() + (field.height() - h) / 2.0, w, h)

    def _draw_preview(self, painter: QPainter, ndarray, frame_w, frame_h,
                      field: QRectF) -> QRectF:
        """BGR ndarray → QImage → QPixmap 等比缩放绘制，返回显示矩形。"""
        disp_rect = self._letterbox_rect(frame_w, frame_h, field)
        h, w = ndarray.shape[0], ndarray.shape[1]
        bytes_per_line = ndarray.strides[0]
        image = QImage(ndarray.data, w, h, bytes_per_line,
                       QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(image).scaled(
            int(disp_rect.width()), int(disp_rect.height()),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        painter.drawPixmap(int(disp_rect.x()), int(disp_rect.y()), pixmap)
        return disp_rect

    # -- 底部 HUD ------------------------------------------------------------

    def _draw_progress_bar(self, painter: QPainter, snap: dict) -> None:
        """底部通关进度条：贯穿全宽，绿色渐变 + 圆角 + 平滑动画 + 高光。"""
        from PySide6.QtGui import QLinearGradient

        total = int(snap.get("target_total") or 0)
        passed = len(set(snap.get("passed") or []))
        ratio = self._shown_progress

        bar_h = 7
        bar_y = WINDOW_HEIGHT - HUD_HEIGHT - bar_h
        track = QRectF(0, bar_y, WINDOW_WIDTH, bar_h)

        # 轨道
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#151a20"))
        painter.drawRect(track)

        if ratio <= 0.0005:
            return

        # 绿色渐变填充（左浅右深 + 通关时更亮）
        fill_w = WINDOW_WIDTH * min(1.0, ratio)
        fill = QRectF(0, bar_y, fill_w, bar_h)
        grad = QLinearGradient(0, bar_y, fill_w, bar_y)
        if snap.get("completed"):
            grad.setColorAt(0.0, QColor("#3ddc97"))
            grad.setColorAt(1.0, QColor("#6ef2b5"))
        else:
            grad.setColorAt(0.0, QColor("#2f9e6e"))
            grad.setColorAt(1.0, QColor("#4cc38a"))
        painter.setBrush(grad)
        painter.drawRect(fill)

        # 顶部高光细线（立体感）
        painter.setPen(QPen(QColor(255, 255, 255, 70), 1))
        painter.drawLine(QPointF(fill.x(), bar_y + 0.5),
                         QPointF(fill.right(), bar_y + 0.5))

        # 前端光点（当前位置的亮点，强化“动态”观感）
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(180, 255, 220, 220))
        painter.drawEllipse(QPointF(fill.right(), bar_y + bar_h / 2.0), 4.0, 4.0)

        # 刻度：每个手势一格分隔线（通关进度可视化）
        if total > 1:
            painter.setPen(QPen(QColor(12, 16, 20, 160), 1))
            for i in range(1, total):
                x = WINDOW_WIDTH * i / total
                painter.drawLine(QPointF(x, bar_y), QPointF(x, bar_y + bar_h))

    def _draw_hud(self, painter: QPainter, snap: dict):
        """HUD 横条：三段分区（分数居左 ｜ 相似度·进度居中 ｜ 提示居右）。"""
        hud = QRectF(0, WINDOW_HEIGHT - HUD_HEIGHT, WINDOW_WIDTH, HUD_HEIGHT)
        painter.fillRect(hud, QColor("#1b2026"))
        self._draw_progress_bar(painter, snap)
        painter.setFont(QFont("Sans", 12))
        similarity = snap.get("similarity")
        sim_text = f"{similarity:.2f}" if isinstance(similarity, (int, float)) else "--"
        total = snap.get("target_total", 0)
        passed = snap.get("passed") or []

        # 左：分数（醒目）
        painter.setPen(QColor("#4cc38a"))
        painter.setFont(QFont("Sans", 13, QFont.Bold))
        painter.drawText(QRectF(0, hud.y(), 180, HUD_HEIGHT),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         f"  分数 {snap.get('score', 0)}")
        # 中：相似度 + 已通过数
        painter.setPen(QColor("#dddddd"))
        painter.setFont(QFont("Sans", 12))
        painter.drawText(hud, Qt.AlignCenter,
                         f"相似度 {sim_text}    已通过 {len(passed)}/{total}")
        # 右：操作提示
        painter.setPen(QColor("#6b7683"))
        painter.setFont(QFont("Sans", 11))
        painter.drawText(QRectF(hud.width() - 240, hud.y(), 240, HUD_HEIGHT),
                         Qt.AlignRight | Qt.AlignVCenter,
                         "R 重开  C 标定  ")

    # -- 键盘输入（"上报输入"部分） ------------------------------------------

    def keyPressEvent(self, event):
        """把键名经 on_key 订阅的 handler 原样上报，View 不解释按键含义。"""
        handler = self._key_handler
        key = _key_name(event)
        if handler is not None and key:
            handler(key)
        event.accept()


class MainView(QMainWindow):
    """主窗口：组装 GameWidget 并实现 contracts.IGameView 接口（纯转发）。"""

    def __init__(self, parent=None):
        QMainWindow.__init__(self, parent)
        self.setWindowTitle("体感手势匹配")
        self._widget = GameWidget(self)
        self.setCentralWidget(self._widget)
        self.setFixedSize(WINDOW_WIDTH, WINDOW_HEIGHT)

    def update(self, snapshot: dict) -> None:
        """IGameView.update：保存 snapshot 并被动重绘一帧。"""
        self._widget.render(snapshot)

    def on_key(self, handler) -> None:
        """IGameView.on_key：订阅键盘事件，handler(key)（R=重开）。"""
        self._widget.on_key(handler)

    def keyPressEvent(self, event):
        """焦点在主窗口时也把按键转发给 GameWidget 上报，保持行为一致。"""
        self._widget.keyPressEvent(event)

    def run(self) -> None:
        """占位实现：GUI 主循环由 main.py 的 QApplication + app.exec() 驱动，"""
        raise NotImplementedError(
            "MainView.run() 为占位：GUI 由 main.py 的 app.exec() 驱动，"
            "请勿通过 view.run() 进入事件循环"
        )


# 注册为 IGameView 虚拟子类（见类 docstring：元类冲突，改用 register）
IGameView.register(MainView)
