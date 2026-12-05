# -*- coding: utf-8 -*-
"""扩展 A：命令行前端，实现 contracts.IGameView。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contracts import (  # noqa: E402
    HAND_CONNECTIONS,
    KEYPOINT_COUNT,
    IGameView,
)

# 终端网格目标尺寸（约 80x24）
GRID_WIDTH = 80
GRID_HEIGHT = 24
HUD_ROWS = 1
FIELD_COLS = GRID_WIDTH
FIELD_ROWS = GRID_HEIGHT - HUD_ROWS

# 双栏分界：左栏目标手势，右栏玩家手
SPLIT_COL = FIELD_COLS // 2

TARGET_CHAR = "o"
PLAYER_CHAR = "o"
LINE_CHAR = "*"
# 保持进度条（HUD 内）：10 格
BAR_CELLS = 10


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


class CliView(IGameView):
    """终端字符界面：双栏字符网格逐帧重绘（目标手势 | 玩家手）。"""

    def __init__(self, out=None, interactive=None):
        """out: 输出流（默认 sys.stdout）；interactive: 强制指定是否用"""
        self._out = out if out is not None else sys.stdout
        if interactive is None:
            try:
                interactive = bool(self._out.isatty())
            except Exception:
                interactive = False
        self._interactive = bool(interactive)
        self._key_handler = None      # on_key 订阅的回调
        self._first_frame = True      # 非 tty 时是否需要打印分隔线

    # -- IGameView ---------------------------------------------------------

    def update(self, snapshot: dict) -> None:
        """按 snapshot schema 渲染一帧。"""
        frame = self._render_frame(snapshot)
        self._write_frame(frame)

    def on_key(self, handler) -> None:
        """订阅键盘事件：handler(key: str)。R=重开、Q=退出、STEP=单帧。"""
        self._key_handler = handler

    def run(self) -> None:
        """CLI 主循环：input() 读命令，空回车=STEP 推进一帧，r=重开，q=退出。"""
        print("体感手势匹配（CLI 版）：回车逐帧推进游戏，r=重开，q=退出。")
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                if self._key_handler is not None:
                    self._key_handler("Q")
                return
            key = line.strip().upper()
            if not key:
                key = "STEP"   # 空回车 = 推进一帧，便于无传感器/离线演示
            if self._key_handler is not None:
                self._key_handler(key)
            if key == "Q":
                return

    # -- 渲染 ---------------------------------------------------------------

    def _render_frame(self, snapshot: dict):
        """snapshot → 行列表（纯函数，便于测试）。"""
        grid = [[" "] * FIELD_COLS for _ in range(FIELD_ROWS)]

        self._draw_target(snapshot.get("target"), grid)
        self._draw_player(snapshot.get("player"), grid)

        hud = self._hud_line(snapshot)
        return [hud] + ["".join(row) for row in grid]

    def _draw_hand_skeleton(self, points, grid, col_lo, col_hi, point_char):
        """把 21 点骨架画进 grid 的 [col_lo, col_hi) 栏（等比缩放居中）。"""
        if not points or len(points) != KEYPOINT_COUNT:
            return
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max(1e-6, max_x - min_x)
        h = max(1e-6, max_y - min_y)
        col_span = col_hi - col_lo
        scale = min((col_span - 4) / w, (FIELD_ROWS - 2) / h)
        cx = col_lo + col_span / 2.0
        cy = FIELD_ROWS / 2.0
        mid_x = (min_x + max_x) / 2.0
        mid_y = (min_y + max_y) / 2.0

        def to_grid(x, y):
            col = int(_clamp(cx + (x - mid_x) * scale, col_lo, col_hi - 1))
            row = int(_clamp(cy + (y - mid_y) * scale, 0, FIELD_ROWS - 1))
            return col, row

        pix = [to_grid(x, y) for x, y in points]
        for a, b in HAND_CONNECTIONS:
            x0, y0 = pix[a]
            x1, y1 = pix[b]
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for i in range(steps + 1):
                t = i / steps
                c = int(round(x0 + (x1 - x0) * t))
                r = int(round(y0 + (y1 - y0) * t))
                if col_lo <= c < col_hi and grid[r][c] == " ":
                    grid[r][c] = LINE_CHAR
        for c, r in pix:
            if col_lo <= c < col_hi:
                grid[r][c] = point_char

    def _draw_target(self, target, grid):
        """左栏：目标手势骨架（归一化坐标）。"""
        if not target:
            self._center_text(grid, 0, SPLIT_COL, "NO TARGET")
            return
        self._draw_hand_skeleton(target.get("keypoints") or [], grid,
                                 0, SPLIT_COL, TARGET_CHAR)
        # 栏顶角标：目标名
        name = str(target.get("name", ""))[:SPLIT_COL - 2]
        for i, ch in enumerate(name):
            grid[0][1 + i] = ch

    def _draw_player(self, player, grid):
        """右栏：玩家手骨架（像素坐标，frame_size 缩放）；无手时提示。"""
        if player is None:
            self._center_text(grid, SPLIT_COL, FIELD_COLS, "NO HAND")
            return
        pts = player.get("keypoints") or []
        fw, fh = player.get("frame_size", (0, 0))
        if fw <= 0 or fh <= 0:  # 缺尺寸：按像素坐标直接画（退化兜底）
            fw, fh = 640, 480
        scaled = [(x / fw, y / fh) for x, y in pts]
        self._draw_hand_skeleton(scaled, grid, SPLIT_COL, FIELD_COLS, PLAYER_CHAR)

    @staticmethod
    def _center_text(grid, col_lo, col_hi, text):
        """在栏中间行居中写字符串（无骨架时的占位提示）。"""
        row = FIELD_ROWS // 2
        span = col_hi - col_lo
        start = col_lo + max(0, (span - len(text)) // 2)
        for i, ch in enumerate(text[:span]):
            grid[row][start + i] = ch

    def _hud_line(self, snapshot: dict) -> str:
        score = snapshot.get("score", 0)
        similarity = snapshot.get("similarity")
        if similarity is None:
            sim_text = "sim --"
        else:
            sim_text = "sim {:.2f}".format(float(similarity))
        progress = float(snapshot.get("hold_progress", 0.0))
        filled = int(_clamp(progress, 0.0, 1.0) * BAR_CELLS)
        bar = "[" + "#" * filled + "-" * (BAR_CELLS - filled) + "]"
        target = snapshot.get("target") or {}
        name = str(target.get("name", "--"))[:10]
        total = snapshot.get("target_total", 0)
        hud = ("TGT {:<8} {} {} score:{} passed:{}/{}".format(
            name, bar, sim_text, score, len(snapshot.get("passed") or []), total))
        if snapshot.get("completed"):
            hud = "[通关!] " + hud + "  ← 按 R 再来一局"
        return hud[:GRID_WIDTH]

    def _write_frame(self, lines) -> None:
        out = self._out
        text = "\n".join(lines) + "\n"
        if self._interactive:
            # ANSI 防闪烁：光标移回原点重绘（第一帧前先清屏）
            if self._first_frame:
                out.write("\x1b[2J")
                self._first_frame = False
            out.write("\x1b[H" + text)
        else:
            out.write(text)
        try:
            out.flush()
        except Exception:
            pass
