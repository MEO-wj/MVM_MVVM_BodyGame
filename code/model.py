# -*- coding: utf-8 -*-
"""Model 层：手势匹配游戏逻辑（纯 Python，不依赖 GUI 与相机）。"""

import random
from typing import Optional, Tuple

from contracts import (
    HandFrame,
    hand_confidence,
    hand_similarity,
    normalize_hand,
)

try:
    from gestures_data import GESTURE_LIBRARY
except ImportError:  # 手势库缺失时仅跳过目标生成（模型仍可 reset/on_hand）
    GESTURE_LIBRARY = ()

# 通过判定需要连续达标的帧数（30fps 下 hold_frames=30 ≈ 1 秒稳定保持）
DEFAULT_HOLD_FRAMES = 30


class GameModel:
    """游戏状态机：出题、判定、计分、通关、标定。"""

    def __init__(self, width=800, height=260, threshold=0.85,
                 threshold_calibrated=0.85, hold_frames=30, min_confidence=0.5,
                 calib_frames=30, miss_decay=None):
        self.width = width
        self.height = height
        self.threshold = threshold                  # 判定阈值（分类置信度 / 几何相似度）
        self.threshold_calibrated = threshold_calibrated  # 已标定（真手）严格档
        self.hold_frames = hold_frames        # 连续达标帧数要求
        # miss_decay：不达标时保持计数的衰减量。None = 直接清零（几何模式，
        # 严格）；分类模式建议设 3~5（容忍分类器偶尔误判，否则连续 30 帧
        # 全对几乎不可能：0.92^30 ≈ 8%）。
        self.miss_decay = miss_decay
        self.min_confidence = min_confidence  # hand_confidence 有效点占比门槛
        self.calib_frames = calib_frames      # 标定采样帧数（默认 30 ≈ 1 秒）
        self.reset()

    # -- 生命周期 ----------------------------------------------------------

    def reset(self):
        """清空分数/进度/保持计数，重新随机目标手势（不与上一目标重复）。"""
        self._hand = None             # 最新 HandFrame（像素坐标 + 可选预览帧）
        self.score = 0
        self._passed = []             # 已通过手势名列表（按通过顺序）
        self._hold = 0                # 连续达标帧计数
        self.similarity = None        # 最近一帧相似度（无手/未检出时 None）
        self._last_name = None        # 上一目标名（换目标时防重复）
        self._target = None           # 当前目标条目 dict（name/hint/keypoints/scores）
        self._calibrating = False     # 标定状态：采集真手样本中
        self._calib_samples = []      # 已采集的归一化手帧（21 点坐标元组）
        self.completed = False        # 通关：7 个手势全部通过一次
        self._completed_event = False # 本帧刚通关（供 Presenter/View 播放音效）
        self._spawn_target()

    # -- 标定 --------------------------------------------------------------

    def start_calibration(self):
        """开始标定：用玩家当前手（接下来 calib_frames 帧的均值）替换目标。"""
        self._calibrating = True
        self._calib_samples = []

    def _finish_calibration(self):
        """样本采满：均值 + 归一化 → 替换当前目标 keypoints。"""
        import statistics
        n = len(self._calib_samples)
        if n == 0:
            self._calibrating = False
            return
        mean = tuple((statistics.mean(s[i][0] for s in self._calib_samples),
                      statistics.mean(s[i][1] for s in self._calib_samples))
                     for i in range(len(self._calib_samples[0])))
        self._target = {
            "name": self._target["name"],
            "hint": self._target["hint"] + "（已标定）",
            "keypoints": normalize_hand(mean),
            "scores": (1.0,) * len(mean),
        }
        self._calibrating = False
        self._calib_samples = []

    # -- 输入 --------------------------------------------------------------

    def on_hand(self, hand: Optional[HandFrame]):
        """记录最新玩家手部帧；None 表示本帧未检出手。"""
        self._hand = hand

    # -- 内部工具 ----------------------------------------------------------

    def _spawn_target(self):
        """出下一题：优先未通过过的手势（一局内不重复），凑满即通关。"""
        if not GESTURE_LIBRARY:
            self._target = None
            return
        done = set(self._passed)
        candidates = [g for g in GESTURE_LIBRARY if g["name"] not in done]
        if not candidates:  # 全通过了：不再出题
            self._target = None
            return
        # 多个候选时避开上一个（避免连续两道同手势的观感）
        fresh = [g for g in candidates if g["name"] != self._last_name] or candidates
        self._target = random.choice(fresh)
        self._last_name = self._target["name"]

    def _normalized_player(self):
        """返回 (归一化关键点, scores)；无手/低置信度/退化输入时返回 (None, None)。"""
        hand = self._hand
        if hand is None:
            return None, None
        if hand_confidence(hand.scores, self.min_confidence) < self.min_confidence:
            return None, None
        return normalize_hand(hand.keypoints), hand.scores

    # -- 帧推进 ------------------------------------------------------------

    def update(self):
        """一帧推进：标定态采样本；正常态相似度达标则 hold+1，满后通过。"""
        if self.completed or self._target is None:
            return
        player, player_scores = self._normalized_player()

        # 标定状态：只采样（未检出手不计数），采满即替换目标
        if self._calibrating:
            if player is not None:
                self._calib_samples.append(player)
                if len(self._calib_samples) >= self.calib_frames:
                    self._finish_calibration()
            self.similarity = None
            return

        if player is None:
            self.similarity = 0.0
            self._hold = 0
            return

        # 判定模式一：后端提供分类结果（如自训练 MLP）→ 类别相等即匹配，
        # 相似度 = 置信度（命中）/ 1-置信度（未命中）。分类器准确率有限，
        # 不依赖几何特征，与下面的模板匹配互斥。
        hand = self._hand
        if hand is not None and getattr(hand, "category", None):
            if hand.category == self._target["name"]:
                sim = float(getattr(hand, "category_conf", 0.0))
            else:
                # 分类器判定为其它手势：视为不匹配（给低分而非 1-conf，
                # 否则 conf=0 时会算出 1.0 反而误判为达标）
                sim = 0.0
        else:
            # 判定模式二：几何模板匹配（默认后端）
            sim = hand_similarity(player, self._target["keypoints"],
                                  player_scores, self._target["scores"],
                                  threshold=self.min_confidence)
        self.similarity = sim
        # 判定阈值：目标若已被真手标定（hint 标注），用严格阈值；
        # 未标定的合成目标用宽容阈值（真手与合成骨架存在不可消除的
        # 比例偏差，宽容档保证不标定也能玩，标定后体验更精准）
        threshold = self.threshold_calibrated if "（已标定）" in self._target["hint"] \
            else self.threshold
        if sim >= threshold:
            self._hold += 1
            if self._hold >= self.hold_frames:
                self.score += 1
                self._passed.append(self._target["name"])
                self._hold = 0
                # 通关判定：库内全部手势各通过一次即通关（一局结束）
                if len(set(self._passed)) >= len(GESTURE_LIBRARY):
                    self.completed = True
                    self._completed_event = True
                    self._target = None   # 通关后不再出题，等 R 重开
                else:
                    self._spawn_target()
        else:
            # 不达标：默认清零（几何模式严格）；分类模式按 miss_decay 递减
            self._hold = (0 if self.miss_decay is None
                          else max(0, self._hold - self.miss_decay))

    # -- 输出 --------------------------------------------------------------

    def snapshot(self):
        """按 contracts.py 注释中的 schema 返回纯数据字典（View 只消费此字典）。"""
        target = None
        if self._target is not None:
            target = {
                "name": self._target["name"],
                "hint": self._target["hint"],
                "keypoints": list(self._target["keypoints"]),
                "scores": list(self._target["scores"]),
            }
        hand = self._hand
        player = None
        if hand is not None:
            player = {
                "keypoints": list(hand.keypoints),
                "frame_size": (hand.width, hand.height),
                "preview": hand.preview,
                "category": getattr(hand, "category", None),
                "category_conf": getattr(hand, "category_conf", 0.0),
            }
            if hand.preview is not None:
                player["preview_encoding"] = "bgr24"
        return {
            "width": self.width,
            "height": self.height,
            "target": target,
            "target_total": len(GESTURE_LIBRARY),
            "player": player,
            "similarity": self.similarity,
            "hold_progress": (self._hold / self.hold_frames) if self.hold_frames > 0 else 0.0,
            "score": self.score,
            "passed": list(self._passed),
            "completed": self.completed,
            "completed_event": self._completed_event,
            "calibrating": self._calibrating,
            "calib_progress": (len(self._calib_samples) / self.calib_frames
                               if self._calibrating and self.calib_frames > 0 else 0.0),
        }
