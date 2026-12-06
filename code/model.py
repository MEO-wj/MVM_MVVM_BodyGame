# -*- coding: utf-8 -*-
"""Model 层：手势匹配游戏逻辑（纯 Python，不依赖 GUI 与相机）。"""

import math
import random
from typing import Optional, Tuple

from contracts import (
    KEYPOINT_COUNT,
    HandFrame,
    hand_confidence,
    hand_similarity,
    normalize_hand,
)

# ============================================================================
# 手势模板库：七种手势的 21 关键点坐标（归一化）
# 优先读取 assets/gestures.json（由 dev/tools/build_gesture_templates.py 从
# HaGRID 训练数据生成的真实手型）；缺失时回退到下方程序化构造的模板。
# ============================================================================

# 通过判定需要连续达标的帧数（30fps 下 hold_frames=30 ≈ 1 秒稳定保持）
# 手掌构造参数（构造坐标系：腕=(0,0)，+y = 指尖方向；比例参考真实手掌）

# 四指指根（MCP）位置：沿掌背弧线，食指→小指从拇指侧到小指侧
_MCP_POS = (
    (-0.30, 1.00),   # index  食指根
    (-0.10, 1.05),   # middle 中指根（最高）
    (0.10, 1.03),    # ring   无名指根
    (0.30, 0.92),    # pinky  小指根（最低）
)
# 各指三节长度（MCP→PIP、PIP→DIP、DIP→TIP）：中指最长，小指最短
_SEG_LEN = (
    (0.40, 0.27, 0.20),   # index
    (0.46, 0.30, 0.22),   # middle
    (0.42, 0.28, 0.20),   # ring
    (0.33, 0.22, 0.16),   # pinky
)
# 各指伸直时的初始方向（度，90 = 竖直向上，向小指侧自然张开扇形）
_BASE_ANGLES = (97.0, 91.0, 83.0, 72.0)
# 拇指：根锚点在腕侧、三节长度、初始朝向（度，138 = 左上）
_THUMB_ROOT = (-0.26, 0.40)
_SEG_THUMB = (0.30, 0.26, 0.20)
_THUMB_BASE_ANGLE = 138.0


# 构造器

def _finger_chain(mcp, angle_deg, curl_deg, segments):
    """从指根沿 angle_deg 方向放样指骨链，每节方向累加 curl_deg（弯折）。"""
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


def _build_hand(cfg) -> tuple:
    """按手势配置构造 21 点（构造坐标系），再归一化到规范坐标架。"""
    wrist = (0.0, 0.0)

    # 拇指链 4 点（含根锚点）
    thumb = [_THUMB_ROOT]
    thumb.extend(_finger_chain(_THUMB_ROOT,
                               _THUMB_BASE_ANGLE + cfg.get("thumb_angle", 0.0),
                               cfg.get("thumb_curl", 0.0),
                               _SEG_THUMB))

    # 四指各 4 点（MCP + 三节），角度偏移 + 弯折
    offsets = (cfg.get("index_angle", 0.0), cfg.get("middle_angle", 0.0),
               cfg.get("ring_angle", 0.0), cfg.get("pinky_angle", 0.0))
    curls = (cfg.get("index_curl", 0.0), cfg.get("middle_curl", 0.0),
             cfg.get("ring_curl", 0.0), cfg.get("pinky_curl", 0.0))
    fingers = [[mcp] + _finger_chain(mcp, base + off, curl, seg)
               for mcp, base, off, curl, seg in
               zip(_MCP_POS, _BASE_ANGLES, offsets, curls, _SEG_LEN)]

    pts = [wrist] + thumb + fingers[0] + fingers[1] + fingers[2] + fingers[3]
    assert len(pts) == KEYPOINT_COUNT, f"构造出 {len(pts)} 点，应为 {KEYPOINT_COUNT}"
    return normalize_hand(tuple(pts))


# 手势配置：每节弯折角决定手势形态
#   0      = 伸直
#   ~55-60 = 自然半握（拇指横过）
#   ~75-85 = 用力握拳（指尖折回掌侧）
#   弯折方向：负值 = 折向小指侧（掌心方向的自然收拢）

_GESTURE_CONFIGS = (
    # 1. 张掌：五指全伸，自然扇形张开
    {"name": "Open", "hint": "五指全部张开伸直",
     "cfg": {"index_angle": -6.0, "middle_angle": -2.0,
             "ring_angle": 2.0, "pinky_angle": 8.0}},

    # 2. 拳头：四指用力握（折向掌心），拇指完全折进掌心（ext≈0.26，
    #    与点赞的竖直拇指 ext=1.0 拉开 0.7+ 差距，指型门彻底区分两者）
    {"name": "Fist", "hint": "四指握拳，拇指压在指背上",
     "cfg": {"thumb_angle": 50.0, "thumb_curl": -100.0,
             "index_curl": -85.0, "middle_curl": -85.0,
             "ring_curl": -85.0, "pinky_curl": -85.0}},

    # 3. 剪刀手（Victory）：食指中指伸直张开成 V，其余握起
    {"name": "Victory", "hint": "食指+中指伸直张开成 V，其余握起",
     "cfg": {"thumb_angle": 45.0, "thumb_curl": -60.0,
             "index_angle": -14.0, "index_curl": 0.0,
             "middle_angle": 6.0, "middle_curl": 0.0,
             "ring_curl": -85.0, "pinky_curl": -85.0}},

    # 4. 点指（Point）：仅食指伸直
    {"name": "Point", "hint": "仅食指伸直指向前方",
     "cfg": {"thumb_angle": 45.0, "thumb_curl": -60.0,
             "index_curl": 0.0,
             "middle_curl": -85.0, "ring_curl": -85.0, "pinky_curl": -85.0}},

    # 5. 点赞（ThumbsUp）：四指握拳，拇指竖起（伸直度 1.0，与拳头的藏指形成对比）
    {"name": "ThumbsUp", "hint": "握拳，竖起大拇指",
     "cfg": {"thumb_angle": -10.0, "thumb_curl": 0.0,
             "index_curl": -85.0, "middle_curl": -85.0,
             "ring_curl": -85.0, "pinky_curl": -85.0}},

    # 6. 三（Three）：食中无名三指伸直张开
    {"name": "Three", "hint": "食指+中指+无名指伸直张开",
     "cfg": {"thumb_angle": 45.0, "thumb_curl": -60.0,
             "index_angle": -10.0, "index_curl": 0.0,
             "middle_curl": 0.0, "ring_angle": 10.0, "ring_curl": 0.0,
             "pinky_curl": -85.0}},

    # 7. 六（Six）：拇指+小指伸出（打电话手势）
    {"name": "Six", "hint": "拇指+小指伸出，其余三指握起",
     "cfg": {"thumb_angle": 6.0, "thumb_curl": 0.0,
             "index_curl": -85.0, "middle_curl": -85.0, "ring_curl": -85.0,
             "pinky_angle": 14.0, "pinky_curl": 0.0}},
)

# 目标手势库（导入时构造并归一化，运行时只读）
# 优先使用【真实手型模板】：由 tools/build_gesture_templates.py 从 HaGRID
# 训练数据（每类 370+ 张真实照片经 MediaPipe 提取）的逐点均值生成，
# 与运行时识别的几何形态一致——左栏展示的骨架即玩家实际要摆的手。
# JSON 缺失时回退到程序化构造（保证无数据环境也能运行）。
_RAW_LIBRARY = tuple(
    {
        "name": g["name"],
        "hint": g["hint"],
        "keypoints": _build_hand(g["cfg"]),
        "scores": (1.0,) * KEYPOINT_COUNT,
    }
    for g in _GESTURE_CONFIGS
)


def _load_real_templates():
    """加载真实手型模板 JSON（缺失/损坏时返回空 dict，不影响构造库）。"""
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "assets", "gestures.json")
    if not os.path.exists(path):
        return {}
    try:
        data = json.load(open(path, encoding="utf-8"))
        return data.get("templates", {})
    except Exception:
        return {}


def _merge_templates(raw_library, real):
    """用真实手型覆盖构造库的 keypoints/hint；缺失的类保留构造版。"""
    from contracts import normalize_hand as _norm
    merged = []
    for g in raw_library:
        entry = dict(g)
        real_entry = real.get(g["name"])
        if real_entry and len(real_entry.get("keypoints", [])) == KEYPOINT_COUNT:
            entry["keypoints"] = _norm(tuple((float(x), float(y))
                                             for x, y in real_entry["keypoints"]))
            entry["hint"] = real_entry.get("hint") or g["hint"]
            entry["source"] = "HaGRID"
        else:
            entry["source"] = "synthetic"
        merged.append(entry)
    return tuple(merged)


GESTURE_LIBRARY = _merge_templates(_RAW_LIBRARY, _load_real_templates())


def make_noisy_variant(name: str, delta_deg: float = 10.0) -> tuple:
    """构造某库内手势的"带真实感噪声"变体（归一化坐标，tuple[Point]）。"""
    for g in _GESTURE_CONFIGS:
        if g["name"] == name:
            cfg = dict(g["cfg"])
            for key in ("thumb_curl", "index_curl", "middle_curl",
                        "ring_curl", "pinky_curl"):
                cfg[key] = cfg.get(key, 0.0) + delta_deg
            return normalize_hand(_build_hand(cfg))
    raise KeyError(f"未知手势：{name}")


# 自检：两两相似度矩阵（直接运行本文件时打印）


# 通过判定需要连续达标的帧数（30fps 下 30 帧约 1 秒）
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
