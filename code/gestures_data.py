# -*- coding: utf-8 -*-
"""目标手势库：7 个常用手势的 21 关键点归一化坐标（程序化构造，纯数据）。"""

import math

from contracts import (
    KEYPOINT_COUNT,
    normalize_hand,
)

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

if __name__ == "__main__":
    from contracts import hand_similarity

    n = len(GESTURE_LIBRARY)
    print(f"手势库 {n} 个：", [g["name"] for g in GESTURE_LIBRARY])
    print("\n两两相似度矩阵（越低越可区分）：")
    header = "        " + " ".join(f"{g['name']:>9}" for g in GESTURE_LIBRARY)
    print(header)
    for i, a in enumerate(GESTURE_LIBRARY):
        row = f"{a['name']:>8}"
        for j, b in enumerate(GESTURE_LIBRARY):
            if i == j:
                row += "     1.0"
                continue
            sim = hand_similarity(a["keypoints"], b["keypoints"])
            row += f" {sim:9.3f}"
        print(row)
    # 单独统计最难区分的一对（i<j 的最大相似度）
    hardest = max(
        (hand_similarity(GESTURE_LIBRARY[i]["keypoints"], GESTURE_LIBRARY[j]["keypoints"]),
         f"{GESTURE_LIBRARY[i]['name']} vs {GESTURE_LIBRARY[j]['name']}")
        for i in range(n) for j in range(i + 1, n)
    )
    print(f"\n最难区分的一对：{hardest[1]} = {hardest[0]:.3f}")
    print("判定阈值建议 0.87（须低于该值，且给真实手检测噪声留余量）。")
