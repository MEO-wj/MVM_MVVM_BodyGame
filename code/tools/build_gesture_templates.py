# -*- coding: utf-8 -*-
"""从训练特征生成手势模板：真实手型均值 → assets/gestures.json。"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# HaGRID 训练类别 → 游戏手势名（与 recognition/mlp_hand_source.MLP_TO_GAME 一致）
CLASS_MAP = {
    "palm": "Open", "fist": "Fist", "like": "ThumbsUp", "point": "Point",
    "peace": "Victory", "three": "Three", "call": "Six",
}

HINTS = {
    "Open": "五指全部张开伸直",
    "Fist": "四指握拳，拇指压在指背上",
    "Victory": "食指+中指伸直张开成 V，其余握起",
    "Point": "仅食指伸直指向前方",
    "ThumbsUp": "握拳，竖起大拇指",
    "Three": "食指+中指+无名指伸直张开",
    "Six": "拇指+小指伸出，其余三指握起",
}

OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "assets", "gestures.json")
PROCESSED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "..", "dataset", "processed")


def main():
    try:
        import torch
    except ImportError:
        print("需要 torch 读取 .pt 特征文件：pip install torch", file=sys.stderr)
        return 1

    from contracts import KEYPOINT_COUNT, hand_similarity, normalize_hand

    def medoid(samples):
        """选"到其他样本平均距离最小"的真实样本（medoid）。"""
        n = len(samples)
        if n == 0:
            return None
        if n <= 2:
            return samples[0]
        # 与均值"最近的真实样本"近似 medoid（O(n) 而非 O(n²)，效果接近）
        mean = tuple((sum(p[i][0] for p in samples) / n,
                      sum(p[i][1] for p in samples) / n)
                     for i in range(KEYPOINT_COUNT))
        return max(samples, key=lambda p: hand_similarity(p, mean))

    templates = {}
    for hagrid_name, game_name in CLASS_MAP.items():
        path = os.path.join(PROCESSED, f"{hagrid_name}.pt")
        if not os.path.exists(path):
            print(f"[skip] 无特征文件: {path}")
            continue
        feats = torch.load(path, weights_only=True)  # (N, 42)
        n = feats.shape[0]
        samples = [tuple((float(row[j * 2]), float(row[j * 2 + 1]))
                         for j in range(KEYPOINT_COUNT))
                   for row in feats.tolist()]
        rep = medoid(samples)
        norm = normalize_hand(rep)
        templates[game_name] = {
            "hint": HINTS[game_name],
            "keypoints": [[round(x, 6), round(y, 6)] for x, y in norm],
            "samples": int(n),
        }
        print(f"  {game_name:9} ← {hagrid_name:6} ({n} 样本，取代表样本)")

    if not templates:
        print("没有生成任何模板（dataset/processed 缺失）", file=sys.stderr)
        return 1

    payload = {
        "_comment": "由 tools/build_gesture_templates.py 从 HaGRID 真实手型均值生成，"
                    "运行时作为左栏展示与几何比对模板（无需 torch）",
        "source": "HaGRID (CC BY 4.0) via dataset/processed/*.pt",
        "templates": templates,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"\n已写出 {len(templates)} 个真实手型模板 → {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
