# -*- coding: utf-8 -*-
"""离线特征提取：HaGRID 图像 → MediaPipe 关键点 → 归一化 42 维特征。"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..", "..")
_CODE = os.path.join(_ROOT, "code")
sys.path.insert(0, os.path.abspath(_CODE))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))

import cv2
import numpy as np
import torch

from backend_gesture.dataset import CLASS_TO_INDEX, GESTURE_CLASSES

# HaGRID 目录名 → 本项目类别（其余目录忽略）
# 注：HaGRID v1 无 "point" 类，其 "one"（食指竖起）语义相符，映射为 Point
HAGRID_TO_OURS = {
    "palm": "palm", "fist": "fist", "like": "like",
    "one": "point",     # HaGRID 原始目录名（食指竖起）
    "point": "point",   # 已重命名后的目录（提取产物布局）
    "peace": "peace", "three": "three", "call": "call",
}


def parse_args():
    parser = argparse.ArgumentParser(description="HaGRID 图像 → 42 维关键点特征")
    parser.add_argument("--data_root", required=True, help="hagrid_sample 解压目录（含各类子目录）")
    parser.add_argument("--out", required=True, help="处理产物输出目录")
    parser.add_argument("--per-class", type=int, default=2000,
                        help="每类最多处理图像数（控制耗时；0=不限）")
    parser.add_argument("--max-side", type=int, default=320,
                        help="裁剪区域短边缩放到该值再检测（加速 MediaPipe）")
    parser.add_argument("--ann_dir", default=None,
                        help="HaGRID 标注 json 目录（默认 <data_root>/../ann；缺失则全图检测）")
    return parser.parse_args()


def load_annotations(data_root, ann_dir=None):
    """载入 HaGRID 标注：{image_stem: [x, y, w, h]}（相对坐标）。"""
    import json
    if ann_dir is None:
        ann_dir = os.path.join(os.path.dirname(os.path.abspath(data_root)), "ann")
    boxes = {}
    if not os.path.isdir(ann_dir):
        return boxes
    for fname in os.listdir(ann_dir):
        if not fname.endswith(".json"):
            continue
        try:
            raw = json.load(open(os.path.join(ann_dir, fname), encoding="utf-8"))
        except Exception:
            continue
        for stem, meta in raw.items():
            bbs = meta.get("bboxes") or []
            if bbs:
                boxes[stem] = bbs[0]  # 取主手（第一只）
    return boxes


def crop_by_bbox(image, bbox, max_side=320):
    """按 HaGRID COCO bbox [x, y, w, h]（相对坐标）裁出手部区域。"""
    h, w = image.shape[:2]
    x, y, bw, bh = bbox
    x0 = max(0, int((x - 0.20 * bw) * w))
    y0 = max(0, int((y - 0.20 * bh) * h))
    x1 = min(w, int((x + 1.20 * bw) * w))
    y1 = min(h, int((y + 1.20 * bh) * h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = image[y0:y1, x0:x1]
    short = min(crop.shape[:2])
    if short != max_side:
        scale = max_side / short
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)))
    return crop


def main():
    args = parse_args()
    try:
        import mediapipe as mp
    except ImportError:
        print("需要 mediapipe：pip install mediapipe", file=sys.stderr)
        return 1

    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1,
        min_detection_confidence=0.5)
    os.makedirs(args.out, exist_ok=True)

    from contracts import normalize_hand

    boxes = load_annotations(args.data_root, args.ann_dir)
    print(f"标注框载入 {len(boxes)} 条")

    stats = {}
    for hagrid_name, our_name in HAGRID_TO_OURS.items():
        class_dir = os.path.join(args.data_root, hagrid_name)
        if not os.path.isdir(class_dir):
            print(f"[skip] 无目录: {class_dir}")
            continue
        files = sorted(f for f in os.listdir(class_dir) if f.endswith((".jpg", ".png")))
        if args.per_class > 0:
            files = files[:args.per_class]

        feats = []
        n_detected = 0
        for i, fname in enumerate(files):
            img = cv2.imread(os.path.join(class_dir, fname))
            if img is None:
                continue
            # 有官方标注：先按 bbox 裁出手部（四周留 20% 上下文）再检测，
            # 提高检出率、抑制背景干扰；无标注则全图检测。
            stem = os.path.splitext(fname)[0]
            work_img = img
            if stem in boxes:
                cropped = crop_by_bbox(img, boxes[stem], args.max_side)
                if cropped is not None:
                    work_img = cropped
            result = hands.process(cv2.cvtColor(work_img, cv2.COLOR_BGR2RGB))
            if not result.multi_hand_landmarks and work_img is not img:
                # 裁剪后未检出：回退全图再试（框可能切掉部分手腕）
                work_img = img
                result = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not result.multi_hand_landmarks:
                continue
            n_detected += 1
            lms = result.multi_hand_landmarks[0].landmark
            pts = tuple((lm.x * work_img.shape[1], lm.y * work_img.shape[0]) for lm in lms)
            norm = normalize_hand(pts)
            feats.append([c for p in norm for c in p])
            if (i + 1) % 200 == 0:
                print(f"  {our_name}: {i+1}/{len(files)} 已提取 {n_detected}", flush=True)

        data = torch.tensor(feats, dtype=torch.float32)
        out_file = os.path.join(args.out, f"{our_name}.pt")
        torch.save(data, out_file)
        stats[our_name] = (len(files), n_detected)
        print(f"[done] {hagrid_name}→{our_name}: 图像 {len(files)}，检出 {n_detected} → {out_file}")

    hands.close()
    print("\n汇总:", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
