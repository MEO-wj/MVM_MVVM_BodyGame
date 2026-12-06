# -*- coding: utf-8 -*-
"""程序化音效生成：通过提示音 / 通关胜利音（wav，无外部素材）。"""

import math
import os
import struct
import wave

import numpy as np

SFX_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "..", "code", "assets", "sfx")
SAMPLE_RATE = 22050


def _tone(freq, dur, rate=SAMPLE_RATE, amp=0.35, decay=True):
    """单个正弦音：带 attack/decay 包络避免爆音。"""
    n = int(rate * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    wave_ = np.sin(2 * math.pi * freq * t)
    # 5ms attack + 指数衰减，防止咔哒声
    attack = max(1, int(rate * 0.005))
    env = np.ones(n)
    env[:attack] = np.linspace(0, 1, attack)
    if decay:
        env[attack:] = np.exp(-3.5 * (t[attack:] - t[attack]) / dur)
    return (wave_ * env * amp).astype(np.float32)


def _silence(dur, rate=SAMPLE_RATE):
    return np.zeros(int(rate * dur), dtype=np.float32)


def _write_wav(path, samples, rate=SAMPLE_RATE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = np.clip(samples, -1.0, 1.0)
    pcm = (data * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def make_pass():
    """通过手势：880 → 1320 Hz 两音上行。"""
    return _write_wav(os.path.join(SFX_DIR, "pass.wav"),
                      np.concatenate([_tone(880, 0.09), _tone(1320, 0.11)]))


def make_complete():
    """通关：C5-E5-G5-C6 琶音 + 尾音。"""
    notes = [523.25, 659.25, 783.99, 1046.50]
    parts = [_tone(f, 0.14) for f in notes[:-1]]
    parts.append(_tone(notes[-1], 0.45, decay=False))  # 末音延长
    parts.insert(0, _tone(392.00, 0.10))               # 前置 G4 起音
    return _write_wav(os.path.join(SFX_DIR, "complete.wav"),
                      np.concatenate(parts + [_silence(0.05)]))


def ensure_sfx():
    """确保两个音效存在（缺失时生成），返回 {name: path}。"""
    paths = {
        "pass": os.path.join(SFX_DIR, "pass.wav"),
        "complete": os.path.join(SFX_DIR, "complete.wav"),
    }
    if not os.path.exists(paths["pass"]):
        make_pass()
    if not os.path.exists(paths["complete"]):
        make_complete()
    return paths


if __name__ == "__main__":
    for name, p in ensure_sfx().items():
        print(f"{name}: {p}  ({os.path.getsize(p)/1024:.1f} KB)")
