"""
degrade_clip.py - Create weather / visibility variants of a REAL video clip.

Takes genuine footage and applies image-space degradations (rain streaks, haze, darkness, glare)
so SafeArc's visibility scoring, degraded-vision fallback and weather-adjusted safe speeds can be
exercised on real backgrounds, lighting and vehicles.

IMPORTANT: these are approximations of the *image* effect of weather, not physical simulations. They
change how the video looks; they do not change how fast the real vehicles were actually driving.
Use them to test the vision/fallback logic, not to claim real-weather speed accuracy.

Conditions: clear, rain, heavy_rain, fog, fog_onset, night, glare

    python degrade_clip.py --video clip.avi --condition rain --out clip_rain.mp4
    python degrade_clip.py --video clip.avi --condition all --out-dir variants
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CONDITIONS = ["clear", "rain", "heavy_rain", "fog", "fog_onset", "night", "glare"]


def _streaks(shape, rng, n, length, slant, value):
    h, w = shape[:2]
    layer = np.zeros((h, w), np.float32)
    for _ in range(n):
        x = int(rng.integers(0, w + length))
        y = int(rng.integers(-length, h))
        cv2.line(layer, (x, y), (x - slant, y + length), value, 1, cv2.LINE_AA)
    return layer


def _fog(img, clarity, tone=200.0):
    out = clarity * img + (1.0 - clarity) * tone
    sigma = 0.1 + 2.2 * (1.0 - clarity)
    return cv2.GaussianBlur(out, (0, 0), sigma)


def degrade(frame: np.ndarray, condition: str, t: float, duration: float,
            rng: np.random.Generator) -> np.ndarray:
    """Return a degraded copy of one BGR uint8 frame at time t (seconds)."""
    img = frame.astype(np.float32)
    h, w = img.shape[:2]
    scale = max(h / 240.0, 1.0)                     # streak size relative to 240 px height

    if condition == "clear":
        return frame.copy()

    if condition == "rain":
        img = 0.84 * img + 6                                   # overcast, darker wet look
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        img = 0.75 * img + 0.25 * gray[..., None]              # desaturate
        img = _fog(img, 0.80, 170.0)                           # light rain haze + softness
        img += 0.30 * _streaks(img.shape, rng, int(90 * scale), int(9 * scale),
                               int(2 * scale), 225)[..., None]
        img += rng.normal(0, 2.0, img.shape)

    elif condition == "heavy_rain":
        img = 0.66 * img + 4
        gray = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)
        img = 0.6 * img + 0.4 * gray[..., None]
        img = _fog(img, 0.62, 150.0)
        img += 0.34 * _streaks(img.shape, rng, int(220 * scale), int(12 * scale),
                              int(3 * scale), 225)[..., None]
        img += rng.normal(0, 3.0, img.shape)

    elif condition == "fog":
        img = _fog(img, 0.28, 205.0)
        img += rng.normal(0, 1.5, img.shape)

    elif condition == "fog_onset":
        k = float(np.clip((t - 0.28 * duration) / (0.28 * duration), 0.0, 1.0))
        img = _fog(img, 1.0 - 0.74 * k, 205.0) if k > 0 else img
        img += rng.normal(0, 1.5, img.shape)

    elif condition == "night":
        img = np.power(img / 255.0, 1.8) * 255.0 * 0.28       # underexposed night look
        img[..., 0] *= 1.10                                   # slight blue cast
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img += rng.normal(0, 4.0, img.shape)

    elif condition == "glare":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt((xx - 0.78 * w) ** 2 + (yy - 0.05 * h) ** 2) / (0.9 * w)
        bloom = np.clip(1.4 - d * 1.8, 0, 1.4)[..., None] * 255.0
        img = np.clip(img * 1.2 + bloom * 0.6, 0, 255)
        img = cv2.GaussianBlur(img, (0, 0), 0.7)

    else:
        raise KeyError(f"unknown condition {condition}; options: {CONDITIONS}")

    return np.clip(img, 0, 255).astype(np.uint8)


def degrade_video(src: Path, dst: Path, condition: str, seed: int = 5) -> Path:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rng = np.random.default_rng(seed)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for suffix, cc in ((dst.suffix or ".mp4", "mp4v"), (".avi", "MJPG")):
        p = dst.with_suffix(suffix)
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*cc), fps, (w, h))
        if writer.isOpened():
            dst = p
            break
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        writer.write(degrade(fr, condition, i / fps, n / fps, rng))
        i += 1
    cap.release()
    writer.release()
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--condition", default="all", choices=CONDITIONS + ["all"])
    ap.add_argument("--out", help="output file (single condition)")
    ap.add_argument("--out-dir", default="variants", help="output folder (for 'all')")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    src = Path(a.video)
    if a.condition == "all":
        for c in CONDITIONS:
            print("wrote", degrade_video(src, Path(a.out_dir) / f"{src.stem}_{c}.mp4", c, a.seed))
    else:
        out = Path(a.out) if a.out else Path(a.out_dir) / f"{src.stem}_{a.condition}.mp4"
        print("wrote", degrade_video(src, out, a.condition, a.seed))


if __name__ == "__main__":
    main()
