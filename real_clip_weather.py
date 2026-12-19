"""
real_clip_weather.py - Turn ONE real, static-camera road clip into several test clips.

What it does (and does not do)
  * Re-times the footage in segments (frame skipping/repeating), which changes the true speed of
    every vehicle by a KNOWN factor k. Used to create safe / caution / warning / danger situations
    from the same real traffic.
  * Degrades the image to simulate rain, heavy rain, fog, fog onset or night.
  * Does NOT draw or place vehicles, and does NOT touch SafeArc's results. Measured speeds,
    statuses and modes still come only from running main.py on the edited clip.
  * Writes a JSON sidecar with the zone, curve, base weather, segments and an on-screen
    disclosure label, so every output video says it is an edited demonstration.

Because speeds are changed by re-timing, the absolute km/h shown on such a clip are NOT real-world
speeds. The valid check is relative: measured speed should scale with the applied factor k
(see `main.py` + report_real_weather.py).

Usage:
    python real_clip_weather.py --video highway_clip.avi --config highway_clip.json \
        --scenario wet_rain --out-dir demo_real
    python real_clip_weather.py --video highway_clip.avi --config highway_clip.json --scenario all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# scenario -> (speed plan [(factor, output seconds)], effect, base weather, description)
SCENARIOS = {
    "clear_day": ([(1.0, 5), (1.45, 5), (1.7, 5), (2.05, 4)], "none", "dry",
                  "Real footage, clear daylight, dry road; speeds re-timed in 4 steps"),
    "wet_rain": ([(1.0, 5), (1.2, 5), (1.45, 5), (1.7, 4)], "rain", "wet",
                 "Rain streaks and darkening, wet road reported by weather feed"),
    "heavy_rain": ([(1.0, 5), (1.15, 5), (1.32, 5), (1.62, 4)], "heavy_rain", "heavy_rain",
                   "Heavy rain: strong streaks, blur, haze and darkening"),
    "fog_onset": ([(1.0, 4), (1.45, 10), (1.2, 6)], "fog_onset", "dry",
                  "Clear start, fog thickens from 7 s to 15 s"),
    "night": ([(1.45, 10)], "night", "dry",
              "Night-like low light with sensor noise (no headlights available in source)"),
}


def load_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


# ------------------------------------------------------------------ weather effects
def _streaks(shape, rng, n, length, alpha):
    layer = np.zeros(shape[:2], np.float32)
    h, w = shape[:2]
    for _ in range(n):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        L = int(rng.integers(length // 2, length + 1))
        cv2.line(layer, (x, y), (x - L // 4, y + L), 255.0, 1)
    return alpha * layer[..., None]


def _fog(img, clarity):
    fogged = clarity * img + (1 - clarity) * 205.0
    return cv2.GaussianBlur(fogged, (0, 0), 0.2 + 1.6 * (1 - clarity))


def apply_effect(frame, effect, t, rng):
    img = frame.astype(np.float32)
    if effect == "rain":
        img = (img - 128) * 0.9 + 128
        img *= 0.82
        img += _streaks(img.shape, rng, 70, 14, 0.30)
        img = cv2.GaussianBlur(img, (3, 3), 0)
    elif effect == "heavy_rain":
        img = (img - 128) * 0.7 + 128
        img = 0.8 * img + 0.2 * 150.0     # haze
        img *= 0.7
        img += _streaks(img.shape, rng, 260, 18, 0.35)
        img = cv2.GaussianBlur(img, (0, 0), 1.3)
    elif effect == "fog_onset":
        k = float(np.clip((t - 7.0) / 8.0, 0, 1))
        if k > 0:
            img = _fog(img, 1.0 - 0.82 * k)
    elif effect == "fog":
        img = _fog(img, 0.18)
    elif effect == "night":
        img = np.power(np.clip(img / 255.0, 0, 1), 1.8) * 255.0 * 0.22
        img += rng.normal(0, 3.0, img.shape).astype(np.float32)
    img += rng.normal(0, 1.2, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ build
def build(scenario, frames, fps, base_cfg, out_dir: Path, seed=11):
    plan, effect, weather, desc = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    need = sum(k * s for k, s in plan) * fps
    if need > len(frames):
        raise SystemExit(f"plan needs {need:.0f} source frames but clip has {len(frames)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scenario}.avi"
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    segments, src, t_out, n_out = [], 0.0, 0.0, 0
    for k, secs in plan:
        n = int(round(secs * fps))
        segments.append({"t0": round(n_out / fps, 3), "t1": round((n_out + n) / fps, 3),
                         "factor": k, "src_t0": round(src / fps, 3)})
        for _ in range(n):
            idx = min(int(round(src)), len(frames) - 1)
            vw.write(apply_effect(frames[idx], effect, n_out / fps, rng))
            src += k
            n_out += 1
    vw.release()
    cfg = dict(base_cfg)
    cfg.update({"weather": weather, "fps": fps, "segments": segments,
                "hud_note": "DEMO: real clip, re-timed speeds + simulated weather",
                "edit": {"scenario": scenario, "effect": effect, "description": desc,
                         "source_frames_used": int(src)}})
    path.with_suffix(".json").write_text(json.dumps(cfg, indent=2))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="real static-camera clip")
    ap.add_argument("--config", required=True, help="site config JSON (zone, curve, ...)")
    ap.add_argument("--scenario", default="all", choices=list(SCENARIOS) + ["all"])
    ap.add_argument("--out-dir", default="demo_real")
    a = ap.parse_args()
    frames, fps = load_frames(Path(a.video))
    base = json.loads(Path(a.config).read_text())
    for name in (SCENARIOS if a.scenario == "all" else [a.scenario]):
        p = build(name, frames, fps, base, Path(a.out_dir))
        print(f"wrote {p} (+ {p.with_suffix('.json').name})")


if __name__ == "__main__":
    main()
