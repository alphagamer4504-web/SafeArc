"""
generate_demo_clip.py - Synthetic roadside-camera clips with exact ground truth.

Vehicles of known speed drive toward a fixed perspective camera on a 7 m wide,
80 m long road zone. Weather effects (rain, fog, fog onset, night + glare) are
applied to the rendered image so SafeArc can be exercised, and its speed
estimates scored, without any field footage.

Each clip is written with a JSON sidecar (same stem) holding the calibration,
curve geometry, base weather and ground-truth vehicle speeds.

Usage:
    python generate_demo_clip.py --scenario fog_onset --out-dir demo_clips
    python generate_demo_clip.py --scenario all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W_M, L_M, PPM = 7.0, 80.0, 30          # road width, zone length (m), bev px/m
FRAME_W, FRAME_H = 640, 480
CAM_POLY = np.array([[100, 470], [540, 470], [360, 170], [280, 170]], np.float32)
VEH_LEN, VEH_WID = 4.4, 1.9
LANES_X = (1.75, 5.25)

CURVE = {"name": "Demo curve", "radius_m": 120.0, "superelevation": 0.06,
         "grade_pct": -3.0, "sight_distance_m": 120.0}

# scenario -> (suggested base weather for physics, description)
SCENARIOS = {
    "clear_day":   ("dry", "Clear daylight, dry road"),
    "rain":        ("wet", "Rain streaks, wet road reported by weather feed"),
    "fog_onset":   ("dry", "Clear start, fog thickens between 8 s and 14 s"),
    "fog":         ("dry", "Dense fog for the whole clip"),
    "night_glare": ("dry", "Night scene, only headlight glare visible"),
}
VEHICLE_SPEEDS_KMH = [48, 62, 78, 55, 85, 70]
VEHICLE_START_S = [1.8, 5.0, 8.3, 11.8, 15.2, 18.8]


class Renderer:
    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        bev = np.array([[0, L_M * PPM], [W_M * PPM, L_M * PPM],
                        [W_M * PPM, 0], [0, 0]], np.float32)
        self.H = cv2.getPerspectiveTransform(bev, CAM_POLY)
        self.bev_size = (int(W_M * PPM), int(L_M * PPM))   # (w, h)
        self.background = self._make_background()

    def _warp(self, layer, interp=cv2.INTER_LINEAR):
        return cv2.warpPerspective(layer, self.H, (FRAME_W, FRAME_H), flags=interp)

    def _make_background(self):
        rng = self.rng
        bg = np.zeros((FRAME_H, FRAME_W, 3), np.float32)
        for y in range(FRAME_H):                       # sky -> grass
            bg[y] = (200, 170, 120) if y < 150 else (60, 120, 70)
        bg += rng.normal(0, 5, bg.shape).astype(np.float32)
        for _ in range(25):                            # static trees / shrubs
            x, y = int(rng.integers(0, FRAME_W)), int(rng.integers(150, 300))
            cv2.circle(bg, (x, y), int(rng.integers(6, 18)),
                       (30, 90, 40), -1)
        road_mask = self._warp(np.full(self.bev_size[::-1], 255, np.uint8)) > 0
        road = 95 + rng.normal(0, 7, (FRAME_H, FRAME_W)).astype(np.float32)
        bg[road_mask] = np.dstack([road] * 3)[road_mask]
        marks = np.zeros(self.bev_size[::-1], np.uint8)
        e = int(0.15 * PPM)
        cv2.rectangle(marks, (e, 0), (e + 5, marks.shape[0]), 255, -1)
        cv2.rectangle(marks, (marks.shape[1] - e - 5, 0),
                      (marks.shape[1] - e, marks.shape[0]), 255, -1)
        for y0 in range(0, marks.shape[0], int(6 * PPM)):
            cv2.rectangle(marks, (marks.shape[1] // 2 - 3, y0),
                          (marks.shape[1] // 2 + 3, y0 + int(3 * PPM)), 255, -1)
        mk = self._warp(marks) > 60
        bg[mk] = (215, 215, 215)
        return bg

    def render(self, t: float, vehicles: list, scenario: str,
               duration: float) -> np.ndarray:
        layer = np.zeros(self.bev_size[::-1] + (3,), np.uint8)
        vmask = np.zeros(self.bev_size[::-1], np.uint8)
        lights = []
        for v in vehicles:
            yc = L_M + VEH_LEN / 2 - v["speed_kmh"] / 3.6 * (t - v["t_start"])
            if t < v["t_start"] or yc < -VEH_LEN:
                continue
            xc = v["lane_x"]
            cx, cy = xc * PPM, (L_M - yc) * PPM
            p1 = (int(cx - VEH_WID / 2 * PPM), int(cy - VEH_LEN / 2 * PPM))
            p2 = (int(cx + VEH_WID / 2 * PPM), int(cy + VEH_LEN / 2 * PPM))
            cv2.rectangle(layer, p1, p2, v["color"], -1)
            cv2.rectangle(vmask, p1, p2, 255, -1)
            q1 = (p1[0] + 8, p1[1] + int(0.2 * VEH_LEN * PPM))
            q2 = (p2[0] - 8, p2[1] - int(0.2 * VEH_LEN * PPM))
            cv2.rectangle(layer, q1, q2, tuple(int(c * 0.55) for c in v["color"]), -1)
            lights.append((xc, yc - VEH_LEN / 2))
        frame = self.background.copy()
        cam_v = self._warp(layer).astype(np.float32)
        cam_m = (self._warp(vmask) > 100)[..., None]
        frame = np.where(cam_m, cam_v, frame)

        if scenario == "rain":
            frame = self._rain(frame)
        elif scenario == "fog":
            frame = self._fog(frame, 0.22)
        elif scenario == "fog_onset":
            k = float(np.clip((t - 8.0) / 6.0, 0, 1))
            frame = self._fog(frame, 1.0 - 0.80 * k) if k > 0 else frame
        elif scenario == "night_glare":
            frame = self._night(frame, lights)
        frame += self.rng.normal(0, 2.0, frame.shape).astype(np.float32)
        return np.clip(frame, 0, 255).astype(np.uint8)

    def _rain(self, frame):
        frame = frame * 0.82
        streaks = np.zeros(frame.shape[:2], np.float32)
        for _ in range(70):
            x, y = int(self.rng.integers(0, FRAME_W)), int(self.rng.integers(0, FRAME_H))
            cv2.line(streaks, (x, y), (x - 3, y + 14), 255, 1)
        frame += 0.30 * streaks[..., None]
        return cv2.GaussianBlur(frame, (3, 3), 0)

    def _fog(self, frame, clarity):
        fogged = clarity * frame + (1 - clarity) * 205.0
        sigma = 0.2 + 3.0 * (1 - clarity)
        return cv2.GaussianBlur(fogged, (0, 0), sigma)

    def _night(self, frame, lights):
        frame = frame * 0.12
        glow = np.zeros(frame.shape[:2], np.float32)
        for xc, yc in lights:
            if yc < 0:
                continue
            for dx in (-0.6, 0.6):
                pts = self._to_cam([(xc + dx - 0.5, yc), (xc + dx + 0.5, yc),
                                    (xc + dx, yc)])
                ppm = float(np.hypot(*(pts[1] - pts[0])))
                cv2.circle(glow, tuple(int(v) for v in pts[2]),
                           max(int(0.22 * ppm), 2), 255, -1)
        big = cv2.GaussianBlur(glow, (0, 0), 14) * 5.0
        frame += (glow * 1.0 + big)[..., None]
        return frame

    def _to_cam(self, world_pts):
        bev = np.array([[x * PPM, (L_M - y) * PPM] for x, y in world_pts],
                       np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(bev, self.H).reshape(-1, 2)


def _open_writer(path: Path, fps: int):
    for suffix, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
        p = path.with_suffix(suffix)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), fps,
                            (FRAME_W, FRAME_H))
        if w.isOpened():
            return w, p
    raise RuntimeError("no usable OpenCV video codec found")


def generate(scenario: str, out_dir: Path, fps: int = 25, duration: float = 26.0,
             seed: int = 7) -> Path:
    if scenario not in SCENARIOS:
        raise KeyError(f"unknown scenario {scenario}; options: {list(SCENARIOS)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    palette = [(40, 40, 210), (200, 80, 40), (230, 230, 230), (30, 200, 230),
               (60, 160, 60), (150, 40, 150)]
    vehicles = [{"id": i + 1, "speed_kmh": s, "t_start": t0,
                 "lane_x": LANES_X[i % 2], "color": palette[i % len(palette)]}
                for i, (s, t0) in enumerate(zip(VEHICLE_SPEEDS_KMH, VEHICLE_START_S))]
    rend = Renderer(seed)
    writer, path = _open_writer(out_dir / f"{scenario}", fps)
    for i in range(int(duration * fps)):
        writer.write(rend.render(i / fps, vehicles, scenario, duration))
    writer.release()

    base_weather, desc = SCENARIOS[scenario]
    meta = {
        "description": desc, "fps": fps, "duration_s": duration,
        "zone": {"pixel_polygon": CAM_POLY.tolist(), "width_m": W_M,
                 "length_m": L_M},
        "curve": CURVE, "weather": base_weather, "approach_sign": -1,
        "ground_truth": {"length_m": L_M, "vehicles": [
            {k: v for k, v in veh.items() if k != "color"} for veh in vehicles]},
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="all",
                    choices=list(SCENARIOS) + ["all"])
    ap.add_argument("--out-dir", default="demo_clips")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--duration", type=float, default=26.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    names = list(SCENARIOS) if a.scenario == "all" else [a.scenario]
    for n in names:
        p = generate(n, Path(a.out_dir), a.fps, a.duration, a.seed)
        print(f"wrote {p}  (+ {p.with_suffix('.json').name})")


if __name__ == "__main__":
    main()
