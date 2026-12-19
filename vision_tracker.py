"""
vision_tracker.py - Vehicle speed estimation + visibility assessment for SafeArc.

Works on any existing monocular feed (roadside CCTV, dashcam clip, video file).

Pipeline per frame
  1. Mask the frame to a calibrated road zone (4 pixel corners <-> real metres).
  2. OpenCV MOG2 background subtraction -> foreground blobs -> centroids.
  3. Map centroids to road-plane metres with a homography, track them with a
     constant-velocity greedy tracker, estimate speed by a linear fit of
     along-road distance vs time.
  4. Independently score image quality (brightness, contrast, sharpness,
     glare) -> smoothed vision confidence in [0, 1] and a visibility label.

Calibration is mandatory: without a real-world zone size, pixel motion cannot
be turned into km/h. See README "Calibration".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Calibrated road zone
# --------------------------------------------------------------------------
class RoadZone:
    """Pixel quadrilateral <-> road-plane rectangle (metres).

    pixel_polygon order: near-left, near-right, far-right, far-left
    (near = bottom of image). World frame: x across the road (0..width_m),
    y along the road away from the camera (0..length_m).
    """

    def __init__(self, pixel_polygon, width_m: float, length_m: float):
        poly = np.asarray(pixel_polygon, dtype=np.float32).reshape(-1, 2)
        if poly.shape != (4, 2):
            raise ValueError("pixel_polygon must have exactly 4 (x, y) corners")
        if width_m <= 0 or length_m <= 0:
            raise ValueError("zone width_m and length_m must be > 0 "
                             "(uncalibrated zone)")
        if abs(cv2.contourArea(poly)) < 100:
            raise ValueError("zone polygon area is degenerate")
        self.pixel_polygon = poly
        self.width_m = float(width_m)
        self.length_m = float(length_m)
        dst = np.array([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]],
                       dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(poly, dst)
        x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
        self.bbox = (x, y, w, h)

    @classmethod
    def from_dict(cls, d: dict) -> "RoadZone":
        return cls(d["pixel_polygon"], d["width_m"], d["length_m"])

    def to_world(self, pts_px) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def mask(self, shape_hw) -> np.ndarray:
        m = np.zeros(shape_hw[:2], np.uint8)
        cv2.fillPoly(m, [self.pixel_polygon.astype(np.int32)], 255)
        return m


# --------------------------------------------------------------------------
# Visibility / vision confidence
# --------------------------------------------------------------------------
@dataclass
class VisibilityConfig:
    """Thresholds are scene-dependent: tune them per camera (README)."""
    lum_dark: float = 25.0       # below -> score 0
    lum_ok: float = 70.0         # above -> score 1
    lum_over_start: float = 200.0
    lum_over_end: float = 245.0
    contrast_lo: float = 12.0    # gray std inside zone
    contrast_hi: float = 30.0
    sharp_lo: float = 20.0       # Laplacian variance (320 px wide crop)
    sharp_hi: float = 120.0
    glare_frac_lo: float = 0.004  # fraction of saturated pixels
    glare_frac_hi: float = 0.04
    smoothing: float = 0.15      # EMA factor for confidence


@dataclass
class VisibilityState:
    brightness: float
    contrast: float
    sharpness: float
    glare_frac: float
    raw_confidence: float
    confidence: float
    label: str   # CLEAR | HAZE | DARK | GLARE | BLUR

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _ramp(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))


class VisibilityAnalyzer:
    """Scores frame quality inside the road zone."""

    def __init__(self, zone: RoadZone, cfg: Optional[VisibilityConfig] = None):
        self.zone = zone
        self.cfg = cfg or VisibilityConfig()
        self._ema: Optional[float] = None
        self._mask_cache = None

    def _masked(self, shape):
        if self._mask_cache is None or self._mask_cache[0] != shape[:2]:
            m = self.zone.mask(shape)
            x, y, w, h = self.zone.bbox
            crop = m[y:y + h, x:x + w]
            scale = 320.0 / max(w, 1)
            size = (320, max(int(h * scale), 8))
            crop_s = cv2.resize(crop, size, interpolation=cv2.INTER_NEAREST)
            inner = cv2.erode(crop_s, np.ones((5, 5), np.uint8))
            self._mask_cache = (shape[:2], crop > 0, size, inner > 0)
        return self._mask_cache

    def analyze(self, frame_bgr: np.ndarray) -> VisibilityState:
        c = self.cfg
        _, mask_crop, size, inner = self._masked(frame_bgr.shape)
        x, y, w, h = self.zone.bbox
        gray = cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        px = gray[mask_crop]
        if px.size == 0:
            return VisibilityState(0, 0, 0, 0, 0.0, 0.0, "DARK")

        lum = float(px.mean())
        contrast = float(px.std())
        glare = float((px >= 250).mean())

        gs = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        lap = cv2.Laplacian(gs, cv2.CV_64F)
        sharp = float(lap[inner].var()) if inner.any() else 0.0

        s_b = min(_ramp(lum, c.lum_dark, c.lum_ok),
                  1.0 - _ramp(lum, c.lum_over_start, c.lum_over_end))
        s_c = _ramp(contrast, c.contrast_lo, c.contrast_hi)
        s_s = _ramp(sharp, c.sharp_lo, c.sharp_hi)
        s_g = 1.0 - _ramp(glare, c.glare_frac_lo, c.glare_frac_hi)

        raw = (max(s_b, 1e-3) ** 0.30 * max(s_c, 1e-3) ** 0.30 *
               max(s_s, 1e-3) ** 0.25 * max(s_g, 1e-3) ** 0.15)
        self._ema = raw if self._ema is None else (
            (1 - c.smoothing) * self._ema + c.smoothing * raw)

        scores = {"DARK": s_b, "HAZE": s_c, "BLUR": s_s, "GLARE": s_g}
        worst = min(scores, key=scores.get)
        label = "CLEAR" if scores[worst] >= 0.6 else worst
        return VisibilityState(lum, contrast, sharp, glare, raw,
                               float(self._ema), label)


# --------------------------------------------------------------------------
# Tracking and speed estimation
# --------------------------------------------------------------------------
@dataclass
class Track:
    track_id: int
    samples: list = field(default_factory=list)   # (t, x_m, y_m)
    missed: int = 0
    last_bbox: tuple = (0, 0, 0, 0)
    last_px: tuple = (0.0, 0.0)
    speed_kmh: Optional[float] = None
    speed_conf: float = 0.0
    direction: int = 0   # sign of dy/dt
    last_world: tuple = (0.0, 0.0)   # updated even for clipped detections

    def predicted_y(self, t: float) -> float:
        if not self.samples:
            return self.last_world[1]
        if len(self.samples) >= 2:
            (t0, _, y0), (t1, _, y1) = self.samples[-2], self.samples[-1]
            if t1 > t0:
                return y1 + (y1 - y0) / (t1 - t0) * (t - t1)
        return self.samples[-1][2]


@dataclass
class TrackMeasurement:
    track_id: int
    bbox: tuple
    centroid_px: tuple
    world_xy: tuple
    speed_kmh: Optional[float]
    speed_conf: float
    approaching: bool
    n_samples: int


class SpeedTracker:
    """MOG2 + centroid tracker producing per-track speed estimates."""

    def __init__(self, zone: RoadZone, approach_sign: int = -1,
                 min_area_px: int = 40, max_area_frac: float = 0.35,
                 match_gate_m: float = 5.0, max_missed: int = 6,
                 fit_window: int = 15, min_samples: int = 8,
                 warmup_frames: int = 15, var_threshold: float = 25.0,
                 ground_point: str = "centroid", min_motion_m: float = 1.0):
        if ground_point not in ("centroid", "bottom"):
            raise ValueError("ground_point must be 'centroid' or 'bottom'")
        self.ground_point = ground_point
        self.min_motion_m = min_motion_m
        self.zone = zone
        self.approach_sign = 1 if approach_sign >= 0 else -1
        self.min_area_px = min_area_px
        self.max_area_frac = max_area_frac
        self.gate = match_gate_m
        self.max_missed = max_missed
        self.fit_window = fit_window
        self.min_samples = min_samples
        self.warmup = warmup_frames
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=var_threshold, detectShadows=False)
        self.tracks: dict[int, Track] = {}
        self.closed: list[Track] = []
        self._next_id = 1
        self._n = 0
        self._mask = None
        self._inner = None
        self._zone_area = None
        self._k_open = np.ones((3, 3), np.uint8)
        self._k_close = np.ones((7, 7), np.uint8)

    # -- helpers -----------------------------------------------------------
    def _prepare(self, shape):
        self._mask = self.zone.mask(shape)
        self._inner = cv2.erode(self._mask, np.ones((7, 7), np.uint8))
        self._zone_area = float(cv2.countNonZero(self._mask))

    def _detect(self, frame):
        roi = cv2.bitwise_and(frame, frame, mask=self._mask)
        fg = self.bg.apply(roi)
        if self._n <= self.warmup:
            return [], False
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.medianBlur(fg, 5)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._k_close)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area_px:
                continue
            if area > self.max_area_frac * self._zone_area:
                return [], True   # global illumination change, not a vehicle
            x, y, w, h = cv2.boundingRect(c)
            m = cv2.moments(c)
            if m["m00"] == 0:
                continue
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            if self.ground_point == "bottom":   # ground contact for elevated cameras
                cx, cy = x + w / 2.0, float(y + h)
            sub_fg = fg[y:y + h, x:x + w] > 0
            ring = self._inner[y:y + h, x:x + w] == 0
            clipped = bool(np.any(sub_fg & ring))
            dets.append(((x, y, w, h), (cx, cy), clipped))
        return dets, False

    def _estimate(self, tr: Track):
        if len(tr.samples) < self.min_samples:
            tr.speed_kmh, tr.speed_conf = None, 0.0
            return
        s = np.array(tr.samples[-self.fit_window:])
        t, y = s[:, 0], s[:, 2]
        if t[-1] - t[0] < 0.2:
            return
        A = np.vstack([t - t[0], np.ones_like(t)]).T
        (slope, icpt), *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - (A @ np.array([slope, icpt]))
        rms = float(np.sqrt(np.mean(resid ** 2)))
        tr.speed_kmh = abs(slope) * 3.6
        tr.direction = int(np.sign(slope)) if abs(slope) > 0.5 else 0
        tr.speed_conf = float(np.clip(len(s) / (2.0 * self.min_samples), 0, 1)
                              * (1.0 - np.clip(rms / 1.0, 0, 1)))

    # -- main entry --------------------------------------------------------
    def process(self, frame: np.ndarray, t: float) -> List[TrackMeasurement]:
        if self._mask is None or self._mask.shape != frame.shape[:2]:
            self._prepare(frame.shape)
        self._n += 1
        dets, global_change = self._detect(frame)

        world = [self.zone.to_world([d[1]])[0] for d in dets]
        unmatched = set(range(len(dets)))
        pairs = []
        for tid, tr in self.tracks.items():
            py = tr.predicted_y(t)
            px_ = tr.samples[-1][1] if tr.samples else tr.last_world[0]
            for di in unmatched:
                d = np.hypot(world[di][0] - px_, world[di][1] - py)
                if d <= self.gate:
                    pairs.append((d, tid, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for d, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid)
            used_d.add(di)
            tr = self.tracks[tid]
            bbox, cpx, clipped = dets[di]
            tr.last_bbox, tr.last_px, tr.missed = bbox, cpx, 0
            tr.last_world = (float(world[di][0]), float(world[di][1]))
            if not clipped:
                tr.samples.append((t, float(world[di][0]), float(world[di][1])))
                self._estimate(tr)
        unmatched -= used_d

        for di in unmatched:
            bbox, cpx, clipped = dets[di]
            tr = Track(self._next_id, last_bbox=bbox, last_px=cpx,
                       last_world=(float(world[di][0]), float(world[di][1])))
            self._next_id += 1
            if not clipped:
                tr.samples.append((t, float(world[di][0]), float(world[di][1])))
            self.tracks[tr.track_id] = tr
            used_t.add(tr.track_id)

        for tid in list(self.tracks):
            if tid not in used_t:
                tr = self.tracks[tid]
                tr.missed += 1
                if tr.missed > self.max_missed or global_change:
                    self._close(tid)

        out = []
        for tid in used_t:
            tr = self.tracks.get(tid)
            if tr is None or not tr.samples:
                continue
            if (len(tr.samples) >= 2 * self.min_samples and
                    abs(tr.samples[-1][2] - tr.samples[0][2]) < self.min_motion_m):
                continue   # stationary clutter (lane-marking flicker), not a moving vehicle
            out.append(TrackMeasurement(
                tid, tr.last_bbox, tr.last_px, tr.samples[-1][1:], tr.speed_kmh,
                tr.speed_conf, tr.direction == self.approach_sign,
                len(tr.samples)))
        return out

    def _close(self, tid: int):
        tr = self.tracks.pop(tid)
        if len(tr.samples) >= self.min_samples:
            self.closed.append(tr)

    def finalize(self) -> List[Track]:
        for tid in list(self.tracks):
            self._close(tid)
        return self.closed
