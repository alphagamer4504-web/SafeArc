"""
alert_engine.py - Status classification, degraded-vision fallback, audit log, HUD.

Normal mode   : measured approach speed is compared with dynamic V_safe and
                classified SAFE / CAUTION / WARNING / DANGER.
Degraded mode : when smoothed vision confidence stays low (with hysteresis),
                measured speeds are WITHHELD (never shown, never logged as
                numbers) and the system falls back to a geometry-only curve
                advisory computed by irc_physics.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from irc_physics import SafeSpeedResult
from vision_tracker import TrackMeasurement, VisibilityState


class Status(str, Enum):
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    WARNING = "WARNING"
    DANGER = "DANGER"
    UNASSESSED = "UNASSESSED"   # speed not yet reliable
    ADVISORY = "ADVISORY"       # degraded mode, geometry-only


class Mode(str, Enum):
    NORMAL = "NORMAL"
    DEGRADED = "DEGRADED"


SEVERITY = {Status.UNASSESSED: -1, Status.ADVISORY: 0, Status.SAFE: 0,
            Status.CAUTION: 1, Status.WARNING: 2, Status.DANGER: 3}


@dataclass
class AlertConfig:
    caution_ratio: float = 0.90   # measured / V_safe
    warning_ratio: float = 1.00
    danger_ratio: float = 1.20
    degrade_enter_conf: float = 0.40
    degrade_exit_conf: float = 0.55
    degrade_enter_frames: int = 5
    degrade_exit_frames: int = 15
    min_speed_conf: float = 0.5
    log_interval_s: float = 0.5


def classify(ratio: float, cfg: AlertConfig) -> Status:
    if ratio >= cfg.danger_ratio:
        return Status.DANGER
    if ratio >= cfg.warning_ratio:
        return Status.WARNING
    if ratio >= cfg.caution_ratio:
        return Status.CAUTION
    return Status.SAFE


@dataclass
class TrackAlert:
    track_id: int
    bbox: tuple
    speed_kmh: Optional[float]
    ratio: Optional[float]
    status: Status
    message: str


@dataclass
class Decision:
    mode: Mode
    overall: Status
    advisory_text: str
    safe_kmh: float
    advised_kmh: float
    tracks: List[TrackAlert] = field(default_factory=list)


# --------------------------------------------------------------------------
class AutoWeather:
    """Escalates the physics weather from the vision label (conservative).

    Vision cannot tell rain from fog reliably, so it only *escalates* from the configured base
    weather (never to a milder preset) and holds the escalation for hold_s seconds.
    """
    MAP = {"HAZE": "fog", "DARK": "night", "GLARE": "night", "BLUR": "rain"}
    # rough severity ordering of the presets in irc_physics.WEATHER_PRESETS
    RANK = {"dry": 0, "wet": 1, "rain": 2, "night": 3, "fog": 4, "heavy_rain": 5,
            "dense_fog": 6, "ice": 7}

    def __init__(self, base: str = "dry", hold_s: float = 3.0, enabled=True):
        self.base, self.hold_s, self.enabled = base, hold_s, enabled
        self._current, self._until = base, 0.0

    def update(self, label: str, t: float) -> str:
        if not self.enabled:
            return self.base
        cand = self.MAP.get(label)
        if cand and self.RANK.get(cand, 0) > self.RANK.get(self.base, 0):
            self._current, self._until = cand, t + self.hold_s
        elif t >= self._until:
            self._current = self.base
        return self._current


# --------------------------------------------------------------------------
CSV_COLUMNS = ["timestamp_s", "frame", "event", "mode", "track_id",
               "measured_kmh", "safe_kmh", "advised_kmh", "ratio", "status",
               "vision_conf", "visibility", "weather", "limiting_factor",
               "message"]


class AlertEngine:
    def __init__(self, csv_path: Path, cfg: Optional[AlertConfig] = None):
        self.cfg = cfg or AlertConfig()
        self.mode = Mode.NORMAL
        self._low = 0
        self._high = 0
        self._last_status: Dict[int, Status] = {}
        self._last_log: Dict[int, float] = {}
        self._last_deg_log = -1e9
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(csv_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._fh)
        self._w.writerow(CSV_COLUMNS)

    # -- logging -----------------------------------------------------------
    def _log(self, t, frame, event, track_id, measured, safe: SafeSpeedResult,
             ratio, status, vis: VisibilityState, msg):
        self._w.writerow([
            f"{t:.3f}", frame, event, self.mode.value,
            "" if track_id is None else track_id,
            "WITHHELD" if measured == "WITHHELD" else
            ("" if measured is None else f"{measured:.1f}"),
            f"{safe.v_safe_kmh:.1f}", f"{safe.advised_kmh:.0f}",
            "" if ratio is None else f"{ratio:.2f}", status.value,
            f"{vis.confidence:.2f}", vis.label, safe.weather,
            safe.limiting_factor, msg])
        self._fh.flush()

    def close(self):
        self._fh.close()

    # -- mode machine ------------------------------------------------------
    def _update_mode(self, t, frame, vis, safe):
        c = self.cfg
        if self.mode is Mode.NORMAL:
            self._low = self._low + 1 if vis.confidence < c.degrade_enter_conf else 0
            if self._low >= c.degrade_enter_frames:
                self.mode, self._low, self._high = Mode.DEGRADED, 0, 0
                self._log(t, frame, "MODE_CHANGE", None, None, safe, None,
                          Status.ADVISORY, vis,
                          "vision confidence low: speed estimates withheld, "
                          "geometry-only advisory active")
        else:
            self._high = self._high + 1 if vis.confidence > c.degrade_exit_conf else 0
            if self._high >= c.degrade_exit_frames:
                self.mode, self._low, self._high = Mode.NORMAL, 0, 0
                self._log(t, frame, "MODE_CHANGE", None, None, safe, None,
                          Status.SAFE, vis, "vision recovered: speed monitoring resumed")

    # -- main --------------------------------------------------------------
    def update(self, frame_idx: int, t: float, vis: VisibilityState,
               safe: SafeSpeedResult,
               measurements: List[TrackMeasurement]) -> Decision:
        self._update_mode(t, frame_idx, vis, safe)
        cfg = self.cfg
        advisory = (f"CURVE AHEAD: advised max {safe.advised_kmh:.0f} km/h "
                    f"[{safe.weather}, limited by "
                    f"{safe.limiting_factor.replace('_', ' ')}]")

        if self.mode is Mode.DEGRADED:
            alerts = [TrackAlert(m.track_id, m.bbox, None, None, Status.ADVISORY,
                                 "speed withheld") for m in measurements]
            if t - self._last_deg_log >= cfg.log_interval_s * 2:
                self._last_deg_log = t
                self._log(t, frame_idx, "DEGRADED_ADVISORY", None, "WITHHELD",
                          safe, None, Status.ADVISORY, vis, advisory)
            return Decision(self.mode, Status.ADVISORY, advisory,
                            safe.v_safe_kmh, safe.advised_kmh, alerts)

        alerts, worst = [], Status.SAFE
        for m in measurements:
            if (not m.approaching or m.speed_kmh is None
                    or m.speed_conf < cfg.min_speed_conf):
                alerts.append(TrackAlert(m.track_id, m.bbox, m.speed_kmh, None,
                                         Status.UNASSESSED, "tracking"))
                continue
            ratio = m.speed_kmh / max(safe.v_safe_kmh, 1.0)
            st = classify(ratio, cfg)
            msg = {Status.SAFE: "speed within safe range",
                   Status.CAUTION: "approaching safe-speed limit",
                   Status.WARNING: f"over safe speed: slow to {safe.advised_kmh:.0f}",
                   Status.DANGER: f"SEVERE overspeed: slow to {safe.advised_kmh:.0f}"}[st]
            alerts.append(TrackAlert(m.track_id, m.bbox, m.speed_kmh, ratio, st, msg))
            if SEVERITY[st] > SEVERITY[worst]:
                worst = st
            prev = self._last_status.get(m.track_id)
            due = t - self._last_log.get(m.track_id, -1e9) >= cfg.log_interval_s
            if prev != st or due:
                self._log(t, frame_idx, "STATUS_CHANGE" if prev != st else "MEASURE",
                          m.track_id, m.speed_kmh, safe, ratio, st, vis, msg)
                self._last_status[m.track_id] = st
                self._last_log[m.track_id] = t
        return Decision(self.mode, worst, advisory, safe.v_safe_kmh,
                        safe.advised_kmh, alerts)


# --------------------------------------------------------------------------
# HUD overlay
# --------------------------------------------------------------------------
_COL = {Status.SAFE: (80, 200, 80), Status.CAUTION: (0, 215, 255),
        Status.WARNING: (0, 140, 255), Status.DANGER: (40, 40, 230),
        Status.UNASSESSED: (190, 190, 190), Status.ADVISORY: (200, 160, 60)}


def draw_hud(frame: np.ndarray, zone_polygon, decision: Decision,
             vis: VisibilityState, weather: str, frame_idx: int,
             t: float, scale: float = 1.0, note: str = "") -> np.ndarray:
    """Draw the HUD. scale > 1 enlarges low-resolution footage first so text stays readable."""
    if scale != 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.polylines(out, [(np.asarray(zone_polygon, np.float32) * scale).astype(np.int32)],
                  True, (255, 255, 0), 1, cv2.LINE_AA)

    for a in decision.tracks:
        x, y, bw, bh = [int(v * scale) for v in a.bbox]
        col = _COL[a.status]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), col, 2)
        label = ("speed withheld" if decision.mode is Mode.DEGRADED else
                 f"{a.speed_kmh:.0f} km/h" if a.speed_kmh is not None
                 and a.status is not Status.UNASSESSED else "tracking")
        cv2.putText(out, f"#{a.track_id} {label}", (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    banner_col = _COL[decision.overall]
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (w, 58), (20, 20, 20), -1)
    out = cv2.addWeighted(ov, 0.7, out, 0.3, 0)
    cv2.rectangle(out, (0, 0), (8, 58), banner_col, -1)
    title = ("DEGRADED VISION - SPEED WITHHELD" if decision.mode is Mode.DEGRADED
             else f"MODE NORMAL | STATUS {decision.overall.value}")
    cv2.putText(out, title, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                banner_col, 2, cv2.LINE_AA)
    cv2.putText(out, decision.advisory_text, (16, 46), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (240, 240, 240), 1, cv2.LINE_AA)

    if note:   # disclosure label, e.g. that the clip was edited for a demo
        (tw, _), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(out, note, (max(w - tw - 8, 8), h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 230, 255), 1, cv2.LINE_AA)

    # confidence bar + stats
    bx, by, bw_ = 16, h - 26, 150
    cv2.rectangle(out, (bx, by), (bx + bw_, by + 10), (70, 70, 70), -1)
    cc = (80, 200, 80) if vis.confidence >= 0.55 else (0, 140, 255) \
        if vis.confidence >= 0.40 else (40, 40, 230)
    cv2.rectangle(out, (bx, by), (bx + int(bw_ * vis.confidence), by + 10), cc, -1)
    cv2.putText(out, f"vision {vis.confidence:.2f} [{vis.label}] weather={weather} "
                f"t={t:.1f}s", (bx, by - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out
