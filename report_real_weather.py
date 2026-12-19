"""
report_real_weather.py - Run SafeArc on every edited real-clip scenario and summarise honestly.

For each <scenario>.avi/.json made by real_clip_weather.py it runs the normal pipeline
(main.run_pipeline), then reports:
  * status counts from the audit CSV (SAFE / CAUTION / WARNING / DANGER, as logged)
  * share of frames spent in DEGRADED vision mode (speeds withheld)
  * proportionality check: per speed-edit segment, the median measured speed divided by the
    first segment's median, compared with the applied factor k / k_first. This does NOT depend on
    the (unverified) metre scale, so it tests the measurement chain itself.

Nothing here edits or selects results; it only reads what SafeArc logged.

Usage:
    python report_real_weather.py --clips-dir demo_real --out-dir demo_real_out
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from main import run_pipeline


def read_rows(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def status_counts(rows):
    c = defaultdict(int)
    for r in rows:
        if r["event"] in ("MEASURE", "STATUS_CHANGE") and r["mode"] == "NORMAL":
            c[r["status"]] += 1
    return dict(c)


def proportionality(rows, segments, ref_kmh=None):
    """Per segment: median over tracks of each track's median measured speed (NORMAL mode)."""
    by_track = defaultdict(list)
    for r in rows:
        if r["track_id"] and r["mode"] == "NORMAL" and r["measured_kmh"] not in ("", "WITHHELD"):
            by_track[r["track_id"]].append((float(r["timestamp_s"]), float(r["measured_kmh"])))
    seg_vals = [[] for _ in segments]
    for tid, pts in by_track.items():
        if len(pts) < 2:
            continue
        tmid = float(np.median([t for t, _ in pts]))
        for i, s in enumerate(segments):
            if s["t0"] + 0.4 <= tmid < s["t1"]:
                seg_vals[i].append(float(np.median([v for _, v in pts])))
    out = []
    base = (ref_kmh, 1.0) if ref_kmh else None
    for s, vals in zip(segments, seg_vals):
        med = float(np.median(vals)) if vals else None
        if base is None and med is not None:
            base = (med, s["factor"])
        out.append({"factor": s["factor"], "n_tracks": len(vals), "median_kmh": med,
                    "ratio": (med / base[0]) if (med and base) else None,
                    "expected": (s["factor"] / base[1]) if base else None,
                    "error_pct": (100.0 * (med / base[0] / (s["factor"] / base[1]) - 1.0))
                    if (med and base) else None})
    return out


def reference_speed(video, cfg_path, out_dir):
    """Median per-track speed on the UNEDITED clip (k = 1, no weather): the scale-free baseline."""
    cfg = json.loads(Path(cfg_path).read_text())
    s = run_pipeline(Path(video), cfg, out_dir / "reference", save_video=False,
                     auto_weather=False, tag="reference")
    vals = [float(np.median(v)) for v in s["normal_speeds"].values() if len(v) >= 3]
    vals = [v for v in vals if v > 10]
    return float(np.median(vals)), len(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--out-dir", default="demo_real_out")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--reference-video", help="the original, unedited clip (scale-free baseline)")
    ap.add_argument("--reference-config", help="site config for the reference clip")
    a = ap.parse_args()
    clips_dir, out_dir = Path(a.clips_dir), Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref, ref_n = None, 0
    if a.reference_video and a.reference_config:
        ref, ref_n = reference_speed(a.reference_video, a.reference_config, out_dir)
        print(f"reference (unedited clip): median {ref:.1f} km/h over {ref_n} tracks")
    order = ["clear_day", "wet_rain", "heavy_rain", "fog_onset", "night"]
    lines = ["# SafeArc on an edited real clip: results as logged\n",
             "Source: one real static-camera highway clip. Speeds are re-timed by a known factor and "
             "weather is simulated on the image. Absolute km/h depend on an assumed metre scale "
             "and are not real-world speeds; the proportionality column is the scale-free check.\n"]
    if ref:
        lines.append(f"Baseline for the check: unedited clip, median {ref:.1f} km/h over {ref_n} "
                     "tracks (same assumed scale). Expected speed in an edited segment = baseline x factor.\n")
    for name in order:
        cfg_path = clips_dir / f"{name}.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        s = run_pipeline(clips_dir / f"{name}.avi", cfg, out_dir, save_video=not a.no_video)
        rows = read_rows(s["csv"])
        deg = 100.0 * s["degraded_frames"] / max(s["frames"], 1)
        counts = status_counts(rows)
        lines.append(f"## {name}: {cfg['edit']['description']}\n")
        lines.append(f"- weather presets used by physics: {', '.join(s['weather_used'])}; "
                     f"V_safe km/h: {s['safe_kmh']}")
        lines.append(f"- degraded (speeds withheld): {deg:.0f}% of frames")
        lines.append(f"- logged statuses (normal mode): {counts or 'none (no speeds shown)'}")
        pr = proportionality(rows, cfg["segments"], ref)
        if any(p["median_kmh"] for p in pr):
            lines.append("\n| applied factor | tracks | median measured km/h | measured ratio | expected ratio | error |")
            lines.append("|---|---|---|---|---|---|")
            for p in pr:
                if p["median_kmh"]:
                    lines.append(f"| x{p['factor']:.2f} | {p['n_tracks']} | {p['median_kmh']:.1f} | "
                                 f"{p['ratio']:.2f} | {p['expected']:.2f} | "
                                 f"{p['error_pct']:+.0f}% |")
        lines.append("")
        print(f"{name}: degraded {deg:.0f}% statuses {counts}")
    text = "\n".join(lines)
    (out_dir / "REAL_WEATHER_RESULTS.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
