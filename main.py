"""
main.py - SafeArc command line pipeline.

Sub-commands
  physics   print V_safe for a curve under every weather preset (no video)
  run       process a video file (CCTV / dashcam clip) -> audit CSV + HUD video
  demo      generate one synthetic scenario and run it
  sweep     generate + run every scenario and print a scored summary table
  weather-sweep  degrade one real clip into weather variants (no speed edits) and run each

Examples
  python main.py physics --radius 120 --superelevation 0.06 --grade -3 --sight 120
  python main.py demo --scenario fog_onset --show
  python main.py run --video my_clip.mp4 --config my_site.json --weather wet
  python main.py sweep
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import generate_demo_clip as gen
from alert_engine import AlertConfig, AlertEngine, AutoWeather, Mode, Status, draw_hud
from irc_physics import (WEATHER_PRESETS, CurveGeometry, compute_safe_speed,
                         safe_speed_table)
from vision_tracker import (RoadZone, SpeedTracker, VisibilityAnalyzer,
                            VisibilityConfig)

DEFAULT_CURVE = {"name": "Curve", "radius_m": 120.0, "superelevation": 0.06,
                 "grade_pct": 0.0, "sight_distance_m": 120.0}


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
def build_config(args, video: Path | None) -> dict:
    cfg = {"curve": dict(DEFAULT_CURVE), "weather": "dry", "approach_sign": -1,
           "vision": {}, "alert": {}}
    sidecar = None
    if getattr(args, "config", None):
        sidecar = Path(args.config)
    elif video is not None and video.with_suffix(".json").exists():
        sidecar = video.with_suffix(".json")
    if sidecar:
        loaded = json.loads(sidecar.read_text())
        for k, v in loaded.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    # CLI overrides
    for key, arg in (("radius_m", "radius"), ("superelevation", "superelevation"),
                     ("grade_pct", "grade"), ("sight_distance_m", "sight")):
        if getattr(args, arg, None) is not None:
            cfg["curve"][key] = getattr(args, arg)
    if getattr(args, "weather", None):
        cfg["weather"] = args.weather
    if getattr(args, "ground_point", None):
        cfg["ground_point"] = args.ground_point
    return cfg


# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------
def _hud_note(cfg: dict, t: float) -> str:
    """Optional on-screen disclosure for edited demo clips (display only, no effect on logic)."""
    note = cfg.get("hud_note", "")
    for seg in cfg.get("segments", []):
        if seg["t0"] <= t < seg["t1"]:
            note = f"{note} | speed edit x{seg['factor']:.2f}".strip(" |")
    return note


def _check_zone_fit(zone: RoadZone, w: int, h: int) -> None:
    """Warn when the calibrated polygon does not fit this video (wrong resolution/camera)."""
    poly = zone.pixel_polygon
    msgs = []
    if np.any(poly[:, 0] < 0) or np.any(poly[:, 0] >= w) or \
            np.any(poly[:, 1] < 0) or np.any(poly[:, 1] >= h):
        msgs.append(f"zone corners fall outside the {w}x{h} frame")
    frac = cv2.contourArea(poly) / float(max(w * h, 1))
    if frac < 0.03:
        msgs.append(f"zone covers only {frac:.1%} of the {w}x{h} frame")
    if msgs:
        print("WARNING: " + "; ".join(msgs) + ". The polygon is in pixel coordinates of the "
              "video it was made for. Re-mark it for this video with:\n"
              "  python calibrate_zone.py --video <your video> --width-m W --length-m L "
              "--out my_site.json", file=sys.stderr)


def run_pipeline(video: Path, cfg: dict, out_dir: Path, show: bool = False,
                 save_video: bool = True, auto_weather: bool = True,
                 max_frames: int | None = None, tag: str | None = None,
                 start_s: float = 0.0, end_s: float | None = None) -> dict:
    if "zone" not in cfg:
        raise SystemExit("No road-zone calibration found. Provide --config JSON "
                         "with a 'zone' block (see README 'Calibration') or use a "
                         "clip with a .json sidecar. Refusing to guess speeds "
                         "from an uncalibrated zone.")
    zone = RoadZone.from_dict(cfg["zone"])
    geometry = CurveGeometry(**cfg["curve"])
    tracker = SpeedTracker(zone, approach_sign=cfg.get("approach_sign", -1),
                           ground_point=cfg.get("ground_point", "centroid"))
    vis_an = VisibilityAnalyzer(zone, VisibilityConfig(**cfg.get("vision", {})))
    resolver = AutoWeather(cfg["weather"], enabled=auto_weather)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.get("fps", 25)
    _check_zone_fit(zone, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    tag = tag or video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{tag}_audit.csv"
    engine = AlertEngine(csv_path, AlertConfig(**cfg.get("alert", {})))

    writer, out_video = None, None
    safe_cache: dict = {}
    status_counts: dict = defaultdict(int)
    normal_speeds: dict = defaultdict(list)
    track_pos: dict = defaultdict(list)
    degraded_frames = frames = 0
    weather_seen = set()

    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_s * fps)))
    limit = int(round((end_s - start_s) * fps)) if end_s else None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames) or (limit and idx >= limit):
            break
        t = idx / fps
        vis = vis_an.analyze(frame)
        weather = resolver.update(vis.label, t)
        weather_seen.add(weather)
        if weather not in safe_cache:
            safe_cache[weather] = compute_safe_speed(geometry, weather)
        safe = safe_cache[weather]

        meas = tracker.process(frame, t)
        decision = engine.update(idx, t, vis, safe, meas)

        for m in meas:
            track_pos[m.track_id].append((t, m.world_xy[1]))
        for a in decision.tracks:
            if decision.mode is Mode.NORMAL and a.status is not Status.UNASSESSED \
                    and a.speed_kmh is not None:
                normal_speeds[a.track_id].append(a.speed_kmh)
        status_counts[decision.overall.value] += 1
        degraded_frames += decision.mode is Mode.DEGRADED
        frames += 1

        if save_video or show:
            hud = draw_hud(frame, zone.pixel_polygon, decision, vis, weather, idx, t,
                           scale=3.0 if frame.shape[1] <= 480 else 1.0,
                           note=_hud_note(cfg, t))
            if save_video:
                if writer is None:
                    h, w = hud.shape[:2]
                    for suf, cc in ((".mp4", "mp4v"), (".avi", "MJPG")):
                        out_video = out_dir / f"{tag}_hud{suf}"
                        writer = cv2.VideoWriter(str(out_video),
                                                 cv2.VideoWriter_fourcc(*cc), fps, (w, h))
                        if writer.isOpened():
                            break
                writer.write(hud)
            if show:
                cv2.imshow("SafeArc", hud)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        idx += 1

    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    engine.close()
    tracker.finalize()

    return {"video": str(video), "tag": tag, "frames": frames,
            "degraded_frames": degraded_frames, "status_frames": dict(status_counts),
            "csv": str(csv_path), "hud_video": str(out_video) if out_video else None,
            "weather_used": sorted(weather_seen),
            "safe_kmh": {w: round(s.v_safe_kmh, 1) for w, s in safe_cache.items()},
            "normal_speeds": {k: v for k, v in normal_speeds.items()},
            "track_pos": dict(track_pos)}


def evaluate(summary: dict, cfg: dict) -> dict:
    """Score tracked speeds against synthetic ground truth (demo clips only)."""
    gt = cfg.get("ground_truth")
    if not gt:
        return {}
    L = gt["length_m"]
    per_gt: dict = defaultdict(list)   # gt id -> speed estimates (NORMAL mode)
    claimed = set()
    for tid, pos in summary["track_pos"].items():
        if len(pos) < 8:
            continue
        best, best_err = None, 1e9
        for v in gt["vehicles"]:
            e = np.mean([abs(y - (L + 2.2 - v["speed_kmh"] / 3.6 * (t - v["t_start"])))
                         for t, y in pos])
            if e < best_err:
                best, best_err = v, e
        if best is None or best_err > 4.0:
            continue
        claimed.add(best["id"])
        per_gt[best["id"]].extend(summary["normal_speeds"].get(tid, []))
    truth = {v["id"]: v["speed_kmh"] for v in gt["vehicles"]}
    errors = [abs(float(np.median(sp)) - truth[i]) for i, sp in per_gt.items() if sp]
    return {"gt_vehicles": len(truth), "tracked": len(claimed),
            "withheld": sum(1 for i in claimed if not per_gt[i]),
            "never_tracked": len(truth) - len(claimed),
            "mae_kmh": round(float(np.mean(errors)), 1) if errors else None}


def count_alerts(csv_path: str) -> dict:
    out = defaultdict(int)
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["event"] in ("MEASURE", "STATUS_CHANGE"):
                out[r["status"]] += 1
    return dict(out)


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def cmd_physics(args):
    cfg = build_config(args, None)
    g = CurveGeometry(**cfg["curve"])
    print(f"Curve: R={g.radius_m} m, e={g.superelevation}, grade={g.grade_pct}%, "
          f"sight={g.sight_distance_m} m\n")
    print(f"{'weather':<11}{'f_lat':>7}{'t_r(s)':>8}{'sight(m)':>10}"
          f"{'V_curve':>9}{'V_sight':>9}{'V_safe':>8}{'advise':>8}  limiting")
    for r in safe_speed_table(g):
        print(f"{r.weather:<11}{r.f_lat:>7.3f}{r.reaction_time_s:>8.2f}"
              f"{r.effective_sight_m:>10.0f}{r.v_curve_kmh:>9.1f}"
              f"{r.v_sight_kmh:>9.1f}{r.v_safe_kmh:>8.1f}{r.advised_kmh:>8.0f}"
              f"  {r.limiting_factor}")
        for n in r.notes:
            print(f"{'':<11}! {n}")


def _report(summary, cfg):
    ev = evaluate(summary, cfg)
    print(f"[{summary['tag']}] frames={summary['frames']} "
          f"degraded={summary['degraded_frames']} weather={summary['weather_used']}")
    print(f"   V_safe(km/h)={summary['safe_kmh']}  alerts={count_alerts(summary['csv'])}")
    if ev:
        print(f"   ground-truth check: {ev}")
    print(f"   audit log : {summary['csv']}")
    if summary["hud_video"]:
        print(f"   HUD video : {summary['hud_video']}")
    return ev


def cmd_run(args):
    video = Path(args.video)
    cfg = build_config(args, video)
    s = run_pipeline(video, cfg, Path(args.out_dir), show=args.show,
                     save_video=not args.no_video,
                     auto_weather=not args.no_auto_weather,
                     max_frames=args.max_frames, start_s=args.start_s,
                     end_s=args.end_s)
    _report(s, cfg)


def cmd_demo(args):
    clip = gen.generate(args.scenario, Path(args.out_dir) / "clips")
    args.config = None
    cfg = build_config(args, clip)
    if args.weather is None:
        cfg["weather"] = cfg.get("weather", "dry")
    s = run_pipeline(clip, cfg, Path(args.out_dir), show=args.show,
                     save_video=not args.no_video,
                     auto_weather=not args.no_auto_weather)
    _report(s, cfg)


def cmd_sweep(args):
    rows = []
    for name in gen.SCENARIOS:
        clip = gen.generate(name, Path(args.out_dir) / "clips")
        a = argparse.Namespace(config=None, weather=None, radius=None,
                               superelevation=None, grade=None, sight=None)
        cfg = build_config(a, clip)
        s = run_pipeline(clip, cfg, Path(args.out_dir), save_video=not args.no_video,
                         auto_weather=not args.no_auto_weather)
        ev = evaluate(s, cfg)
        al = count_alerts(s["csv"])
        rows.append({
            "scenario": name, "weather_used": "+".join(s["weather_used"]),
            "v_safe_kmh": "/".join(f"{v:.0f}" for v in s["safe_kmh"].values()),
            "degraded_%": round(100 * s["degraded_frames"] / max(s["frames"], 1)),
            "tracked": f"{ev.get('tracked', 0)}/{ev.get('gt_vehicles', 0)}",
            "withheld": ev.get("withheld", 0), "mae_kmh": ev.get("mae_kmh"),
            "warn": al.get("WARNING", 0), "danger": al.get("DANGER", 0)})
    cols = list(rows[0])
    print("  ".join(f"{c:>13}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>13}" for c in cols))
    out = Path(args.out_dir) / "sweep_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsummary written to {out}")



# base weather reported by an (assumed) weather feed for each degraded variant
VARIANT_BASE_WEATHER = {"clear": "dry", "rain": "wet", "heavy_rain": "heavy_rain",
                        "fog": "dry", "fog_onset": "dry", "night": "dry", "glare": "dry"}
STATUS_ORDER = ["SAFE", "CAUTION", "WARNING", "DANGER"]


def vehicle_outcomes(csv_path: str) -> dict:
    """Worst alert level reached by each tracked vehicle, plus seconds spent in degraded mode."""
    worst: dict = {}
    deg_rows = 0
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["event"] == "DEGRADED_ADVISORY":
                deg_rows += 1
            if r["track_id"] and r["status"] in STATUS_ORDER:
                cur = worst.get(r["track_id"])
                if cur is None or STATUS_ORDER.index(r["status"]) > STATUS_ORDER.index(cur):
                    worst[r["track_id"]] = r["status"]
    out = {s: 0 for s in STATUS_ORDER}
    for s in worst.values():
        out[s] += 1
    out["advisory_logs"] = deg_rows
    return out


def cmd_weather_sweep(args):
    """Degrade one REAL clip into several weather variants and run SafeArc on each."""
    import degrade_clip as dg
    src = Path(args.video)
    a = argparse.Namespace(config=args.config, weather=None, radius=args.radius,
                           superelevation=args.superelevation, grade=args.grade,
                           sight=args.sight, ground_point=None)
    base_cfg = build_config(a, src)
    out = Path(args.out_dir)
    rows = []
    for cond in dg.CONDITIONS:
        clip = dg.degrade_video(src, out / "variants" / f"{src.stem}_{cond}.mp4", cond)
        cfg = json.loads(json.dumps(base_cfg))
        cfg["weather"] = VARIANT_BASE_WEATHER[cond]
        s = run_pipeline(clip, cfg, out, save_video=not args.no_video,
                         auto_weather=not args.no_auto_weather, tag=f"{src.stem}_{cond}")
        vo = vehicle_outcomes(s["csv"])
        rows.append({"condition": cond, "weather_used": "+".join(s["weather_used"]),
                     "v_safe_kmh": "/".join(f"{v:.0f}" for v in s["safe_kmh"].values()),
                     "degraded_%": round(100 * s["degraded_frames"] / max(s["frames"], 1)),
                     **{k: vo[k] for k in STATUS_ORDER}, "advisory_logs": vo["advisory_logs"]})
    cols = list(rows[0])
    print("vehicles by worst alert level (SAFE..DANGER); advisory_logs = degraded-mode advisories")
    print("  ".join(f"{c:>13}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>13}" for c in cols))
    path = out / "weather_sweep_summary.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsummary written to {path}")


def make_parser():
    p = argparse.ArgumentParser(description="SafeArc - dynamic safe-speed advisory",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def curve_args(sp):
        sp.add_argument("--radius", type=float, help="curve radius (m)")
        sp.add_argument("--superelevation", type=float, help="e as fraction, 0.06 = 6%%")
        sp.add_argument("--grade", type=float, help="longitudinal grade %% (+ uphill)")
        sp.add_argument("--sight", type=float, help="available sight distance (m)")
        sp.add_argument("--weather", choices=sorted(WEATHER_PRESETS),
                        help="base weather condition (default from config / dry)")

    def run_args(sp):
        sp.add_argument("--out-dir", default="output")
        sp.add_argument("--show", action="store_true", help="live HUD window")
        sp.add_argument("--no-video", action="store_true", help="skip HUD video")
        sp.add_argument("--no-auto-weather", action="store_true",
                        help="do not escalate weather from vision label")

    sp = sub.add_parser("physics", help="V_safe table across weather presets")
    curve_args(sp)
    sp.add_argument("--config")
    sp.set_defaults(fn=cmd_physics)

    sp = sub.add_parser("run", help="process a video file")
    sp.add_argument("--video", required=True)
    sp.add_argument("--config", help="JSON with zone/curve/weather (else <video>.json)")
    sp.add_argument("--max-frames", type=int)
    sp.add_argument("--start-s", type=float, default=0.0,
                    help="start time (s); use to skip parts where the camera moves")
    sp.add_argument("--end-s", type=float, help="end time (s)")
    sp.add_argument("--ground-point", choices=("centroid", "bottom"),
                    help="point tracked on each vehicle; 'bottom' suits elevated cameras")
    curve_args(sp)
    run_args(sp)
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("demo", help="generate + run one synthetic scenario")
    sp.add_argument("--scenario", default="clear_day", choices=list(gen.SCENARIOS))
    curve_args(sp)
    run_args(sp)
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("sweep", help="run all scenarios and tabulate results")
    run_args(sp)
    sp.set_defaults(fn=cmd_sweep)

    sp = sub.add_parser("weather-sweep",
                        help="degrade a REAL clip into rain/fog/night/... variants and run all")
    sp.add_argument("--video", required=True)
    sp.add_argument("--config", help="JSON with zone/curve (else <video>.json)")
    sp.add_argument("--radius", type=float)
    sp.add_argument("--superelevation", type=float)
    sp.add_argument("--grade", type=float)
    sp.add_argument("--sight", type=float)
    run_args(sp)
    sp.set_defaults(fn=cmd_weather_sweep)

    return p


if __name__ == "__main__":
    args = make_parser().parse_args()
    args.fn(args)
