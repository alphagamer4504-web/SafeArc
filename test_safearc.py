"""Sanity tests. Run:  python test_safearc.py   (pytest also works)."""
import tempfile
from pathlib import Path

from alert_engine import AlertConfig, Status, classify
from irc_physics import CurveGeometry, compute_safe_speed, equilibrium_speed_kmh
from vision_tracker import RoadZone

def _expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


G = CurveGeometry(radius_m=120, superelevation=0.06, grade_pct=-3, sight_distance_m=120)


def test_equilibrium_formula():
    assert abs(equilibrium_speed_kmh(120, 0.06, 0.15) - 56.6) < 0.1


def test_weather_lowers_safe_speed():
    dry = compute_safe_speed(G, "dry").v_safe_kmh
    assert compute_safe_speed(G, "wet").v_safe_kmh < dry
    assert compute_safe_speed(G, "ice").v_safe_kmh < compute_safe_speed(G, "wet").v_safe_kmh


def test_fog_is_sight_limited():
    r = compute_safe_speed(G, "dense_fog")
    assert r.limiting_factor == "sight_distance"
    assert r.ssd_at_safe_m <= 30.5


def test_downgrade_reduces_sight_limit():
    flat = CurveGeometry(120, 0.06, 0.0, 60)
    down = CurveGeometry(120, 0.06, -6.0, 60)
    assert compute_safe_speed(down).v_sight_kmh < compute_safe_speed(flat).v_sight_kmh


def test_invalid_geometry_rejected():
    _expect_value_error(lambda: CurveGeometry(radius_m=-5))


def test_classification_bands():
    c = AlertConfig()
    assert classify(0.5, c) is Status.SAFE
    assert classify(0.95, c) is Status.CAUTION
    assert classify(1.1, c) is Status.WARNING
    assert classify(1.3, c) is Status.DANGER


def test_uncalibrated_zone_rejected():
    _expect_value_error(lambda: RoadZone([[0, 0], [10, 0], [10, 10], [0, 10]],
                                         width_m=0, length_m=50))


def test_end_to_end_clear_day():
    import generate_demo_clip as gen
    from main import build_config, evaluate, run_pipeline
    import argparse
    with tempfile.TemporaryDirectory() as d:
        clip = gen.generate("clear_day", Path(d), duration=14)
        a = argparse.Namespace(config=None, weather=None, radius=None,
                               superelevation=None, grade=None, sight=None)
        cfg = build_config(a, clip)
        s = run_pipeline(clip, cfg, Path(d), save_video=False)
        ev = evaluate(s, cfg)
        assert s["degraded_frames"] == 0
        assert ev["mae_kmh"] is not None and ev["mae_kmh"] < 3.0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print(f"PASS {n}")
    print(f"{len(tests)} tests passed")
