# SafeArc

**Software-only dynamic safe-speed advisory and curve monitoring for rural roads and highways.**
Road Safety Hackathon 2027 · Theme 1: *Safer Speeds on Rural Roads and Highways*

SafeArc pairs highway geometric physics (IRC-style curve equilibrium and stopping sight
distance) with computer vision on **existing** CCTV or dashcam video. No new roadside
sensors, no radar, no vehicle-exclusive hardware: a camera feed, a calibrated road zone and a
computer are enough.

```
video / CCTV ──► vision_tracker.py ──► speed per vehicle ─┐
     │             (MOG2 + homography)                    ├─► alert_engine.py ─► HUD + CSV audit log
     └──────────► visibility / confidence ────────────────┤        ▲
                                                          │        │ degraded? withhold speeds,
 curve geometry + weather ─► irc_physics.py ─► V_safe ────┘        │ show geometry-only advisory
```

![SafeArc data flow](docs/architecture.png)

A 3-page technical brief (results, limits, pilot plan, criteria alignment) is in `docs/SafeArc_technical_brief.pdf`.

## The problem

Figures below are 2024 data as stated in the Road Safety Innovation Challenge 2027 brief (verify
against the primary source, MoRTH *Road Accidents in India*, before quoting elsewhere):

- Rural areas accounted for **70.8 %** of road deaths.
- Over-speeding was linked to about **70 %** of crashes.
- National Highways carried **36.6 %** of deaths on about **31 %** of accidents.

Horizontal curves are where speed matters most: the speed a driver can hold depends on radius,
superelevation, friction and how far they can see, and the last two change with weather and light.
A fixed signboard cannot change with them. Example for the demo curve (R = 120 m, e = 6 %,
-3 % grade): the dry-road safe speed is 57 km/h, the wet-road safe speed is 48 km/h, and fog
(60 m visibility) lowers it to 41 km/h. A vehicle at 80 km/h is about 67 % above the wet-road safe
speed, but a fixed sign set for dry conditions would not distinguish the two cases.

SafeArc targets this gap with advisories and an audit trail. It does **not** claim a measured crash
reduction: no field trial has been run, and the benefit argued here comes from the physics, not from
crash statistics.

## Why it is different

| | Static metal signboard | Car-only ADAS traffic-sign recognition | **SafeArc** |
|---|---|---|---|
| Speed shown | Fixed number, same in rain, fog, dry | Reads that same fixed sign | **Recomputed from geometry + current conditions** |
| Knows actual approach speed | No | Only its own car's | **Yes, for every vehicle in the zone** |
| Works for vehicles without ADAS | Yes (passive) | No | **Yes: output is roadside/HUD, not in-car** |
| Hardware cost | Sign + post | Per-vehicle camera/ECU | **Reuses existing cameras** |
| Fails safe when blind | n/a | Silent / no sign read | **Explicit degraded mode with geometry advisory** |
| Audit trail | None | None | **CSV log of every status/mode change** |

A signboard says "40" on every day. SafeArc says 57 km/h in dry daylight, 48 in rain and 41 in
fog *for the same curve*, because friction, reaction time and usable sight distance change.

## Pilot plan (proposed, not yet executed)

1. **Site:** one curve with an existing camera that already sees the approach (a highway CCTV
   or a mounted dashcam-class camera) and a documented crash or near-miss history.
2. **Survey (1 day):** measure the calibration rectangle, and take radius, superelevation, grade and
   sight distance from as-built drawings or a quick survey. Record the camera height and angle.
3. **Shadow mode (2-4 weeks):** run SafeArc with no public alerts. Collect the audit CSV, and spot
   check 50-100 vehicles against a hand-held radar gun or a second timed measurement to get real
   speed error per condition.
4. **Tune and decide:** set visibility thresholds per camera from the shadow-mode logs. Proceed only
   if speed error and false-alarm rate meet targets agreed with the road owner beforehand.
5. **Advisory stage:** drive an existing variable-message sign or driver app with the advisory,
   with the road authority's approval, and compare approach speeds before and after.
6. **Approvals needed:** the road-owning agency (for camera data use and any signage), and a
   privacy review, since only vehicle speeds, not plates or faces, are stored in the audit log.

## Cost and scalability

- **Hardware:** none new. Existing cameras plus one ordinary computer or edge box per site, since
  the pipeline runs on CPU with OpenCV.
- **Software:** open-source stack (Python, OpenCV, NumPy).
- **Per additional curve:** one calibration file (zone corners and size, curve geometry). No
  retraining and no sensor installation, so adding a site is a survey plus a config.
- **Costs not yet quantified:** engineering time, camera access or network arrangements, and
  maintenance such as recalibration after a camera moves.

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt                      # opencv-python, numpy
python test_safearc.py                               # 8 sanity tests (~15 s)
```
Python 3.9+. Tested with Python 3.12, OpenCV 5.0, NumPy 2.5.

## Quick start

```bash
# 1. Physics only: V_safe across all weather presets
python main.py physics --radius 120 --superelevation 0.06 --grade -3 --sight 120

# 2. One synthetic scenario end to end (clear_day, rain, fog_onset, fog, night_glare)
python main.py demo --scenario fog_onset            # add --show for a live window

# 3. Every scenario + scored summary table
python main.py sweep

# 4. Your own footage
python main.py run --video my_clip.mp4 --config site_config.example.json --weather wet
```
Outputs go to `output/` (change with `--out-dir`): `<tag>_audit.csv`, `<tag>_hud.mp4`.
Generate clips alone with `python generate_demo_clip.py --scenario all --out-dir demo_clips`.

### Reference results (synthetic clips, `python main.py sweep`)

| scenario | physics weather used | V_safe (km/h) | vision degraded | vehicles tracked | speeds withheld | speed MAE (km/h) |
|---|---|---|---|---|---|---|
| clear_day | dry | 57 | 0 % | 6/6 | 0 | 0.3 |
| rain | wet | 48 | 0 % | 6/6 | 0 | 0.5 |
| fog_onset | dry→fog (auto) | 57 → 41 | 57 % | 5/6 | 2 | 0.3 (before fog) |
| fog | fog | 41 | 99 % | 6/6 | 6 | n/a, withheld by design |
| night_glare | night | 56 | 99 % | 6/6 | 6 | n/a, withheld by design |

These are **synthetic** clips with exact ground truth. They show the logic works; they are not a
field accuracy claim. See Limitations.

## Modules

### `irc_physics.py` : condition-aware V_safe
For a `CurveGeometry(radius_m, superelevation, grade_pct, sight_distance_m)` and a weather preset:

- **Curve equilibrium:** `V_curve = sqrt(127 · R · (e + f_lat))` (km/h)
- **Stopping sight distance:** `SSD = 0.278·V·t_r + V² / (254·(f_long + G/100))`
- `V_sight` = highest V whose SSD fits in the available sight distance (bisection), where
  available sight = `min(geometric sight distance, weather visibility range)`.
- `V_safe = min(V_curve, V_sight)`; the result reports which factor limits it, plus an advisory
  value rounded down to 5 km/h (never below 10).
- Baselines: `f_lat = 0.15`, `f_long = 0.375`, `t_r = 2.5 s`. Weather presets (`dry, wet, rain,
  heavy_rain, fog, dense_fog, night, ice`) scale friction, add reaction time and cap visibility.
- Flags: superelevation above 7 % (plain terrain) and `e > f_lat` (slide-down risk on ice).

### `vision_tracker.py` : speed + visibility
- `RoadZone`: 4 image corners ↔ real road rectangle (width × length in metres) → homography.
- `SpeedTracker`: MOG2 background subtraction inside the zone, morphology, contour centroids,
  greedy constant-velocity tracking in road-plane metres, speed from a linear fit of along-road
  distance vs time over ~15 samples. Detections touching the zone edge are not used for speed
  (partial blobs bias centroids). Global illumination jumps are rejected.
- `VisibilityAnalyzer`: brightness, contrast (std), sharpness (Laplacian variance, resolution
  normalised) and saturated-pixel glare fraction inside the zone → smoothed **vision confidence
  0-1** and a label `CLEAR | HAZE | DARK | GLARE | BLUR`.

### `alert_engine.py` : alerts, fallback, audit
- **Normal mode:** `ratio = measured / V_safe` → `SAFE (<0.9)`, `CAUTION (0.9-1.0)`,
  `WARNING (1.0-1.2)`, `DANGER (≥1.2)`. Tracks without enough reliable samples are `UNASSESSED`.
- **Degraded-vision fallback:** if confidence stays below **0.40** for 5 frames, SafeArc enters
  `DEGRADED`: measured speeds are **withheld** (HUD shows "speed withheld", CSV records
  `WITHHELD`, no number is ever emitted) and the HUD shows the geometry-only advisory
  ("CURVE AHEAD: advised max 40 km/h [fog, limited by sight distance]"). It returns to normal
  only after confidence stays above **0.50** for 15 frames (hysteresis, so it does not flicker).
- **Auto weather:** the vision label can only *escalate* the configured base weather (HAZE→fog,
  DARK/GLARE→night, BLUR→rain), held for 3 s. It cannot tell rain from fog reliably, so it errs
  toward the more conservative speed. Disable with `--no-auto-weather` if you have a trusted
  weather feed.
- **CSV audit log** columns: `timestamp_s, frame, event, mode, track_id, measured_kmh, safe_kmh,
  advised_kmh, ratio, status, vision_conf, visibility, weather, limiting_factor, message`.
  Events: `STATUS_CHANGE`, `MEASURE` (every 0.5 s per track), `MODE_CHANGE`, `DEGRADED_ADVISORY`.
- `draw_hud()`: status banner, advisory text, per-vehicle boxes coloured by status, vision bar.

### `main.py`, `generate_demo_clip.py`
`main.py` sub-commands: `physics`, `run`, `demo`, `sweep`. The generator renders vehicles of known
speed through a perspective camera and applies rain, fog, fog onset and night glare, writing a JSON
sidecar with calibration, curve geometry and ground truth. `run` picks up `<video>.json`
automatically, or use `--config`.

## Testing on real footage (edited, clearly labelled)

`real_clip_weather.py` takes one real static-camera clip and makes weather variants (rain, heavy
rain, fog onset, night) and speed-edited variants. It re-times the footage in segments by known
factors, which changes every vehicle's true speed by that factor, and degrades the image. It never
draws vehicles or results; statuses and modes come only from running the normal pipeline.
`report_real_weather.py` then runs every variant and reports logged statuses, degraded-mode share and a
scale-free proportionality check (measured speed vs the applied factor).

```bash
python real_clip_weather.py --video highway_clip.avi --config highway_clip.json --out-dir demo_real/clips
python report_real_weather.py --clips-dir demo_real/clips --out-dir demo_real/results \
    --reference-video highway_clip.avi --reference-config highway_clip.json
```
A lighter option, `python main.py weather-sweep --video clip.avi --config site.json`, only degrades the
image (rain, heavy rain, fog, fog onset, night, glare) without changing speeds, so most vehicles stay SAFE.

Edited clips carry an on-screen "DEMO: re-timed speeds + simulated weather" label. Their km/h are
not real-world speeds, and the metre scale of the sample clip was estimated from camera geometry,
not surveyed. What the check supports: the measurement chain scales with speed (within about 7 % on
segments with several vehicles in our run, small samples) and the fallback triggers when vision
degrades. It does not support a real-world accuracy claim.

## Calibration (required)

SafeArc refuses to run without a calibrated zone, and a zone is tied to the pixel size of the
video it was marked on. **The example config fits only the 640x480 demo clips; for any other video
mark your own zone** with the helper:

```bash
python calibrate_zone.py --video my_clip.mp4 --width-m 7 --length-m 40 --out my_site.json
# click: 1 near-left, 2 near-right, 3 far-right, 4 far-left   (u = undo, Enter = save)
# no display? pass the points yourself:
python calibrate_zone.py --video my_clip.mp4 --width-m 7 --length-m 40 --out my_site.json \
    --points 210,690 830,690 640,300 470,300
python main.py run --video my_clip.mp4 --config my_site.json
```
It writes the config plus `my_site_preview.png` so you can check the polygon, and `main.py run`
warns if the zone is outside the frame or covers under 3 % of it. Manual steps, for each camera:
1. Pick four points on the road surface forming a rectangle on the ground (lane edges × two
   cross-lines), in order **near-left, near-right, far-right, far-left**.
2. Measure the real **width** and **length** (tape, surveyed chainage, or known marking spacing).
3. Put them in a config (see `site_config.example.json`). Set the curve's radius, superelevation,
   grade and sight distance from as-built drawings or a survey.
4. `approach_sign`: `-1` if vehicles of interest move toward the camera (decreasing distance).

## Limitations (please read)

- **Dense fog:** contrast and sharpness collapse, so vision cannot see vehicles. SafeArc detects
  this and falls back to the geometry advisory; it does *not* measure speed in fog.
- **Night glare:** headlight bloom saturates pixels and distorts blob centroids; unlit vehicles are
  invisible to background subtraction. Night clips here usually trip degraded mode by design.
  Real night use needs lit scenes or IR-capable cameras (still existing hardware, but not tested).
- **Uncalibrated or wrong zones:** a wrong width/length scales every speed by the same error.
  A 10 % error in measured zone length gives a 10 % speed error. A camera that is moved, zoomed or
  bumped needs recalibration; there is no automatic drift detection.
- **Threshold sensitivity:** visibility thresholds (contrast, sharpness, brightness, glare), the
  degrade enter/exit levels and the 0.9/1.0/1.2 alert ratios are scene-dependent and were tuned on
  synthetic data. Real cameras (compression, auto-exposure, texture-poor asphalt) need per-site
  tuning; the config JSON exposes them. Sharpness in particular depends on road texture.
- **Planar-motion assumption:** the homography treats centroids as lying on the road plane. Tall
  vehicles, camera heights and steep camera angles add error; for elevated cameras use `--ground-point bottom`
  (tracks the bottom-centre of the blob) and expect residual error from shadows.
- **Tracking:** MOG2 plus greedy matching merges close/overlapping vehicles and can fragment one
  vehicle into two tracks (seen in the rain clip). No classification of vehicle type.
- **Physics constants are planning values.** Weather friction multipliers and reaction-time
  increments are assumptions, not measured data, and the point-mass model ignores vehicle height,
  load, tyres and combined braking-in-curve. Verify against current IRC editions (IRC:38, IRC:66,
  IRC:73) and local pavement data before relying on any number.
- **Validation:** only synthetic clips with ground truth have been run. No field data, no
  comparison to radar/LiDAR, no human-factors testing of advisories.
- **Not a certified safety system.** It is an advisory and audit prototype. It does not
  enforce limits and should not replace engineered signage, delineation or speed management.

## Ideas for next steps
Auto-calibration from lane markings, weather feed or road-friction data in place of presets,
a vehicle detector (YOLO-class) for denser traffic, variable-message-sign output and drift
detection for camera movement.

## Files
`irc_physics.py` · `vision_tracker.py` · `alert_engine.py` · `main.py` · `generate_demo_clip.py` ·
`calibrate_zone.py` · `real_clip_weather.py` · `report_real_weather.py` · `test_safearc.py` · `site_config.example.json` · `requirements.txt` · `docs/` · `sample_output/`

## Data note
The repository does not bundle any third-party video. `sample_output/real_footage_edited/` holds
logs and one HUD frame from a run on an edited real clip; to reproduce it, supply your own
static-camera clip and follow "Testing on real footage". Add a licence of your choice before publishing.
