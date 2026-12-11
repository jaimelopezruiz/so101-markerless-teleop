# Hand-probe protocol v2: one-session runbook for the D8.8 measurements

Written 2026-12-11. Measurement only: nothing here drives the robot or fixes a mapping. The measurements are those Jaime chose in `agent-tickets/decisions.md` D8.8: (1) all 21 image and 21 world landmarks per frame, (2) checkerboard intrinsics plus ruler palm length and width, (3) tilt captures with independently measured angles, (4, trimmed) pinch transitions and partial pinches, (6) moving captures. Why each one matters: `docs/research/t7-hand-teleop-decisions.md` section 6. The v1 protocol (`docs/hand-probe-protocol.md`) still holds for prerequisites, keys and angle definitions; this file only adds what v2 needs, in the order to run it.

Estimated time: about 75 to 90 minutes (my estimate).

## 0. What changed in the tools

- `perception/hand_probe.py` writes probe schema 2: the 22 old columns first and unchanged, then `wall_time_unix_s`, `session`, `camera_index`, `cam_autofocus_get`, `cam_focus_get`, `hand_idx`, `n_hands`, `probe_schema` (= 2), then `img00_x_px` ... `img20_z_rel` and `world00_x_m` ... `world20_z_m`. The handedness score is the existing `score` column. `width`, `height` are the capture resolution of each row. Frames with no hand write no row, so gaps in `frame_idx` are dropouts.
- New probe options: `--session TAG`, `--record-duration S` (length of an `r` recording; `--duration` still sets the `l` window), and the focus options shared with the calibration tool (`--backend`, `--autofocus-off`, `--focus`, `--settings`).
- New `perception/camera_calib.py`: `board` (printable PDF), `live` (interactive checkerboard capture and calibration), `images` (re-run from saved views), `palm` (ruler palm measurements to JSON).
- Label grammar for parseable labels: section 9, parser `perception.hand_probe.parse_capture_label`.

## 1. What you need physically

- Printed checkerboard: 9 x 6 inner corners (10 x 7 squares), 22 mm squares, A4 landscape, printed at 100 % ("actual size", no fit-to-page). Make it with `python -m perception.camera_calib board` (section 3). Glue or tape it flat to stiff card or a clipboard; a curled sheet biases the calibration.
- Ruler in mm (a 30 cm steel rule is best) for the printed squares, the palm and the pinch gaps.
- The tape measure along the camera axis from the lens front, marks at 30, 40, 50, 60, 75 cm (as in v1).
- A phone inclinometer app that shows tilt in degrees (any spirit-level or clinometer app). Check it once against a door frame or the desk edge: it should read vertical and horizontal where you expect.
- A washable pen (marks the palm landmarks for the ruler).
- Optional, for roll method R2 only (section 6.3): a printed 360 degree protractor sheet.

## 2. Setup (D8.2)

1. Webcam on top of the monitor, facing you, OpenCV camera index 2, unflipped (the probe never mirrors frames). Do not move the camera for the rest of the session; if it moves, redo section 3.
2. Lighting as in v1: even front light, plain background.
3. Resolution: 640 x 480, the resolution of every capture so far. `perception/perception_thread.py` opens `cv2.VideoCapture(index)` and sets no resolution, so teleop gets the driver default, likely 640 x 480 but UNVERIFIED. Pass `--width 640 --height 480` to every command so calibration and captures match; the tools print the resolution the camera actually delivers.
4. Session folder. In PowerShell from the repo root, after `.venv\Scripts\activate`:

   ```powershell
   $S = "session_$(Get-Date -Format yyyyMMdd)"
   $D = "docs/media/hand_probe/$S"
   ```

   Every command below writes under `$D`: `$D/calib/`, `$D/captures/`, `$D/fit/`. Keep v2 captures out of `docs/media/hand_probe/captures/`: the T7 analysis scripts read that folder, and `experiments/t7_analysis/probe_io.py` adds 180 deg to every roll value it loads, which is right only for the 2026-12-07 files.
5. Camera tilt. Hold the phone flat against the front face of the webcam (if the face is not flat, against the monitor screen, if the webcam sits parallel to it; whether the face is parallel to the sensor is UNVERIFIED) and note the tilt from vertical, positive when the camera looks down. It goes into `session_notes.json` (item 6).
6. Session notes. Create `$D/session_notes.json` by hand and fill it as you go:

   ```json
   {
     "date": "YYYY-MM-DD",
     "camera": "Logitech webcam, OpenCV index 2, monitor top, unflipped",
     "resolution": [640, 480],
     "camera_tilt_deg_from_vertical_positive_down": null,
     "focus": "autofocus on / off (how), focus value if set",
     "inclinometer_app": "",
     "pitch_reference_reading_deg": null,
     "roll_reference_reading_deg": null,
     "pinch_posture": "how the other three fingers were held",
     "lighting": "",
     "notes": ""
   }
   ```

7. Focus. Autofocus changes the effective focal length, so the calibration only applies to captures taken with the same focus. Try, in this order, and keep whichever works for both tools:
   - `--autofocus-off` (asks the driver for `CAP_PROP_AUTOFOCUS = 0`); optionally `--focus N`.
   - `--backend dshow --settings`: opens the driver dialog (OpenCV documents `CAP_PROP_SETTINGS` as DirectShow only), where an autofocus tick box may exist. With `--backend dshow` the camera index or default mode can differ from the default backend (UNVERIFIED); check the printed resolution.
   - If neither holds, leave autofocus on and say so in `session_notes.json`. OpenCV's `set` returning true does not prove the value was accepted, so the tools print and store `get` readbacks (`cam_autofocus_get`, `cam_focus_get` in every CSV row, `camera` in the calibration JSON). Whether this webcam honours them is UNVERIFIED.

   Whatever you choose, pass the same focus flags to `camera_calib live` and to every `hand_probe` run below (shown as `<FOCUS>`).

## 3. Calibration (measurement 2a)

Method: the OpenCV Python calibration tutorial (https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html): `findChessboardCorners`, `cornerSubPix` (window 11, criteria 30 iterations or 0.001), `calibrateCamera` with no flags; the tutorial asks for at least 10 views. Details and the one deviation (smaller sub-pixel window for small squares) are in the docstring of `perception/camera_calib.py`.

1. Print the board:

   ```powershell
   python -m perception.camera_calib board --out $D/calib/checkerboard_9x6_22mm.pdf
   ```

   Print at 100 %. Measure across all 10 squares of the long side with the ruler and divide by 10: that is `<SQ>` (for example 22.0). Use the measured value, not 22.

2. Capture and calibrate:

   ```powershell
   python -m perception.camera_calib live --camera 2 --width 640 --height 480 --square-mm <SQ> --out $D/calib <FOCUS>
   ```

   Keys: `space` or `a` accepts the current view (only when the overlay shows the whole board found), `u` drops the last view, `c` calibrates and writes `$D/calib/camera_calib_640x480_<stamp>.json`, `q` quits. Earlier views stay on screen as blue dots so you can see coverage.

   Views: 15 to 20, the board held still when you accept (motion blur moves corners). Vary distance over the hand range (about 30 to 75 cm), tilt the board up to about 45 deg in both directions, and place it so that, over all views, the corners of the image are covered, not only the centre. Keep the whole board and its white border in the frame.

3. Read the printout: RMS re-projection error (calibrateCamera's return value), the tutorial's mean error, fx, fy, cx, cy, distortion, and the RMS per view. A view whose RMS is far above the others is suspect: note its index, move its PNG out of `$D/calib/views_<stamp>/`, and recalibrate offline:

   ```powershell
   python -m perception.camera_calib images $D/calib/views_<stamp> --square-mm <SQ>
   ```

   On synthetic views (`perception/test_hand_probe.py`) k3 came out unstable (+0.22 on undistorted images, -0.43 in a second set) while fx, fy, cx, cy were within 0.3 %; read k3 with care.

## 4. Palm length and width with a ruler (measurement 2b)

Definitions (from D8.8): palm length = wrist crease to middle-finger MCP joint (the counterpart of MediaPipe landmarks 0 to 9, the probe's `palm_len_px`); palm width = index MCP joint to pinky MCP joint (landmarks 5 to 17, `palm_wid_px`). Exactly where MediaPipe puts landmarks 0, 5, 9 and 17 on the skin is not documented in anything opened for this project (UNVERIFIED), so record what you did in `--note`.

1. Right hand, palm up on the desk, fingers straight and together.
2. Mark with the pen: the wrist crease point in line with the middle finger (if you see more than one crease, use the one nearest the palm and say so in the note); the middle, index and pinky MCP joints (bend the finger slightly to feel each joint, mark its centre line).
3. Measure each distance three times, lifting the ruler between readings.
4. Save:

   ```powershell
   python -m perception.camera_calib palm --length-mm 96 95 96 --width-mm 80 81 80 --note "palm side, nearest crease, MCP by palpation" --out $D
   ```

   (Replace the numbers with yours.) Writes `$D/palm_Right_<stamp>.json` with the readings and their means.

## 5. Flat distance captures with schema 2 (measurement 1; added so the depth fit in section 8 has data)

Same as v1 section 3, with the new logger, so the session has all 21 landmarks at known depths (needed for the width correction and PnP tests, and for comparing calibrated f times palm length with the fit's `a`).

Start the probe once for sections 5 to 7:

```powershell
python -m perception.hand_probe --camera 2 --width 640 --height 480 --out $D/captures --session $S --duration 2.0 --record-duration 5.0 <FOCUS>
```

At 30, 40, 50, 60, 75 cm: palm flat facing the camera, fingers together and up, palm at the tape mark; hold 2 to 3 s, press `l`, type the distance (`30`, `40`, ...). Three captures per distance, re-placing the hand each time. A bare number is the only label the depth fit reads as a distance.

## 6. Tilt captures with an inclinometer (measurement 3)

Fixed depth: base of the palm (wrist crease) over the 50 cm mark, wrist near the image centre; tilt about the wrist. Each pose: tilt until the phone reads close to the target, hold still, press `l` (2 s), then read the phone once more and type the label with the reading you saw (section 9). Two captures per pose, re-placing the hand in between, so the analysis gets within-capture and between-capture spread (decisions.md, 2026-12-11).

Sign conventions (the probe's, `docs/hand-probe-protocol.md` section 5): pitch positive = fingertips toward the camera; roll positive = thumb side turned away from the camera (right hand). Write measured angles with the same sign as the target.

### 6.1 Pitch (upright hand)

Phone flat against the back of the hand, long edge along the middle finger (the camera sees the palm, so the phone does not block the view). Keep the finger axis vertical in the image (no sideways lean).

1. Reference: fingers vertical by the phone. Note the phone reading in `session_notes.json` (`pitch_reference_reading_deg`) and capture `tilt_p0_meas0_d50`.
2. Pitch +15, +30, +45: `tilt_p15_meas<reading>_d50`, `tilt_p30_meas<reading>_d50`, `tilt_p45_meas<reading>_d50`, where `<reading>` is the change from the reference reading (for example `tilt_p30_meas31_d50`).
3. Optional: pitch -15 (fingertips away), `tilt_p-15_meas<reading>_d50`.

The phone measures against gravity, the probe against the image plane. If the camera looks down by c deg, a hand at measured pitch p should read about p + c in the probe (my derivation, small angles; `tilt_p0_meas0_d50` shows c plus any MediaPipe offset).

### 6.2 Roll, method R1 (fingers horizontal; default, uses only the inclinometer)

With the fingers up, roll is a turn about a vertical axis, which a gravity inclinometer cannot see (my derivation; this is why R1 changes the pose). In R1 the roll axis is horizontal:

1. Right hand, palm facing the camera, fingers straight and horizontal pointing to your left (image right), thumb at the bottom. Phone flat against the back of the hand, long edge across the palm (vertical in this pose).
2. Reference: palm vertical by the phone; note the reading (`roll_reference_reading_deg`) and capture `tilt_r0_meas0_horiz_d50`.
3. Roll +15, +30, +45, +60, +75: turn the thumb side (bottom edge) away from the camera, so the palm turns toward the floor. Labels `tilt_r30_meas<reading>_horiz_d50` and so on.

Expected reading (my derivation): the probe's roll does not depend on the in-image rotation of the hand, so R1 roll is comparable with upright roll; a camera looking down by c deg adds about c. Whether MediaPipe is equally accurate with the fingers horizontal is UNVERIFIED (question 2 in the agent report).

### 6.3 Roll, method R2 (upright, optional)

Elbow on the desk, forearm vertical, fingers up, palm facing the camera, the protractor sheet flat on the desk under the hand with 0 deg pointing at the camera. Read the palm plane's angle looking down (or from a top-down phone photo). Labels `tilt_r30_meas<reading>_prot_d50`. Expect a few degrees of reading error (my estimate).

### 6.4 Diagonal tilts (upright)

Two poses: pitch +30 with roll +30, and pitch +30 with roll -30 (optionally pitch +45 with roll +30). Hold the pose; read pitch with the phone along the middle finger (`measp`, change from the pitch reference), then turn the phone 90 deg on the back of the hand, long edge across the palm, and read its tilt from horizontal (`measx`, positive when the thumb side is higher). Label `tilt_p30_r30_measp<reading>_measx<reading>_d50`.

Roll follows from sin(measx) = sin(roll) x sin(measp) (my derivation, with the finger axis vertical in the image and a level camera), so it is ill-conditioned at small pitch: keep pitch at 30 deg or more. Example: pitch 30, roll 30 gives measx about 14.5 deg.

## 7. Pinch transitions and partial pinches (measurement 4, trimmed)

Distances 30, 50 and 75 cm (palm at the mark). Hand upright, palm facing the camera, pinching thumb tip to index tip as you would during teleop; keep the other three fingers the same way every time and write how in `session_notes.json`. At each distance:

1. Static references (`l`, 2 s): `pinch_open_d50`, `pinch_closed_d50`.
2. Transitions (`r`, 5 s from the keypress; press `r` with the left hand, then move): open to closed to open, repeated through the window.
   - `pinch_trans_slow_d50`: about 2 s to close and 2 s to open (one cycle).
   - `pinch_trans_med_d50`: about 1 s each way (two cycles).
   - `pinch_trans_fast_d50`: as fast as comfortable (three or more cycles).
   Two of each; add `_rep2` to the second (for example `pinch_trans_fast_d50_rep2`).
3. Partial pinches (`l`, 2 s), only at 50 cm unless time allows: set the thumb-tip to index-tip gap against the ruler, take the ruler away, hold, capture. Gaps 10, 20 and 40 mm: `pinch_partial_gap10_d50`, `pinch_partial_gap20_d50`, `pinch_partial_gap40_d50`.

Need longer than 5 s? Quit (`q`) and restart the probe with a larger `--record-duration`.

## 8. Moving captures (measurement 6)

Restart the probe with an 8 s recording window:

```powershell
python -m perception.hand_probe --camera 2 --width 640 --height 480 --out $D/captures --session $S --duration 2.0 --record-duration 8.0 <FOCUS>
```

Palm flat facing the camera throughout. Every row carries `timestamp_s` and `wall_time_unix_s`, so lag and dropouts (gaps in `frame_idx`) can be analysed later.

1. Depth steps along the tape, wrist over the tape line: press `r`, hold at the start mark about 3 s, move to the end mark, hold about 3 s. One step per capture.
   - `move_depthstep_from40_to60_slow` (move takes about 2 s), `move_depthstep_from40_to60_fast` (about 0.5 s), and the same back: `move_depthstep_from60_to40_slow`, `move_depthstep_from60_to40_fast`.
   - Optional wider steps: `from30_to75` and back.
2. Lateral sweeps at 50 cm: press `r`, sweep the hand left and right across about the middle two thirds of the image, keeping the palm at the 50 cm line: `move_lateral_d50_slow` (one sweep each way), `move_lateral_d50_med`, `move_lateral_d50_fast`.

Two of each (`_rep2` on the second).

## 9. Label grammar

Tokens are separated by `_`; type labels without spaces. A label that is only a number (with optional `cm`) is a flat distance capture; it is the only form `hand_depth_fit.py` and `probe_io.py` treat as a distance. Every other label starts with a word: `tilt`, `pinch`, `move` (and `flat` for any extra flat capture). `perception.hand_probe.parse_capture_label` returns these fields:

| token | field | example |
|---|---|---|
| `d<cm>` | `distance_cm` (tape distance of the wrist or palm) | `d50` |
| `p<deg>` | `pitch_target_deg` | `p30`, `p-15` |
| `r<deg>` | `roll_target_deg` | `r45` |
| `meas<deg>` | measured angle for the one targeted axis (copied to `pitch_meas_deg` or `roll_meas_deg`) | `meas31`, `meas44.5` |
| `measp<deg>`, `measr<deg>` | measured pitch, measured roll (when both are targeted) | `measp29` |
| `measx<deg>` | `across_meas_deg`, across-palm tilt for diagonals (section 6.4) | `measx14` |
| `gap<mm>` | `gap_mm`, partial-pinch gap | `gap20` |
| `from<cm>`, `to<cm>` | depth-step start and end | `from40`, `to60` |
| `slow`, `med`, `fast` | `speed` | |
| `rep<n>` | `rep`, repetition number | `rep2` |
| anything else | `tags` | `trans`, `partial`, `open`, `closed`, `horiz`, `prot`, `depthstep`, `lateral` |

All labels used in this runbook are checked in `perception/test_hand_probe.py` (`V2_PROTOCOL_LABELS`): none parses as a distance. To list a folder's labels:

```powershell
python -c "import csv,glob; from perception.hand_probe import parse_capture_label as p; [print(f, p(next(csv.DictReader(open(f)))['label'])) for f in sorted(glob.glob('$D/captures/*.csv'))]"
```

## 10. Depth fit and checks after the session

1. Offline self-test (no camera):

   ```powershell
   python -m perception.test_hand_probe
   ```

2. The existing inverse-depth fit on the new flat captures (section 5); it skips every non-numeric label:

   ```powershell
   python -m perception.hand_depth_fit $D/captures --handedness Right --out $D/fit
   ```

   Writes `depth_fit.png`, `static_jitter.png`, `depth_fit_summary.{json,csv}` under `$D/fit`. Optional width fit: add `--metric palm_wid_px --out $D/fit_wid`.

3. Regression on the 2026-12-07 captures (should still print k = 5584.36 px*cm, RMSE 2.39 cm); write it under `docs/media/tests/`, not over the committed `docs/media/hand_probe/` outputs:

   ```powershell
   python -m perception.hand_depth_fit docs/media/hand_probe/captures --out docs/media/tests/hand_probe_v2_regression
   ```

4. Commit nothing yet; tell the analysis agent the session folder. Files to expect: `$D/session_notes.json`, `$D/palm_Right_*.json`, `$D/calib/camera_calib_640x480_*.json`, `$D/calib/views_*/view_*.png`, `$D/calib/checkerboard_9x6_22mm.pdf`, `$D/captures/hand_probe_*.csv`, `$D/fit/`.
