# Hand-Landmark Probe and Depth Measurement Protocol

For the D8.8 measurement session (all landmarks, checkerboard calibration, palm ruler, measured tilts, pinch transitions, moving captures), follow `docs/hand-probe-protocol-v2.md`; it builds on this file. Since 2026-12-11 the probe writes probe schema 2 (the columns below plus all 21 image and world landmarks, appended), and `--record-duration` sets the `r` window separately from `--duration`.

Purpose: collect empirical measurements from your own webcam and your own hand before deciding the depth estimator, gesture mapping, filter tuning, and resolution for hand-tracking teleoperation. Nothing in this tooling drives the robot or commits to a mapping.

## 1. Prerequisites (Windows)

Activate the project `.venv` from the repo root (`so101-markerless-teleop`):

```powershell
.venv\Scripts\activate
```

### Download the MediaPipe Hand Landmarker model (not tracked in git)

Place `hand_landmarker.task` in `models/hand_landmarker.task`. Official verified URL (Google MediaPipe Tasks, float16):

```powershell
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" `
  -OutFile "models\hand_landmarker.task"
```

### OpenCV GUI check

As noted in `README.md`, `lerobot` pulls in `opencv-python-headless`, which overwrites the GUI build in `cv2/`. If `cv2.imshow` raises `"The function is not implemented"`, reinstall the GUI wheel:

```powershell
pip install --force-reinstall --no-deps "opencv-contrib-python==4.13.0.92"
```

### Offline self-test (no camera needed)

Verify the geometry helpers and inverse depth fitter before running live:

```powershell
python -m perception.test_hand_probe
```

## 2. Measurement setup

1. **Camera placement and settings.** Fix the webcam so it cannot move between captures. Note the capture resolution shown in the probe banner (try default 640x480 first; optionally repeat at 1280x720 with `--width 1280 --height 720` to measure the resolution vs fps tradeoff). If your webcam driver/app lets you disable autofocus and auto-exposure, lock them: autofocus changes effective focal length and breaks the pinhole inverse law.
2. **Lighting and background.** Use even front lighting (avoid a bright window directly behind your hand) and a relatively plain background.
3. **Tape measure.** Tape or hold a ruler/tape measure along the camera's optical axis starting from the front face of the webcam lens, with clear marks at **30, 40, 50, 60, and 75 cm**.
4. **Hand posture.** Use the hand you plan to teleop with (e.g. Right hand). Hold the palm flat and open facing the camera, fingers together/straight pointing upward (check the live readout: `roll` within about +-5 deg and `pitch` within about +-5 deg). Keep the wrist near the middle of the frame. Do not mirror the camera feed in software: `hand_probe.py` feeds unflipped frames so MediaPipe's `Left`/`Right` labels match your actual hands.

## 3. Running the live probe

From the repo root:

```powershell
python -m perception.hand_probe --camera 0 --duration 2.0 --out docs/media/hand_probe/captures
```

(`--duration 1.0` logs 1 second per keypress; `2.0` or `3.0` gives 60-90 frames per distance for tighter std estimates.)

### Keys (with the OpenCV window focused)

- **`l`**: logs the **last `--duration` seconds** already in the rolling buffer, then prompts in the terminal for a label. Best workflow: hold your hand steady at the mark for 2-3 seconds, tap `l` with your free hand, then relax your hand and type the label in the terminal.
- **`r`**: starts recording the **next `--duration` seconds** live (progress shown on the overlay), then prompts in the terminal for a label.
- **`q`** (or closing the window): exits cleanly.

### Core distance captures

At each distance (**30, 40, 50, 60, 75 cm**):

1. Hold your hand steady at the mark (palm flat facing camera, neutral roll/pitch) for at least `--duration` seconds.
2. Press `l` (or `r`), then type the distance in cm as the label: `30`, `40`, `50`, `60`, `75` (or `30cm`, etc.).
3. Repeat **2 to 3 captures per distance** (re-approaching each time) so you can see repeatability as well as frame-to-frame static jitter.

### Optional diagnostic captures (same folder, skipped automatically by the distance fitter)

- **Foreshortening and angle noise at 50 cm:** hold your hand at 50 cm tilted in pitch (about +30 deg toward camera, label `tilt_p30`) and twisted in roll (about 45 deg and 75 deg toward edge-on, labels `tilt_r45`, `tilt_r75`). Compare `palm_len_px`, `palm_wid_px`, and `roll_std` against the flat 50 cm capture.
- **Pinch separation at 50 cm:** capture open hand (`pinch_open`) and pinched thumb-to-index (`pinch_closed`) to inspect `pinch_norm` mean and noise for gripper threshold and hysteresis design.
- **Fast motion / edge of frame:** watch the live FPS, score, and handedness label while sweeping across the frame to check for tracking drops or handedness flips.

## 4. Fitting the inverse depth model and plotting jitter

Run on the folder of captured CSVs:

```powershell
python -m perception.hand_depth_fit docs/media/hand_probe/captures --out docs/media/hand_probe
```

Optional flags:
- `--handedness Right` (filter to one hand if another hand entered a frame)
- `--metric palm_wid_px` (fit against index-to-pinky palm width instead of wrist-to-middle-MCP palm length)

Outputs written to `docs/media/hand_probe/`:
- `depth_fit.png`: apparent palm length vs measured distance with the fitted `Z = k / palm_len_px` curve, and estimated vs true distance with per-distance mean +/- std error bars (the std is the pooled between-capture spread, `z_est_between_capture_spread_cm`).
- `static_jitter.png`: per-distance depth estimate SD (cm), wrist 2D position SD (px), and palm roll/pitch SD (deg). Each panel separates two numbers: within-capture jitter (mean over captures of the per-capture SD, the static frame-to-frame noise) and between-capture spread (SD of all frames pooled across the captures at that distance, which adds re-placing the hand between captures). Keys: `z_est_within_capture_jitter_cm` / `z_est_between_capture_spread_cm`, `wrist_2d_within_capture_jitter_px` / `wrist_2d_between_capture_spread_px` (2D: hypot of the x and y SDs), `roll_within_capture_jitter_deg` / `roll_between_capture_spread_deg` and `pitch_within_capture_jitter_deg` / `pitch_between_capture_spread_deg` (circular SDs). The between-capture depth, roll and pitch keys were named `z_est_std_cm`, `roll_std_deg` and `pitch_std_deg` before 2026-12-11, with the same values. The printed table shows the same columns.
- `depth_fit_summary.csv` and `depth_fit_summary.json`: all per-distance statistics and the fitted constant `k` (in px*cm).

## 5. Palm-frame roll and pitch definitions

Computed in `perception/hand_probe.py::palm_frame_angles_deg` from MediaPipe `hand_world_landmarks` points 0 (wrist), 5 (index MCP), 9 (middle MCP), and 17 (pinky MCP), converted into a right-handed camera-facing frame (`X_c` right, `Y_c` up, `Z_c` toward camera). The code assumes world `+x` image right, `+y` image down, `+z` away from the camera; MediaPipe documents units and origin for world landmarks but not axis directions, so `+y` and `+z` were checked against the 2026-12-07 captures and `+x` is assumed to follow the image:

- `u_up`: unit vector from wrist (0) to middle MCP (9).
- `u_x`: across-palm axis (`5 - 17` for Right hand, `17 - 5` for Left hand, Gram-Schmidt orthogonalised against `u_up`), pointing to image right when the palm faces the camera upright. On an unflipped image a right palm facing the camera has thumb and index on image right and pinky on image left. (Corrected 2026-12-07: the signs were swapped, which made a right palm facing the camera read about -170 deg.)
- `u_n = u_x x u_up`: palm normal pointing out of the palm toward the camera.
- Intrinsic Z-X-Y Euler decomposition `R = R_z(yaw) @ R_x(pitch) @ R_y(roll)`:
  - **Pitch (deg):** tilt of the finger axis out of the image plane (`0` upright in plane, `+` fingers tilted toward camera, `-` away).
  - **Roll (deg):** forearm twist around the finger axis (`0` palm flat facing camera, `+-90` edge-on, `+-180` back of hand facing camera). Sign: right-handed about `u_up`, so `+` turns the palm normal toward image right for either hand (for a right hand, thumb side away from the camera; for a left hand, thumb side toward the camera).
