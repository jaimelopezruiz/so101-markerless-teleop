# Hand-landmark probe results, 2026-12-07

Protocol: `docs/hand-probe-protocol.md`. Raw captures: `docs/media/hand_probe/captures/` (19 CSVs). Fit output: `docs/media/hand_probe/depth_fit_summary.{json,csv}`, `depth_fit.png`, `static_jitter.png`.

Setup: Logitech webcam (OpenCV index 2), 640x480, laptop CPU, right hand, MediaPipe Hand Landmarker float16. Distances 30/40/50/60/75 cm, lens front to palm, 3 captures each (about 55 frames per capture). Extra captures at 50 cm: `tilt_p30`, `tilt_r75`, `pinch_open`, `pinch_closed` (no `tilt_r45`).

## Numbers

- Frame rate: 26 to 30 fps per capture.
- Tool's fit, `Z = k / palm_len_px`: k = 5584.4 px*cm, RMSE 2.39 cm, MAE 1.90 cm (834 frames). Bias is systematic: +3.8 cm at 30 cm, -3.0 cm at 75 cm.
- Two-parameter fit computed afterwards on the same frames, `Z = a / palm_len_px + b`: a = 6469.5 px*cm, b = -8.72 cm, RMSE 0.93 cm, MAE 0.83 cm. In-sample only (fitted and scored on the same captures); not validated on held-out data. The physical cause of the -8.7 cm offset is not established (candidates: autofocus changing the effective focal length, the wrist and middle-MCP landmarks not lying in the measured palm plane).
- Static jitter within one capture (flat palm): palm length SD 0.2 to 1.3 px, depth SD 0.1 to 0.3 cm, wrist 2D SD 0.8 to 6.5 px. The tool's `wrist_rms` column (23 to 46 px) pools the three captures per distance, so it measures hand placement between captures, not jitter.
- Repositioning repeatability: at 30 cm the three captures read 171.4 / 163.3 / 161.4 px, about 2 cm of depth difference from placing the hand again.

## Tilt sensitivity (50 cm, single-metric depth)

| capture | palm_len px | palm_wid px | len/wid | Z from length (2-param) | Z from width (1-param) |
|---|---|---|---|---|---|
| flat (3 captures) | 109.2 to 111.3 | 75.6 to 77.2 | 1.42 to 1.47 | 49.4 to 50.5 | 50.5 to 51.6 |
| tilt_p30 (pitch read +32) | 62.2 | 73.2 | 0.85 | 95.3 | 53.2 |
| tilt_r75 (roll read 38 deg from flat) | 88.0 | 26.5 | 3.33 | 64.8 | 147.4 |

Palm length collapses under pitch and palm width under roll, so either metric alone gives errors of tens of centimetres when the hand tilts. The length/width ratio flags tilt clearly. A tilt-robust depth method (for example PnP on rigid palm landmarks, or correcting the 2D length with the hand-local 3D shape) is needed for teleop; this is input to the T7 depth decision.

## Pinch (50 cm)

`pinch_norm`: open 1.070 (SD 0.007), closed 0.114 (SD 0.006). Flat-palm captures (fingers together, thumb alongside) read 0.80 to 0.95. Separation is large relative to noise; the threshold and hysteresis are Jaime's design choice (T7). Noise rises when the hand is near edge-on (SD 0.087 in `tilt_r75`).

## Issues found (logged in agent-tickets/STATUS.md)

1. Roll convention BUG (confirmed): Jaime's palm faced the camera in every distance capture, yet `palm_roll_deg` reads -166 to -172 instead of about 0. Handedness labels read Right (the Tasks API reports the subject's hand on unflipped frames), so a sign or axis convention in `perception/hand_probe.py::palm_frame_angles_deg` is wrong by about 180 deg. Fix before roll is used for anything. Pitch behaves as expected (+32 for the 30 deg tilt).
2. Because of (1), the `tilt_r75` capture reached only about 38 deg of roll relative to flat, and `tilt_r45` was not captured.
3. `hand_depth_fit.py` labels the pooled between-capture spread `wrist_rms`; rename or add a within-capture jitter column.

Fixed 2026-12-07 (code only, see `agent-reports/2026-12-07-hand-probe-fixes.md`): (1) the across-palm sign per handedness was swapped in `palm_frame_angles_deg`; roll now reads 0 for a palm facing the camera, and the stored roll values map to the corrected ones by adding 180 deg (flat captures +8 to +14 deg, `tilt_r75` +50.5 deg). Pitch is unchanged. Re-capture `tilt_r45`, `tilt_r75` and one flat capture on hardware to confirm. (3) `wrist_rms` is now `wrist_2d_between_capture_spread_px`, next to a new `wrist_2d_within_capture_jitter_px`. The committed outputs in `docs/media/hand_probe/` were not regenerated.
