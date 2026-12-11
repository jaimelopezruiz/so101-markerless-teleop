# T7 hand-teleop decisions: options and evidence

Written 2026-12-07 (night). Decision support only. Nothing here is chosen; every numbered question in Section 7 is Jaime's. No mapping or teleop code was written.

Conventions. "Measured" means computed tonight from the 19 probe CSVs in `docs/media/hand_probe/captures/` by the scripts in `experiments/t7_analysis/` (Section 8). "Survey" means `docs/research/hand-teleop-sota.md` (audited in G1/G5), which holds the external citations; I re-opened a few primary pages tonight and say so where I did. "My derivation" or "my inference" is my own reasoning, not a sourced or measured number. UNVERIFIED marks anything I could not check. `docs/research/ik-orientation-5dof.md` (G8) is being corrected tonight; I cite it only for its option labels (a) to (e) and for items its review (`agent-reports/G8-review.md`) confirms.

Data limits that apply to every number below: one operator, one right hand, one webcam (Logitech, 640x480, 26 to 30 fps, autofocus state not recorded), one session, static holds only (about 55 frames each), true distance set by placing the hand at a tape mark, tilt angles not measured independently. Roll: the CSVs were written before the roll-convention fix in `perception/hand_probe.py` (across-palm sign swapped per handedness; `agent-reports/2026-12-07-hand-probe-fixes.md`). Every roll value in this brief is the corrected one, stored roll + 180 deg wrapped to (-180, 180] (computed in `experiments/t7_analysis/probe_io.py`); pitch is unaffected by the fix.

## 1. Depth method

### 1.1 Hold-out validation of single-camera size models (measured)

Models: `inv1` Z = k/s (the probe tool's fit); `inv2` Z = a/s + b; `inv2px` Z = a/(s - c). Signals s: `len` (2D wrist to middle MCP, px), `wid` (2D index MCP to pinky MCP), `gm` = sqrt(len x wid), `len3d` (len divided by the in-plane fraction of MediaPipe's 3D wrist to middle-MCP vector). LOCO = leave one of the 15 distance captures out; LODO = leave one whole distance out (the 30 and 75 cm folds extrapolate). Errors in cm. Per-capture RMSE is the honest one (frames within a capture are strongly correlated, so n = 15).

| model:signal | in-sample RMSE (frame) | LOCO RMSE (capture) | LODO RMSE (capture) | LODO bias at 30 / 75 cm | depth gain dZest/dZtrue |
|---|---|---|---|---|---|
| inv1:len | 2.39 | 2.55 | 3.00 | +4.13 / -4.65 | 0.860 |
| inv2:len | 0.93 | 1.08 | 1.07 | +0.91 / -0.72 | 0.996 |
| inv2px:len | 1.59 | 1.88 | 2.71 | +2.00 / +4.95 | 1.054 |
| inv1:wid | 2.61 | 2.75 | 3.10 | +3.97 / -3.91 | 0.862 |
| inv2:wid | 1.57 | 1.82 | 1.61 | +0.76 / +0.45 | 0.990 |
| inv2:gm | 1.06 | 1.25 | 1.10 | +0.74 / -0.01 | 0.996 |
| inv2:len3d | 1.06 | 1.23 | 1.18 | +1.10 / -0.44 | 0.995 |
| min(Z_len, Z_wid), both inv2 | not computed | 1.67 | 1.52 | +0.19 / -0.78 | not computed |

Fits on all 15 captures: inv1:len k = 5584.4 px cm; inv2:len a = 6469.5 px cm, b = -8.72 cm.

What this shows:
- The 2-parameter fit holds up out of sample: 1.08 cm (LOCO) and 1.07 cm (LODO, including extrapolation to 30 and 75 cm), against 0.93 cm in sample. The 1-parameter fit keeps its systematic bias out of sample (+4.1 cm at 30, -4.7 cm at 75 when those distances are held out).
- Ground-truth floor. The three capture means at each distance differ by 0.8 to 2.8 cm (pooled SD 0.97 cm) because the hand was re-placed at the mark each time. inv2:len's hold-out error (1.08 cm) is at that floor, so these captures cannot rank models whose errors are below about 1 cm. A finer comparison needs a better depth reference (a fixed hand rest or jig).
- For a relative mapping the 1- vs 2-parameter choice is only a gain. Both are functions of the same s, so Z_inv1 = (k/a)(Z_inv2 - b) exactly (gain k/a = 0.863; residual 3e-14 cm, measured). Under a latched-reference mapping the offset b cancels and the gain folds into the motion scale. It matters only for an absolute mapping.
- The cause of b = -8.7 cm is still not established. Candidates listed in the probe results (autofocus changing focal length, landmarks not in the measured plane) remain UNVERIFIED. A checkerboard calibration (Section 6, item 2) would test it: if the calibrated focal length times a ruler-measured palm length matches a and b stays large, the offset is a landmark or placement effect, not optics.

Noise (measured, per capture, flat palm). Frame-to-frame depth noise (SD of first differences / sqrt 2, inv2:len) is 0.06 to 0.09 cm at 30 to 40 cm, 0.10 to 0.13 cm at 50 cm, 0.15 to 0.26 cm at 75 cm. The within-capture SD (0.11 to 0.32 cm) is larger because it includes slow hand sway. Depth sensitivity of the model is dZ/ds = a/s^2: 0.23 cm/px at 30 cm, 0.53 at 50 cm, 1.08 at 75 cm (my derivation from the fit). For comparison, wrist frame-to-frame noise is 0.15 to 0.74 px, which at MediaPipe's own palm scale (0.055 cm/px at 30 cm to 0.122 cm/px at 75 cm; this uses MediaPipe's metric palm length of about 9.56 cm, not a measured hand) is about 0.02 to 0.04 cm. So per-frame depth noise is several times the lateral noise, rising with distance (my estimate from those numbers: roughly 2x at 30 cm to 7x at 75 cm). Frame periods: median 26.4 to 32.0 fps, worst single gap 46 to 64 ms.

### 1.2 Tilt and hand-shape changes (measured, true distance 50 cm, fits from the 15 flat captures)

| capture | inv2:len | inv2:wid | inv2:gm | inv2:len3d (frame's own 3D length) | len3d with fixed flat 3D length | min(len, wid) |
|---|---|---|---|---|---|---|
| tilt_p30 (pitch reads +32) | +45.3 | +3.0 | +21.4 | +29.9 | +10.1 | +3.0 |
| tilt_r75 (corrected roll +50.5 deg, about 38 to 40 deg beyond the flat 50 cm captures) | +14.8 | +113.2 | +53.8 | +14.9 | +20.2 | +14.8 |
| pinch_closed | +3.7 | +10.4 | +7.0 | +4.0 | +4.5 | +3.7 |
| pinch_open | -0.6 | -2.2 | -1.4 | -0.4 | -1.7 | -2.2 |

Depth error in cm. Per-frame depth noise also rises under tilt: 0.53 cm (tilt_p30) and 0.45 cm (tilt_r75) against 0.10 to 0.13 cm flat at 50 cm.

What this shows:
- Every single-segment size signal fails under one of the two tilts. Taking the smaller of the length and width estimates (under a weak-perspective camera, foreshortening only shrinks a projected length, so the larger apparent size is the less foreshortened one; my derivation) handles the pure pitch capture (+3.0 cm) but not the roll capture (+14.8 cm), because palm length also shrank by 20% in tilt_r75. A pure roll about the wrist to middle-MCP axis should not shorten that segment; why it did (hand also moved or pitched, roll axis offset, wrist landmark biased when edge-on) is UNVERIFIED.
- The hand-local 3D correction from MediaPipe world landmarks recovers only part of the pitch error (+45 to +30 cm), and it cannot help roll here because the CSVs do not log the index and pinky world landmarks. MediaPipe's 3D palm length is not rigid under tilt: 9.33 to 9.70 cm over the 15 flat captures, 7.40 cm in tilt_p30 and 10.22 cm in tilt_r75. Dividing by a fixed flat length instead does better on pitch (+10 cm) and worse on roll (+20 cm).
- MediaPipe's world-landmark angles may under-read out-of-plane rotation. In tilt_p30 the 2D palm length is 0.565 of the flat 50 cm value (acos gives 56 deg if the hand only rotated) while pitch reads 32 deg; in tilt_r75 the width ratio is 0.347 (70 deg) while corrected roll reads +50.5 deg, 38 to 40 deg beyond the flat 50 cm captures (+10.9 to +12.4 deg). The target was 75 deg. The true angles were not measured, so this is a flag, not a finding (UNVERIFIED).
- The gripper gesture moves the depth estimate. pinch_closed reads 4.3 cm further than pinch_open with inv2:len (palm length 111.3 to 103.6 px, width 80.0 to 65.4 px). These are two separate captures, so placement error (pooled SD 0.97 cm) is included, but the shift is about 4 times that floor. Under any depth method that uses these segments, closing the gripper could command a few centimetres of reach (times the mapping scale) unless handled (Question 11).

### 1.3 Options

| Option | What it is | Evidence for this setup | Needs that are not yet measured | Main risk |
|---|---|---|---|---|
| D1. 2-param size model on palm length | Z = a/len + b, as fitted | LOCO/LODO about 1.1 cm flat (at the placement floor) | Behaviour under tilt beyond two captures; per-operator a, b; whether autofocus moves b | +45 cm at a 30 deg pitch: unusable if the hand also commands pitch |
| D2. Length/width combination | min(Z_len, Z_wid), or a weighted/gated combination using len/wid as a tilt flag | Pitch capture +3.0 cm, roll capture +14.8 cm, pinch +3.7 cm; flat LOCO 1.67 cm | Diagonal tilts (both segments foreshortened: my derivation says the min rule then over-reads); behaviour with fingers bent; more tilt captures | Shape changes (pinch, fist) alter width; roll failure not explained |
| D3. Tilt correction from hand-local 3D shape | Divide 2D length by the in-plane fraction of the MediaPipe world vector (done for length only) | Pitch +45 to +30 (own length) or +10 (fixed length); roll no gain | All 21 world landmarks (for width and a full palm frame); measured tilt angles | MediaPipe 3D shape is not rigid under tilt (7.4 to 10.2 cm for a 9.5 cm segment) |
| D4. PnP on rigid palm landmarks | `cv2.solvePnP` / `solvePnPGeneric` with palm points (0, 5, 9, 13, 17) against a 3D template | Survey: OAT 4.3 cm on FreiHAND with MediaPipe input, very sensitive to intrinsics (3.1 cm at 5% intrinsic error). OpenCV docs (opened tonight): SOLVEPNP_IPPE needs at least 4 coplanar object points; `solvePnPGeneric` returns all candidate solutions for IPPE, so pose flips must be handled; solvePnP takes the camera matrix and distortion coefficients | Camera intrinsics (checkerboard; the OpenCV tutorial asks for at least 10 pattern views); a metric palm template (ruler-measured, or MediaPipe world landmarks, whose scale varied 9.33 to 9.70 cm flat); all 21 image landmarks per frame (not logged, so not testable on tonight's data); how planar Jaime's palm points are | Near-planar ambiguity; template scale error becomes a depth scale error (same as D1's a); untested here |
| D5. Learned metric depth | Monocular metric depth network over the frame, read at the hand | Depth Pro abstract (opened tonight): metric without intrinsics, 2.25 MP map in 0.3 s on "a standard GPU" (GPU not named). Survey: Depth Anything V2 has metric variants; hand-region accuracy at 0.3 to 1 m not found | GPU, fps on Jaime's machine, accuracy on a hand at 30 to 75 cm | At 0.3 s per frame (Depth Pro) far below camera rate; accuracy for a small foreground object UNVERIFIED |
| D6. Second camera | T4b's decided orthogonal side view (about 70 deg) measures depth as in-plane displacement | CLAUDE.md records the geometry choice for the whole-arm source; no hand data | Hand detection rate and jitter in the side view (the palm is near edge-on to a side camera when it faces the front camera; tilt_r75 shows what edge-on does: handedness score down to 0.67, roll SD 8.8 deg, pinch SD 0.088); sync between cameras; a px-to-cm scale for the side view (needs its distance to the hand, but an error there is a gain error, not an offset: my derivation) | Second USB camera, occlusion in one view, more code (per-axis fuser) |
| D7. Relative depth only | Any of D1 to D4, used only as changes from a latched reference | Gain differences reduce to a scale (Section 1.1) | Same as the chosen signal | Shape and tilt artefacts still pass through as motion |

What every option still lacks: an end-to-end latency figure, and any data with the hand moving.

## 2. Hand-to-robot mapping

### 2.1 Robot-side facts the mapping must fit (measured from the repo, read-only)

- The pan screw axis is vertical through (x = 0.0388 m, y = 0) in the URDF base frame, with omega = (0, 0, -1): positive pan swings the gripper toward -y (my derivation from `Slist`). The shoulder-lift axis sits at x = 0.0692, z = 0.1166 at pan 0, about 3 cm from the pan axis. NEUTRAL's end-effector is at (0.300, 0.000, 0.299) and PARK's at (0.144, -0.001, -0.013). The arm is a planar chain in a vertical plane that contains the pan axis.
- Today `RobotArm.solve` and `velocity_step` hold the target y at `T_rest[1]` = 0, so pan is never commanded: the radial mapping is a 2-D (x, z) mapping. A hand source that drives pan needs either a y target (position-only IK then solves pan) or a direct pan command. Either changes `bridge/`, not `kinematics/`.
- The radial mapping keeps targets in [WS_RMIN, MAP_RMAX] = [0.165, 0.32] m about WS_CENTER (0.07, 0.18) by construction (true reach about 0.165 to 0.447 m). A relative or Cartesian hand mapping loses that guarantee and needs explicit bounds.
- URDF limits (deg): pan +-110, lift +-100, elbow +-96.8, wrist_flex +-95, wrist_roll -157.2 to +162.8.
- The position-only IK is not singular at the stretched elbow; the 5-D task (position + pitch + roll) is (G8 review, MUST FIX 2). Near the pan axis (horizontal distance under about 2 cm) pan is ill-defined (G8 review, NIT 15).
- Velocity caps (D2.1, set C) and the servo lag finding (STATUS item 9) cap how fast any mapping can make the arm move; a large motion scale hits them sooner.

### 2.2 Absolute vs relative

| Option | What it needs | Evidence | Trade-off |
|---|---|---|---|
| M1. Absolute: camera-frame hand position through a fixed transform and scale to the robot frame | Metric X, Y (intrinsics) and Z (D1 with intrinsics, D4, D6); camera-to-robot registration; the hand must stay in a calibrated volume | Survey: Chiche et al. (SO-ARM101, fixed transform, no clutch, about 5 fps offline); DexPilot one-time registration | Depth bias, tilt and pinch artefacts go straight into the arm; no repositioning |
| M2. Relative, reference latched on clutch engage (lerobot phone pattern) | A clutch signal; a re-latch rule; bounds and a step limit | Survey: lerobot phone (hold to move, re-latch on press, workspace clamp, max step), OPEN TEACH pause, Bunny-VisionPro, HoloLens and Leap studies | Offset b and the 1- vs 2-param choice cancel (Section 1.1); repositioning by clutching; artefacts during an engage still pass through |
| M3. Relative with a physical clutch | Key or pedal | Survey: most reliable engage, no gesture conflict | Not hands-free |
| M4. Rate control (hand offset from a latched centre sets target velocity) | Deadband, gain | Survey: HoloLens study | Unbounded workspace; survey notes it is slower and less natural for pick-and-place demos |

Clutch semantics are a separate choice from the gesture: hold-to-move (lerobot phone) or toggle. Survey and decisions.md both treat tracking loss as release; re-engage then re-latches.

### 2.3 Position mapping into the robot frame

Axis assignment depends on where the camera, operator and robot sit relative to each other, which is not recorded anywhere I could find (Question 5). Candidate structures, all compatible with M1 or M2:

- P1. Cartesian. Hand (lateral, vertical, depth) deltas map to robot (y, z, x) deltas; position-only IK solves all five joints including pan. Simplest to explain; pan is ill-conditioned near the pan axis; lateral hand motion becomes an IK-chosen pan plus reach change.
- P2. Cylindrical. Hand lateral motion maps to a pan angle (directly, as a joint command) and the hand's vertical and depth motion map to the in-plane (horizontal distance from the pan axis, z) target that the existing planar IK already solves. Matches the arm's planar-plus-pan structure (2.1); bounds are simple (a pan range plus the in-plane annulus); a straight lateral hand line becomes an arc at the gripper.
- P3. Keep the radial parametrisation. Hand depth maps to reach radius about WS_CENTER and hand height to the elevation angle, lateral to pan. Reuses `map_target`'s output contract and its bounds-by-construction; the mapping from a hand box to polar coordinates is less direct for the operator than P1 or P2 (my inference, untested).

Scaling and bounds (sizes are my estimates from the measured cm/px at MediaPipe's palm scale, not measured): the camera sees about 37 x 28 cm of hand travel at 30 cm, 56 x 42 cm at 50 cm and 78 x 59 cm at 75 cm; the probed depth span was 45 cm (30 to 75). The mapped robot reach span is 15.5 cm radially (0.165 to 0.32 m), pan +-110 deg. So an absolute map needs a scale well below 1 to cover the robot from a comfortable hand volume, while a clutched relative map can run at any scale and reposition. Options: fixed scale, per-axis scale (depth noise is several times lateral noise, Section 1.1), adjustable scale (OPEN TEACH's resolution setting, survey), speed-dependent scale (pointer-acceleration style, no source found). Bounds options: clamp the target to the in-plane annulus plus pan limits plus an optional floor height (whether there is a table plane to protect is not recorded); lerobot phone's workspace box plus a per-step limit (survey, `max_ee_step_m` example 0.10 m).

### 2.4 Hand orientation into the IK

The IK is position-only today; decisions.md records that full hand teleop needs pitch and roll in the task (yaw coupled to pan), with the method open in G8 (options (a) task rows, (b) task priority, (c) soft weighted 6-D, (d) analytic, (e) QP). What the hand side adds:

- Signals available: palm pitch (finger axis toward or away from the camera) and palm roll (twist about the finger axis) from `palm_frame_angles_deg`; in-image yaw of the hand is not logged. The G8 review (item 8) notes that these Euler angles are not the arm's pitch (theta2 + theta3 + theta4) and roll (wrist_roll) without a defined mapping, and that hand yaw changes Z-X-Y pitch and roll away from the zero pose. An input contract choice is open: two angles or a full palm rotation matrix (G8 Section 6 item 1).
- Measured noise (static, flat palm): roll frame-to-frame SD 0.20 to 0.36 deg, pitch 0.42 to 0.83 deg. Near edge-on (tilt_r75) roll SD rises to 8.8 deg (frame-to-frame 2.7 deg) and pitch SD to 4.9 deg. Cross-talk: pitching 32 deg moved corrected roll from about +11 deg (flat 50 cm) to +25.3 deg, about 14 deg. On flat captures, where the palm was meant to face the camera, corrected roll reads +8.0 to +14.3 deg, rising with distance (about +9 at 30 cm, +11 at 50 cm, +14 at 75 cm); whether that is a real twist of the hand, a residual offset or a perspective effect is UNVERIFIED (the hand-probe fixes report asks Jaime to check it on a new capture). A latched (relative) orientation mapping would cancel a constant offset; an absolute one would not.
- Absolute or latched orientation: lerobot phone latches orientation on engage and applies rotation deltas (survey); an absolute palm-to-gripper map needs the hand's neutral pose to be defined.
- How many DOFs first: both pitch and roll with position use all 5 joints and remove the posture null space (G8 Section 6 item 4; G8 review MUST FIX 3 on D1). Pitch only or roll only leaves 1 DOF.
- Coupling to depth: commanding pitch with the hand tilts the palm, and length-based depth then reads tens of cm too far (Section 1.2). So "hand drives pitch" and "depth from palm length" do not combine; D2, D4 or D6 is needed, or depth is frozen while orientation changes, or orientation and position are separate modes.

## 3. Clutch gesture vs gripper gesture

Decided already: a clutch is wanted; pinch is the likely gripper gesture. The survey flags pinch-for-both as the conflict to avoid (the gripper action would also drop the clutch).

| Clutch candidate | Source | Separability in tonight's data | Not yet measured |
|---|---|---|---|
| K1. Key or foot pedal | Survey: lerobot phone hold button; strongest reliability evidence | Not a vision signal | Nothing (operator comfort only) |
| K2. Other hand (presence, fist or pinch of the left hand) | MediaPipe Tasks returns up to `num_hands` hands; `HandDetector` defaults to 2 | Not captured | Left-hand detection while the right hand works; handedness errors (tilt_r75 handedness score fell to 0.67) |
| K3. Fist to engage, open hand to release | Survey: Leap gesture study ("clutched 3D mouse") | Not measurable: fingertip and curl landmarks are not logged | Fist vs pinch separation: a fist brings the thumb tip near the index finger, so it may also cross a pinch threshold; MCP width changes (pinch already moved width by 18%) |
| K4. A different finger pair (thumb-middle or thumb-pinky) for clutch, thumb-index for gripper | Survey: OPEN TEACH uses pinky-thumb pinch as the gripper toggle; the reverse split is the survey's own untested suggestion | Not measurable (only thumb-index logged) | Whether MediaPipe separates adjacent fingertip pinches reliably |
| K5. Spread open palm vs relaxed palm | None found | Poor on pinch_norm: pinch_open min 1.061 vs flat-palm max 0.969 (gap 0.09), and tilt_p30 (1.00) and tilt_r75 (up to 1.02) fall in that gap | A finger-spread feature |
| K6. Dwell (hold still N frames to engage) | No source found; OAT's stabiliser updates only after the hand is static for more than 10 frames (survey), which is a related idea | Static jitter is small enough to detect stillness (Section 1.1) | False engages during slow work |
| K7. Tracking loss as release (in addition to any of the above) | Survey and decisions | n/a | Re-detection time |

Gripper candidates (from the survey): G1 continuous thumb-index distance; G2 pinch toggle (OPEN TEACH, misread pinches reported); G3 rate (lerobot phone gripper velocity input); G4 binary, closed while pinched, with hysteresis (Section 4). Open sub-question: does the gripper respond while the clutch is released (lerobot phone's does, survey)? The gripper channel itself is T5 and not built (`to_action` sends `gripper.pos` 0).

## 4. Pinch thresholding and hysteresis (measured, static, 50 cm unless noted)

`pinch_norm` = thumb-tip to index-tip px / palm length px. pinch_closed mean 0.114 (SD 0.006, max 0.127); pinch_open mean 1.070 (SD 0.008); flat palm across all 15 distance captures 0.787 to 0.969 (no trend with distance); tilt_p30 1.004 (SD 0.015); tilt_r75 0.904 (SD 0.088, bimodal: frames cluster near 0.8 and near 0.97, so near edge-on the signal jumps, it does not just get noisier). Lowest non-closed frame: 0.784 (tilt_r75). Figure: `docs/media/tests/t7_pinch_thresholds.png`.

Candidate bands (close when below the first value, open when above the second):

| band | close margin above closed max | same, in closed SDs | open margin below lowest non-closed frame | band width |
|---|---|---|---|---|
| 0.25 / 0.40 | 0.12 | 21 | 0.38 | 0.15 |
| 0.30 / 0.50 | 0.17 | 29 | 0.28 | 0.20 |
| 0.35 / 0.55 | 0.22 | 37 | 0.23 | 0.20 |
| 0.40 / 0.60 | 0.27 | 44 | 0.18 | 0.20 |
| 0.50 / 0.70 | 0.37 | 60 | 0.08 | 0.20 |

Reading: on static holds the two states are separated by about 0.66 (closed max 0.127 to lowest non-closed 0.784), 60 to 130 times the per-capture static SDs, so any band in the table separates them; the choice is about what is not in the data. Lower close thresholds demand a firmer pinch and resist accidental closes; higher ones close earlier in a partial pinch. Not yet measured: partial pinches, the pinch transition while moving, motion blur, pinch at 30 and 75 cm, pinch under pitch. Other parameters to decide: a debounce (N consecutive frames; the bimodal tilt_r75 jumps argue for one), per-session calibration (record open and closed, set thresholds as fractions) vs fixed values, and the normaliser (2D palm length shrinks under pitch, which inflates pinch_norm; alternatives are the larger of length and a scaled width, or the 3D fingertip distance from world landmarks, which is not logged).

## 5. Filtering

Where it can go (each has a source or a repo reason):
- F1. On 2D landmarks before depth (survey: Chiche et al., EMA alpha 0.8).
- F2. On the camera-frame hand signal (u, v, Z) per axis, with separate settings for depth (several times noisier per frame, Section 1.1).
- F3. On the robot-frame target after mapping (where the current whole-arm path effectively filters: `RobotArm._smooth` acts on the shoulder-to-wrist vector before the radial map).
- F4. On joint targets after IK (survey: Chiche et al., EMA alpha 0.5, joint jerk down 57 to 68%).
- Separate channels for orientation (survey suggests heavier filtering plus a deadband on roll) and for pinch (hysteresis and debounce, Section 4).
- The T3 velocity law already low-passes the target. With qdot = J+ kp e and J J+ close to I on the position rows, e decays at rate kp, a first-order lag with time constant 1/kp = 0.1 s at VEL_KP = 10 (my derivation, linearised, when no cap or limit is active). Any filter in front adds to that lag.

One Euro vs EMA:
- One Euro (Casiez et al.; page opened tonight): tune with beta = 0 and mincutoff around 1 Hz on slow motion, then raise beta for fast motion; "the right order of magnitude for beta depends on the kind of data you manipulate and their units". The repo's form is cutoff = min_cutoff + beta x |filtered speed| (`bridge.py::_smooth`), with min_cutoff 1.0 Hz, beta 1.5, d_cutoff 1.0 Hz in `MarkerlessTeleopConfig`.
- Units matter (measured). Running the bridge defaults on the static captures: with the hand signal in metres, beta 1.5 barely changes anything (depth residual SD 0.55 of raw, the same as beta 0); with the same signal in centimetres, beta 1.5 raises the cutoff and the depth residual is 0.75 of raw. So the existing beta does not transfer to a hand signal in px or cm.
- EMA reference at 30 Hz (my arithmetic): cutoff 0.5 / 1 / 2 / 4 Hz gives alpha 0.095 / 0.173 / 0.295 / 0.456, white-noise SD ratio 0.22 / 0.31 / 0.42 / 0.54, time constant 0.32 / 0.16 / 0.08 / 0.04 s.
- Measured on static captures, One Euro with beta 0: min_cutoff 0.5 / 1 / 2 Hz leaves depth SD at 0.40 / 0.55 / 0.66 of raw and lateral SD at about 0.70 / 0.77 to 0.86 / 0.88 to 0.93. Lateral within-capture SD is mostly slow sway, which a filter does not remove (and should not, it is real hand motion).
- Not measurable from tonight's data: lag, overshoot and the speed term (all captures are static). A moving capture is needed (Section 6, item 6).
- Invariant to keep: CLAUDE.md requires `map_target` to run on every valid new frame at camera cadence, because the One Euro dt is wall-clock. The same holds for any hand-signal filter, engaged or not, and the latched reference would then be taken from the filtered signal (my reading of the invariant).

## 6. Measurements that would settle open points (none run; hardware is Jaime's)

1. Log all 21 image and all 21 world landmarks per frame (enables D3 width correction, D4 PnP offline, fist and finger-pair features, 3D pinch).
2. Checkerboard intrinsics at the run resolution (OpenCV tutorial: at least 10 pattern views; check reprojection error), with autofocus locked if the driver allows; ruler-measured palm length and width.
3. Tilt captures with independently measured angles (phone inclinometer or protractor) at a fixed depth: pitch 15/30/45 deg, roll 15 to 75 deg after the roll fix, and diagonal tilts.
4. Gesture captures at 2 or 3 distances: fist, thumb-middle and thumb-pinky pinch, spread, relaxed, partial pinch, and open-close transitions.
5. A fixed hand rest or jig for depth ground truth (the placement floor is about 1 cm today).
6. Moving captures: depth steps along the tape and lateral sweeps, to measure filter lag and dropouts.
7. The T4b side camera's view of the hand: detection rate and jitter.
8. End-to-end latency (survey: not in any source; camera latency is the likely largest term, UNVERIFIED).

## 7. Questions for Jaime, in dependency order

1. Absolute or relative position mapping? Options M1 to M4 (2.2); clutch semantics hold-to-move or toggle. Evidence: survey Q2 (relative + clutch in most systems); Section 1.1 (the depth offset and gain cancel under relative). Decides whether depth must be metric.
2. Which orientation DOFs does the hand drive in the first version: none, pitch, roll, or both? Evidence: 2.4; G8 options and its review; decisions.md open item. Decides whether depth must survive tilt now and how G8 is scoped.
3. Depth method for v1: D1 to D7 (1.3). Evidence: 1.1 and 1.2 tables, `depth_holdout_results.json`. If 2 says "pitch", D1 alone is ruled out by tilt_p30 (+45 cm).
4. Which of the measurements in Section 6 to run before deciding 3, 7 and 9 (items 1 and 2 are prerequisites for D3 and D4; item 4 for K3 and K4).
5. Physical layout and axis assignment: where the camera, operator and robot sit, and which hand axis drives which robot axis and in which sign. Evidence: 2.1, 2.3.
6. Position structure and pan source: P1 Cartesian, P2 cylindrical, or P3 radial (2.3). Evidence: 2.1 (planar chain through the pan axis, y currently held at 0).
7. Scale and bounds: fixed, per-axis, adjustable or speed-dependent scale; annulus plus pan limits plus optional floor, or a box plus per-step limit (2.3). Evidence: workspace sizes in 2.3; set C caps and the servo lag item.
8. Clutch signal: K1 to K7 (3), alone or combined (for example a key now, a gesture later). Evidence: survey Q3; Section 3 table.
9. Gripper mode: G1 continuous, G2 toggle, G3 rate, G4 binary with hysteresis; and whether the gripper responds while the clutch is released (3).
10. Pinch band, debounce length, fixed vs per-session thresholds, and the normaliser (4). Evidence: Section 4 table and figure.
11. What happens to depth (and position) during a pinch or clutch gesture: nothing, freeze depth for N frames around a gripper state change, or a shape-invariant size signal. Evidence: pinch shifts depth by +4.3 cm (1.2).
12. Filter placement (F1 to F4) and starting parameters, per channel (position lateral, depth, orientation, pinch), given the T3 law's own 0.1 s lag (5).
13. Tracking-loss and identity rules: release on loss (survey), lock to the right hand and ignore the other label, and how many frames of loss count as release.

## 8. Reproducibility and sources

Scripts (numpy and matplotlib only, no mediapipe, no repo imports), run from the repo root:
- `python3 experiments/t7_analysis/depth_holdout.py` writes `experiments/t7_analysis/depth_holdout_results.json` and `docs/media/tests/t7_depth_holdout.png` (Sections 1.1, 1.2).
- `python3 experiments/t7_analysis/probe_stats.py` writes `experiments/t7_analysis/probe_stats_results.json` and `docs/media/tests/t7_pinch_thresholds.png` (placement floor, jitter, fixed-length 3D correction, pinch, One Euro on static data).
- `experiments/t7_analysis/probe_io.py` is the shared CSV loader; it adds `palm_roll_deg_corrected` (stored + 180 deg, wrapped), used for every roll number here. `probe_stats_results.json` key `palm_angles_corrected` holds the per-capture roll and pitch means and noise.

Opened tonight: OpenCV solvePnP page (https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html), OpenCV calibration tutorial (https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html), One Euro page (https://gery.casiez.net/1euro/; the cutoff formula is an image there, so the form quoted is the repo's), MediaPipe Hand Landmarker guide (https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker: world landmarks in metres with origin at the hand's geometric center; labels follow the subject's hands on unmirrored input), Depth Pro abstract (https://arxiv.org/abs/2410.02073). Not reachable: the Depth Anything V2 metric-depth repository page (robots disallowed) and the One Euro paper PDF on HAL (bot protection). All other external claims come from the survey, with its own verification notes.
