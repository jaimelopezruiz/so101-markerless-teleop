# Decisions Jaime has already made (do not re-ask these)

Updated 2026-12-11.

## T3 velocity controller
- Open decision 4 (state after a skipped/stalled tick): reset joint velocity to zero, the arm re-ramps from rest. Keep the current behaviour.
- Open decision 1 (joint limits): DECIDED 2026-12-07, see D1 below. Earlier context: Jaime's default instinct is to stop the joint (clip), but he is interested in Saturation in the Null Space (SNS). Evidence: docs/research/joint-limits-velocity-ik.md; he decides after.
- Caps for shoulder_pan and wrist_roll: DECIDED 2026-12-07, see D2.1 and D2.2 below. Earlier context: Jaime suspects the c6 demos may have been slower than the arm and other SO-101 operators can go, so caps derived only from c6 may be too low. Evidence: docs/research/velocity-caps-evidence.md.

## Hand-tracking teleop
- A clutch (engage/disengage gesture) is wanted.
- Pinch is the likely gripper gesture, but the full gesture-to-joint mapping must be designed for intuitiveness; not decided.
- The whole-arm pose pipeline stays as a separate branch/source; the hand source is added alongside it.
- Research first, then Jaime decides depth method and mapping. No mapping code before that.

- Hand-probe roll sign convention (image-based vs per-hand anatomical): decided later, in T7 (Jaime, 2026-12-11). Rationale: with right-hand-only teleop both conventions give identical numbers.
- Hand-probe fit tool reports within-capture and between-capture spread for depth, roll and pitch, as for wrist jitter (Jaime, 2026-12-11). Rationale: pooled SDs mix hand re-placement into what reads as noise.
- Absolute palm roll carries an offset of about 10 to 13 deg for a visually flat palm (2026-12-11 re-check, `docs/hand-probe-results-2026-12-07.md`); input to the T7 absolute vs relative mapping decision (fact, not a decision).

## RDC coursework on the real arm
- Side project: yes in principle. Jaime does the coursework himself over Christmas; agents never touch the coursework. Evaluating the effort to take it to hardware comes later.

## Process
- Research before any design choice; Jaime decides.
- No commits, no attribution lines anywhere.

## Hardware facts (from Jaime, 2026-12-06 22:29)
- Follower servos are STS3215, code ST-3215-C001, the 7.4 V variant (box label: 16.5 kg.cm at 6.0 V, 19.5 kg.cm at 7.4 V; 0.238 s/60 deg at 6.0 V, 0.192 s/60 deg at 7.4 V, i.e. about 252 and 312 deg/s no-load at the output). NOT the 12 V variant, so 12 V community numbers (e.g. PrinceP gravity compensation, mujoco_menagerie#368 sysid) do not transfer directly. Supply voltage measured 2026-12-07 via Present_Voltage: 5.2 to 5.3 V on all six servos (raw 52-53). At that voltage the no-load ceiling is roughly 220 deg/s (linear scaling from the 6 V datasheet row, UNVERIFIED), so set C's largest cap (126.6) is about 57% of it and set D's (168.8) about 76%, close to the loaded slew limit. Firmware version: checked 2026-12-11 via read-only register dump (`outputs/servo_lag/20261211-162317_registers.json`, 5V 4A supply): Firmware 3.10, Model 777, Present_Voltage 5.5-5.6 V at rest, Goal_Velocity 0, Acceleration 0, Maximum_Acceleration 254, Torque_Limit/Max_Torque_Limit 1000 (gripper 500), CW/CCW_Dead_Zone 1, Minimum_Startup_Force 16, P=16, D=32, I=0, Protection_Current 500 (gripper 250).

## Open item flagged by Jaime (2026-12-07), important, for later
- The IK is position-only, so the gripper orientation floats (it showed up in the RAI experiment: the jaw tip height depends on the arm shape the IK picks). Hand teleop controlling all degrees of freedom needs orientation in the IK task (the 5-DOF realistic task: position + pitch + roll, yaw coupled to pan). This is Jaime's maths to extend (kinematics/ is his); research options first, then he decides. Workaround used in the RAI experiment: theta_pref_deg set to the captured contact shape.

## T3 decisions, 2026-12-07 (Jaime), with rationale

Status: decided and built (commit 5bc4fb4, 2026-12-07). Build items: VEL_MAX_DPS to set C, dt_max_factor 2.0 (and DT_MAX in tests/test_velocity.py), the kp * dt_max < 2 validation, the one-euro reset on reconnect, and comments for D3.3 and D3.4.

D1. Joint limits: keep (a) clip as the baseline for the hardware A/B. (Rationale updated 2026-12-11 by D6.3: the no-redundancy premise below does not hold for task priority b2.) Revisit after the IK orientation research (docs/research/ik-orientation-5dof.md) and the A/B.
Rationale: in the offline comparison (docs/research/joint-limits-velocity-ik.md section 3), clip reached 20/20 targets and never deadlocks, and it is already written. SNS (c) and null-space avoidance (d) depend on spare degrees of freedom. If orientation rows are added for hand teleop, the task becomes 5-D on 5 joints, no redundancy remains, SNS degrades to uniform scaling (which deadlocks) and (d) has nothing to act on, so building SNS now risks wasted work. Accepted cost: clip breaks the PLAN rule "uniform scaling, never per-joint clipping" on the ticks where a position limit is active.

D2.1. Velocity caps: set C, VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3) deg/s (pan, lift, elbow, wrist_flex, wrist_roll).
Rationale: p95 x 1.2 of the maximum across c6, lerobot/svla_so100_pickplace, lerobot/svla_so100_sorting and StrandsAgents/so101_arm1_fill_trim (change_to_change). Removes the elbow bottleneck: the old 43.4 sat at the careful official demos' p95 and left 31 deg/s for the task after the 12 deg/s null reserve, and uniform scaling made it slow the whole arm. Covers careful and brisk operators while staying near 60% of the estimated 5 V no-load ceiling (about 210 deg/s, a linear estimate, UNVERIFIED; after the voltage was measured at 5.2-5.3 V the estimate became about 220 deg/s and set C's top cap about 57% of it, see Hardware facts). Set D rejected until the supply voltage is read. Accepted cost: higher caps mean a faster lunge on a perception glitch; lerobot max_relative_target stays the backstop. Evidence: docs/research/velocity-caps-evidence.md sections 3 and 5.

D2.2. shoulder_pan and wrist_roll take set C's 79.1 and 44.3 deg/s now.
Rationale: the hand-landmark source is meant to control every degree of freedom of the arm, including shoulder_pan (and wrist_roll once orientation is in the IK task). The 30 deg/s placeholders were below every leader-follower dataset's p95 (pan 42 to 66, roll 29 to 51). These values stay untested until the hand source drives those joints.

D2.3. Keep VEL_ACCEL_RAMP_S = 0.12 s, so a_max scales with the new caps (elbow a_max roughly triples). Review in the hardware A/B; lengthen only if starts and stops look violent.
Rationale: 0.12 s is inside PLAN's 0.10 to 0.15 s range, which was derived independently of the caps; lengthening it adds lag.

D2.4. Cap scripts use the change_to_change estimator.
Rationale: it cancels the 2x hold-then-step inflation that per_tick shows on camera-cadence data, agrees with observed_state within about 10% on c6, and coincides with the other estimators on 30 Hz leader-follower data.

D3.1. dt_max_factor 3.0 -> 2.0, and validate kp * dt_max < 2. Do not enforce v_max * dt_max against max_relative_target.
Rationale: with set C, a 0.1 s tick could step elbow 12.7 deg and lift 12.0 deg, above lerobot's 10 deg max_relative_target, which clips silently so the computed and executed actions differ. At 2.0 the worst step is 8.4 deg (elbow) and 8.0 deg (lift). Accepted cost: ticks of 67 to 100 ms become stalls (velocity reset, re-ramp). Check the stall count (_tel_over) in the hardware A/B and revisit if stalls are frequent. Hardware check 2026-12-07 (teleop_live, velocity law, set C): `over 67 ms: 0` in every 2 s telemetry window (dt median 33.8 ms, range 33.4 to 34.1), so 2.0 stands. Rationale reworded 2026-12-11 (servo lag D7.3): the 8.4 / 8.0 deg worst-step figures bound the step of the integrated COMMAND only. They assume the servos keep up; on large moves under the velocity law they do not (command led present position by up to about 19-22 deg on 2026-12-07), so the 10 deg clamp can still fire for that reason. D3.1 covers long ticks, not servo lag. The kp check is the explicit-Euler stability bound (kp * dt_max = 10 x 2/30 = 0.67 at the defaults; 1.0 under the old factor 3.0) and uses only teleop-side values. Enforcing against max_relative_target rejected: the teleop cannot see the robot's setting, so it would have to be configured twice.

D3.2. Reset the one-euro filter state (prev_filtered, prev_time) on reconnect, alongside reset_to_park().
Rationale: a reconnect should be a clean start, and every other piece of teleop state is already reset there. Today's effect is small (the first update after a gap is close to pass-through).

D3.3. No switch to disable acceleration limiting. Document that accel_ramp_s = 1e-3 s effectively disables it (allowed per-tick speed change about 33 x v_max at 30 Hz).
Rationale: the only use is a T6 jerk comparison that may never be needed; a config flag is extra surface to maintain.

D3.4. experiments/c6_velocity_caps.py keeps --prearm-min-ticks 10 as the definition of parked.
Rationale: on c6 the leading parked run is 539 frames (episode 0), the other episodes start moving within 1 or 2 frames, and runs of identical actions during motion never exceed 3 ticks, so any value from 4 to 538 gives identical results. 10 ticks (0.33 s) sits inside that gap with margin on both sides. Check the gap again before reusing the default on a new dataset.

D4. THETALIST_PARK stays [0.57, -97.14, 96.53, 67.65, 1.63] deg (Jaime, 2026-12-07).
Rationale: five limp-rest captures on 2026-12-07 (median [-2.68, -98.64, 98.64, 63.87, 1.36], per-joint spread [2.5, 6.2, 3.2, 1.2, 0.2] deg) differ from the constant by at most 3.8 deg, within or near the arm's own rest variability; the 10 to 13 deg offsets seen during the RAI experiment did not recur. Side finding: the limp rest sits past the URDF limits (elbow_flex 96.8 to 100 deg vs limit 96.83 in 4 of 5 captures; shoulder_lift once at -101.3 vs -100), so the URDF limits are slightly tighter than the physical range near the fold. Effect today: the first velocity tick clips elbow by about 2 deg.

D5. V5 harness (Jaime, 2026-12-07 night): `main.py` at the repo root becomes the single live harness on MarkerlessTeleop (flags --control-law, --port, --camera-index; defaults COM3 and camera 0); `tests/teleop_live.py` is merged into it and removed; the old standalone loop in main.py (own camera loop, 'c' to calibrate, position law only) is retired, with git history as the record.
Rationale: README and CLAUDE.md already name main.py as the entry point; one orchestrator matching the lerobot-record path (PLAN T3 refactor shape); the standalone loop duplicates the plugin path, and PLAN already keeps `RobotArm.step()` only as test_bridge's offline API. Defaults go back to COM3 / 0 because the flags now carry machine-specific values.

## IK orientation decisions, 2026-12-11 (Jaime), with rationale
Evidence: docs/research/ik-orientation-5dof.md (corrected after agent-reports/G8-review.md), plus a second opinion Jaime obtained from a Gemini session, checked against the doc in chat.

D6.1. Input contract: the hand pipeline gives the IK a full palm rotation R_d (SO(3)), not two Euler angles. For single-axis modes the orientation error is projected inside the IK (e.g. onto u_pitch).
Rationale: hand_probe already builds the orthonormal palm basis; Euler extraction shows pitch-to-roll cross-talk (about 14 deg per 32 deg of pitch) and gimbal lock at |pitch| = 90; R_d handles top-down grasps (wrist_roll takes over world yaw) and pairs with a latched relative mapping, which cancels the 10-13 deg flat-palm roll offset.

D6.2. Position wins over orientation, using task priority (b2, Chiaverini simplified): position first via dls_operator(position_only=True), orientation in its null space without inverting J_2 N_1.
Rationale: b2 held position under impossible yaw (0.17 mm median) and at joint stops (0.33 mm median, 31 mm p95, iterative benchmark); it reuses dls_operator unchanged (kinematics/ untouched); the primary position Jacobian stays full rank at the stretched elbow; damping of the two tasks stays separate; orientation does not share one uniformly scaled vector with position. Accepted cost: orientation converges more slowly (4.2 deg residual after 3 s in the simplified velocity loop, Experiment 5 case 2, where b1 reached 0) and lags during fast translation; b1 stays the upgrade path. Note: the "about 10x slower" figure in the doc is iterative solve time, not the 30 Hz loop.

D6.3. Joint limits: keep clip (D1) with b2. D1's rationale is updated: under b2 the position task keeps 2 DOF of redundancy, so D1's premise (SNS degrades to uniform scaling) does not apply to b2; clip is kept because it never deadlocks on the inner hole (20/20 vs SNS 16/20). Before hardware, run an offline velocity_step check of b2 + clip at joint stops; if drift appears, mask saturated joints in the null term before considering SNS.

D6.4. Orientation mode switch `none | pitch | roll | pitch_roll`, default `none`. Hardware bring-up order: roll first (low-risk plumbing check; keeps the in-plane elbow posture freedom; exercises wrist_roll's untested 44.3 deg/s cap), then pitch (top-down grasps), then pitch_roll. T7 plans for pitch, and eventually both, being driven.
Rationale: pitch is the sum of the three pitch-joint angles, so position + pitch pins all three and leaves only wrist_roll for the posture term (the in-plane elbow freedom that fixed DEVLOG Entry 9's drift is lost); roll-only keeps it.

D6.5. Speed budget (Jaime, 2026-12-11, after docs/research/orientation-budget-sim.md):
- Option C10: a 10 deg/s reserve per joint for the secondary term; the secondary term is uniformly scaled into the remaining asymmetric headroom [-v_max - qd_1, +v_max - qd_1] after the position term.
- Posture capped separately at 12 deg/s (`+post12`).
- Joint stops (completes D6.3): clip plus the saturated-joint mask on the secondary term, as implemented in experiments/orientation_budget/obsim.py.
- Posture by orientation mode: `none` and `roll` keep full post12 posture; `pitch_roll` disables posture (qd_post = 0, no free DOF left); `pitch` applies posture to wrist_roll only (y_post = [0, 0, 0, 0, k0*(theta_pref[4] - theta[4])] through N_1).
- Single-axis modes use the single-row projected Jacobian (u^T Jw) as in obsim.py. b2's 1.5-1.8 deg pitch_roll residual is accepted for visual teleop; b1 stays the upgrade path.
Rationale (sim, offline, no servo model): roll 90 deg settles in 2.13 s under C10 vs 7.47 s at today's 12 deg/s (wrist_roll's 44.3 cap binds, so a larger budget buys nothing); C10 stalls orientation less than Option A during position saturation (51 vs 83-85 deg off after 1 s in the 318 mm step); a larger scalar cap costs position tracking (53-64 mm vs 30-42 mm); Option B with a 0 pan reserve never moves the secondary term; without a separate posture cap C10's arming transient peaks at 139 deg/s, and post12 restores the baseline (12 deg/s, 9.07 s settle); the mask cuts unreachable-pitch drift at stops from up to 20.3 mm to 1.8-4.2 mm. Lowering k0 in pitch modes was rejected because posture still leaks through the damped projector into the constrained pitch joints (1.6-3.2 deg residual, about 9 deg arming drift). Verified 2026-12-11 (`experiments/orientation_budget/check_pitch_posture.py`, `results/pitch_posture_check.json`): `wrist_roll_in_pitch` (and posture off in `pitch_roll`) eliminates the pitch residual (1.62/2.57 -> 0.05/0.09 deg), brings a +45 deg perturbed wrist_roll back to 0.00 deg, cuts joint-stop deadlocks across all 60 targets to 0/60 (max 0.71 / 3.30 / 1.30 mm), and settles arming in 0.73 s (ori excursion 8.96 -> 1.13 deg).

D6.6. Near full extension with pitch held: accept damped behaviour; add a pitch limit only if hardware needs it. Rationale: under b2 the primary position task is not singular there (min singular value 0.024 or more at tested poses); only orientation degrades.

D6.7. Closed-form solution (d): offline verification / reachability oracle only, never in the live controller. Rationale: bypasses the PoE stack and velocity_step, hard-codes link lengths, no fallback when unreachable.

D6.8. No QP dependency; stay pure NumPy. Rationale: from-scratch kinematics goal (CLAUDE.md); QP untested here; b2 and a saturated-joint mask are about 15 lines of NumPy.

## Servo lag decisions, 2026-12-11 (Jaime), with rationale
Evidence: docs/research/servo-tracking-lag.md (model-based explanation, not yet validated by a logged run).

D7.1. Fix both the feel (lag, slow top speed) and the dataset; `recorded == sent` is REQUIRED before recording any imitation-learning demos. Rationale: lerobot 0.5.1 records the unclipped teleop action, so clamped ticks would teach a policy actions the arm never executed.
D7.2. Velocity feedforward / lead compensation (option d): parked. Rationale: most expensive (needs the servo time constant identified) and only pays off once the clamp stops firing.
D7.3. D3.1's rationale reworded (see D3.1): its worst-step bound covers long ticks, not servo lag.
D7.4. Supply voltage above 5 V: out of scope. Jaime has only 5 V adapters (5V 2A and 5V 4A); P=32 tests and teleop run on the 5V 4A supply to avoid current brownouts.
D7.5. Before deciding servo P, max_relative_target, a lead limit, the record path and whether set C stands (brief questions 2-6): a logged hardware run, script under experiments/servo_lag/. Spec: `--p-gain` 16/24/32 on the three pitch joints only (shoulder_lift, elbow_flex, wrist_flex), shoulder_pan, wrist_roll and gripper stay at 16; log per tick computed_action, sent_action (send_action's return), Present_Position, Present_Load, dt, plus Present_Current, Present_Voltage, Present_Temperature (throttled to about 2-5 Hz if needed to protect 30 Hz pacing); two modes: a short repeatable scripted velocity_step reach-and-reverse (lag, clamp count, reversal coast, v_nl across P=16/32 x M=10/20) and live teleop (feel, shakiness).
D7.6. `--dump-registers` (read-only, no motion) in the same script: Goal_Velocity, Acceleration, torque limits, dead zones, minimum startup force, firmware version, on all six servos.
D7.7 (Q2, after 2026-12-11 logged hardware run, `outputs/servo_lag/analysis/results.md`). Raise `P_Coefficient` to **32** on the three pitch joints (`shoulder_lift`, `elbow_flex`, `wrist_flex`), keeping `shoulder_pan`, `wrist_roll` and `gripper` at 16. Write after `connect()` and restore to 16 on every exit in `main.py`; on the `lerobot-record` path use a thin wrapper/subclass rather than patching `.venv`. Run on the **5V 4A** adapter. Keep P=24 as the one-number fallback if long sessions ever trip current/heat limits.
Rationale: in live teleop (`P=32, M=20` vs `P=16, M=10`), P=32 cut tracking lag from 195/185/135 ms to 105/100/90 ms, halved max lead (lift/elbow 27.0/34.4 deg -> 13.9/12.5 deg), showed zero shaking, stayed cool (pitch joints 23-26 C; 38 C max was the static gripper), held 29.6 Hz with 0 `dt > dt_max`, and reached 123 / -117 deg/s on lift and 82 / -113 deg/s on elbow. Peak lift current hit 1020 mA briefly on a fast teleop move with zero bus drops; far-end voltage dips (4.1-4.5 V on wrist_roll/gripper) caused no brownouts.
D7.8 (Q3). Raise `max_relative_target` to **20.0** under the **velocity** law; keep **10.0** under the **position** law in `main.py`.
Rationale: under the position law M=10 guards against single-tick IK/perception jumps; under the velocity law `velocity_step` already bounds single ticks to <= 8.4 deg with a 0.12 s ramp. Even at P=32, M=10 still clamped 3.2% of scripted ticks (lead 12.1-15.4 deg); at M=20, clamping dropped to 0.0% across both scripted and live teleop (0 of 1605 live frames), returning M to a pure safety backstop.
D7.9 (Q4). Skip an in-teleop lead limit for now.
Rationale: with P=32 and M=20, max lead stayed at 13.9 deg (< 20 deg) with 0.0% clamping, so a custom record entry point to pass robot state back into `MarkerlessTeleop` is unnecessary. Revisit only if long sessions ever clamp at M=20.
D7.10 (Q5). Record path (`recorded == sent`): rely on P=32 + M=20 keeping clamping at 0% in normal use; do not patch `lerobot 0.5.1` site-packages. Verify 0% clamping during T6 dataset checks.
D7.11 (Q6). Keep set C velocity caps (D2.1) unchanged.
Rationale: at P=32, M=20 the real arm tracked 123 / -117 deg/s on lift (cap 120.2) and -113 deg/s on elbow (cap 126.6), confirming the hardware follows set C once P=16, M=10 stops choking motor duty.

## T7 hand-teleop decisions, 2026-12-11 (Jaime), with rationale
Evidence: docs/research/t7-hand-teleop-decisions.md (questions 1-13), docs/hand-probe-results-2026-12-07.md (incl. the 2026-12-11 roll re-check). Question 2 (orientation DOFs) is D6.4.

D8.1 (Q1). Relative mapping with a clutch, hold-to-move. Implement the clutch with real key-down/key-up state (`pynput` or `GetAsyncKeyState`), not `cv2.waitKey`. Rationale: a latched reference cancels the depth offset b, the 1- vs 2-param fit choice and the 10-13 deg flat-palm roll offset; most surveyed systems (incl. lerobot's phone teleop) do this; cv2.waitKey gives no key-up event.
D8.2 (Q5, layout). Webcam on top of the monitor facing Jaime, unflipped. SO-101 on the desk to his right, facing the same way he faces: robot +x forward (toward the monitor), +z up, +y left, +pan right. Mapping: hand forward (dZ < 0) -> +x; hand up (dv < 0) -> +z; hand right (du < 0 on the unflipped image) -> -y / +pan. Orientation latched relative in SO(3) from a comfortable upright-ish palm facing the webcam. (Checked against the URDF: shoulder_pan's joint frame has rpy (pi, 0, -pi), so its z axis points down and +pan turns toward -y, i.e. right. Verify all signs on hardware at low scale.)
D8.3 (Q6). Cartesian (P1): hand deltas map to (x, y, z) deltas, clamped in (pan range, reach annulus, z floor) so bounds stay simple and well outside the pan singularity; a single 3-D p_des goes into velocity_step. Cylindrical (P2) stays a small swap for a later A/B.
D8.4 (Q7). Fixed per-axis scale, lower on depth (depth is several times noisier per frame), adjustable later; bounded by the reach annulus, pan limits, a z_min table floor and a per-step limit.
D8.5 (Q8). Clutch is a key (left hand) for now; a gesture clutch later. Rationale: most reliable, no conflict with the pinch gripper gesture.
D8.6 (Q9). Gripper: binary, closed while pinched, with hysteresis and debounce; responds only while the clutch is engaged (v1). Rationale: simplest and most robust; releasing the clutch to reposition cannot drop an object.
D8.7 (Q13). Lock to the right hand and ignore others; release after about 0.3 s of wall-clock tracking loss (not a raw frame count, since camera cadence varies 13-16 Hz); re-latch on re-engage.
D8.8 (Q4, measurements). Run, in order: (1) log all 21 image and 21 world landmarks per frame; (2) checkerboard intrinsics at the run resolution plus ruler-measured palm length and width; (3) tilt captures with independently measured angles (inclinometer); (4, trimmed) pinch transitions and partial pinches only (no fist or other-finger-pair clutch gestures, since the clutch is a key); (6) moving captures (depth steps, lateral sweeps). Skip (5) hand jig, (7) side camera, (8) latency for now. Questions 3 (depth method), 10 (pinch band), 11 (depth during gestures) and 12 (filters) wait for these.
D8.9 (measurement-tooling defaults, 2026-12-11). Accepted all defaults for `docs/hand-probe-protocol-v2.md` and `perception/camera_calib.py`: keep flat distance captures in the session; use R1 (horizontal fingers) for inclinometer roll; treat diagonal-tilt roll formula carefully below ~30 deg pitch; store relative angle labels and record camera tilt once; store v2 captures in their own `docs/media/hand_probe/session_*/` folder (gitignored so 20-30 MB raw sessions stay out of git; commit summaries/analysis only); lock focus in both calibration and probe if the webcam driver allows (teleop focus lock deferred to T7 build); fix distortion `k3 = 0` (`cv2.CALIB_FIX_K3`) in calibration.
D8.10 (Q3, depth method, after 2026-12-11 v2 session, `experiments/t7_analysis/analyze_v2_session.py`). Primary relative depth signal: `pnp_frame` (`cv2.solvePnP(..., SOLVEPNP_SQPNP)` matching each frame's own 5 palm `world_landmarks` `(0, 5, 9, 13, 17)` against its 2D image landmarks using the calibrated `K, dist`; Logi C270 is fixed-focus, `fx=647.53, fy=647.48, RMS=0.325 px`). Keep `d3_blend` (3D-tilt-corrected length/width blend, no intrinsics needed) behind a config flag as an A/B fallback.
Rationale: on the 60-capture v2 session, `pnp_frame` achieved 1.66 cm flat LOCO RMSE, held within -1.0 cm even at 75 deg roll (SD 8.2 vs 20.4 fixed PnP and 141.6 `inv2:len`), kept pinch depth shift to +0.39 cm at 50 cm (lowest of all 6 methods; fixed-template PnP shifted +6.8 cm at 70 cm because pinching flexes the MCP arch), kept lateral sweep SD/span to 1.56 / 4.7 cm (vs 3.12 / 11.3 fixed PnP), held pitch drift within ~3-4 cm across 45 deg, and needs no per-user rigid template (scale cancels on clutch latch).
D8.11 (Q10, pinch normaliser, thresholds and debounce). Normaliser: `pinch_px / max(palm_len_px, 1.46 * palm_wid_px)` (`2D/max`). Hysteresis: **close < 0.22**, **open > 0.38**. Debounce: **2 consecutive frames** (~67-90 ms).
Rationale: at 70 cm `pinch_open_d70` dropped to 0.477 (below the earlier provisional 0.50 open threshold); `2D/len` spiked to 8.01 on 75 deg roll; 3D thumb-index mm left only a 1.7 mm gap at 30 cm (closed max 28.0 vs 10 mm partial 29.7). Under `2D/max`, closed sits in 0.100-0.168 across 30-70 cm, 10 mm partial in 0.242-0.296, 20 mm partial in 0.320-0.358, open in 0.477-0.702, and all extreme tilts stay >= 0.396 (zero false closes). Debounce 2 caught 31/31 fast transition edges where debounce 3 missed 8.
D8.12 (Q11, depth during pinch). Freeze depth for **0.15 s (~4 frames)** on each gripper open/close edge.
Rationale: `pnp_frame` already shrinks the closed-minus-open shift to +0.39 cm at 50 cm (+1.3 at 30, +2.9 at 70; 2.2-3.1 cm transition span), and a 0.15 s edge freeze removes the remaining transition twitch at negligible UX cost.
D8.13 (Q12, filtering). Per-axis One Euro on the camera-frame hand signal (sampled on every valid frame, clutched or not, per CLAUDE.md invariant):
- Depth (`cm` units): `min_cutoff = 1.5 Hz`, `beta = 0.05` (measured: static noise 3x lower to 0.04-0.06 cm, slow step lag 88 ms, fast step lag 48-72 ms, overshoot ~0.1 cm).
- Lateral `(u, v)` (`px` units): `min_cutoff = 2.0 Hz`, `beta = 0.005` (measured: static noise 0.14 px, sweep lag 15 ms mean / 0 ms med & fast).
- Orientation (`SO(3)`): One Euro / SLERP at `min_cutoff = 1.0 Hz` plus deadband (~1.5 deg roll, ~1.0 deg pitch).
- Pinch: no low-pass filter (hysteresis + 2-frame debounce only).
- Nothing after IK (velocity law's Kp=10/s and 0.12 s accel ramp already smooth joint output). Moving captures showed 21-31 fps and 1 dropped frame out of 1416 (0.07%).

## Hardware to-do (Jaime)
- Done 2026-12-07: Present_Voltage reads 5.2 to 5.3 V (see Hardware facts).
