# Decisions Jaime has already made (do not re-ask these)

Updated 2026-12-07.

## T3 velocity controller
- Open decision 4 (state after a skipped/stalled tick): reset joint velocity to zero, the arm re-ramps from rest. Keep the current behaviour.
- Open decision 1 (joint limits): DECIDED 2026-12-07, see D1 below. Earlier context: Jaime's default instinct is to stop the joint (clip), but he is interested in Saturation in the Null Space (SNS). Ticket G6 produces the evidence; he decides after.
- Caps for shoulder_pan and wrist_roll: DECIDED 2026-12-07, see D2.1 and D2.2 below. Earlier context: Jaime suspects the c6 demos may have been slower than the arm and other SO-101 operators can go, so caps derived only from c6 may be too low. Ticket G7 produces the evidence.

## Hand-tracking teleop
- A clutch (engage/disengage gesture) is wanted.
- Pinch is the likely gripper gesture, but the full gesture-to-joint mapping must be designed for intuitiveness; not decided.
- The whole-arm pose pipeline stays as a separate branch/source; the hand source is added alongside it.
- Research first, then Jaime decides depth method and mapping. No mapping code before that.

## RDC coursework on the real arm
- Side project: yes in principle. Jaime does the coursework himself over Christmas; agents never touch the coursework. Evaluating the effort to take it to hardware comes later.

## Process
- Research before any design choice; Jaime decides.
- No commits, no attribution lines anywhere.

## Hardware facts (from Jaime, 2026-12-06 22:29)
- Follower servos are STS3215, code ST-3215-C001, the 7.4 V variant (box label: 16.5 kg.cm at 6.0 V, 19.5 kg.cm at 7.4 V; 0.238 s/60 deg at 6.0 V, 0.192 s/60 deg at 7.4 V, i.e. about 252 and 312 deg/s no-load at the output). NOT the 12 V variant, so 12 V community numbers (e.g. PrinceP gravity compensation, mujoco_menagerie#368 sysid) do not transfer directly. Supply voltage actually used and firmware version: not yet checked.

## Open item flagged by Jaime (2026-12-07), important, for later
- The IK is position-only, so the gripper orientation floats (it showed up in the RAI experiment: the jaw tip height depends on the arm shape the IK picks). Hand teleop controlling all degrees of freedom needs orientation in the IK task (the 5-DOF realistic task: position + pitch + roll, yaw coupled to pan). This is Jaime's maths to extend (kinematics/ is his); research options first, then he decides. Workaround used in the RAI experiment: theta_pref_deg set to the captured contact shape.

## T3 decisions, 2026-12-07 (Jaime), with rationale

Status: decided, not yet built. Build items are listed in STATUS.md section 2.

D1. Joint limits: keep (a) clip as the baseline for the hardware A/B. Revisit after G8 and the A/B.
Rationale: in G6, clip reached 20/20 targets and never deadlocks, and it is already written. SNS (c) and null-space avoidance (d) depend on spare degrees of freedom. If orientation rows are added for hand teleop (G8), the task becomes 5-D on 5 joints, no redundancy remains, SNS degrades to uniform scaling (which deadlocks) and (d) has nothing to act on, so building SNS now risks wasted work. Accepted cost: clip breaks the PLAN rule "uniform scaling, never per-joint clipping" on the ticks where a position limit is active.

D2.1. Velocity caps: set C, VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3) deg/s (pan, lift, elbow, wrist_flex, wrist_roll).
Rationale: p95 x 1.2 of the maximum across c6, lerobot/svla_so100_pickplace, lerobot/svla_so100_sorting and StrandsAgents/so101_arm1_fill_trim (change_to_change). Removes the elbow bottleneck: the old 43.4 sat at the careful official demos' p95 and left 31 deg/s for the task after the 12 deg/s null reserve, and uniform scaling made it slow the whole arm. Covers careful and brisk operators while staying near 60% of the estimated 5 V no-load ceiling (about 210 deg/s, a linear estimate, UNVERIFIED). Set D rejected until the supply voltage is read. Accepted cost: higher caps mean a faster lunge on a perception glitch; lerobot max_relative_target stays the backstop. Evidence: docs/research/velocity-caps-evidence.md sections 3 and 5.

D2.2. shoulder_pan and wrist_roll take set C's 79.1 and 44.3 deg/s now.
Rationale: the hand-landmark source is meant to control every degree of freedom of the arm, including shoulder_pan (and wrist_roll once orientation is in the IK task). The 30 deg/s placeholders were below every leader-follower dataset's p95 (pan 42 to 66, roll 29 to 51). These values stay untested until the hand source drives those joints.

D2.3. Keep VEL_ACCEL_RAMP_S = 0.12 s, so a_max scales with the new caps (elbow a_max roughly triples). Review in the hardware A/B; lengthen only if starts and stops look violent.
Rationale: 0.12 s is inside PLAN's 0.10 to 0.15 s range, which was derived independently of the caps; lengthening it adds lag.

D2.4. Cap scripts use the change_to_change estimator.
Rationale: it cancels the 2x hold-then-step inflation that per_tick shows on camera-cadence data, agrees with observed_state within about 10% on c6, and coincides with the other estimators on 30 Hz leader-follower data.

D3.1. dt_max_factor 3.0 -> 2.0, and validate kp * dt_max < 2. Do not enforce v_max * dt_max against max_relative_target.
Rationale: with set C, a 0.1 s tick could step elbow 12.7 deg and lift 12.0 deg, above lerobot's 10 deg max_relative_target, which clips silently so the computed and executed actions differ. At 2.0 the worst step is 8.4 deg (elbow) and 8.0 deg (lift). Accepted cost: ticks of 67 to 100 ms become stalls (velocity reset, re-ramp). Check the stall count (_tel_over) in the hardware A/B and revisit if stalls are frequent. The kp check is the explicit-Euler stability bound (currently 1.0) and uses only teleop-side values. Enforcing against max_relative_target rejected: the teleop cannot see the robot's setting, so it would have to be configured twice.

D3.2. Reset the one-euro filter state (prev_filtered, prev_time) on reconnect, alongside reset_to_park().
Rationale: a reconnect should be a clean start, and every other piece of teleop state is already reset there. Today's effect is small (the first update after a gap is close to pass-through).

D3.3. No switch to disable acceleration limiting. Document that accel_ramp_s = 1e-3 s effectively disables it (allowed per-tick speed change about 33 x v_max at 30 Hz).
Rationale: the only use is a T6 jerk comparison that may never be needed; a config flag is extra surface to maintain.

D3.4. experiments/c6_velocity_caps.py keeps --prearm-min-ticks 10 as the definition of parked.
Rationale: on c6 the leading parked run is 539 frames (episode 0), the other episodes start moving within 1 or 2 frames, and runs of identical actions during motion never exceed 3 ticks, so any value from 4 to 538 gives identical results. 10 ticks (0.33 s) sits inside that gap with margin on both sides. Check the gap again before reusing the default on a new dataset.

## Hardware to-do (Jaime)
- Next time the arm is powered: read Present_Voltage (register 62, units of 0.1 V) to pin the real no-load ceiling. Needed before considering cap set D.
