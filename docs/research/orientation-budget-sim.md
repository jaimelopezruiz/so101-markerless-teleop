# Orientation speed budget under T3: offline simulation (D6.5, with the D6.3 joint-stop check)

Date: 2026-12-11. Evidence for decision D6.5 (speed budget between position and orientation), which is NOT decided. This document does not choose a rule. Nothing in `kinematics/`, `urdf/`, `bridge/`, `tests/`, `main.py` or `lerobot_teleoperator_markerless/` was modified; they are imported read-only. Every number below comes from the scripts in `experiments/orientation_budget/` and their cached JSON in `experiments/orientation_budget/results/` (Linux VM on Jaime's computer, Python 3.10.12, numpy 2.2.6, matplotlib 3.10.9).

## 1. Setup

### 1.1 What is reproduced exactly

`experiments/orientation_budget/obsim.py::Sim.step` is a copy of `bridge.RobotArm.velocity_step` (the T3 law) that calls the bridge's own helpers: `validate_velocity_params`, `_scale_to_box`, `_scale_to_norm`, `kinematics.ik.dls_operator(position_only=True)`, and `RobotArm._apply_joint_limits` (the D1 clip) on a `RobotArm` instance. The dt skip (None, non-finite, non-positive or above `dt_max`, with `qdot_prev` reset), the task error `R^T kp (p_des - p)` with y held at `T_rest[1]`, the accel limiter `a_max = v_max / accel_ramp_s` as one uniform scale on the change of the summed command, the non-finite guards and the clip are the same code in the same order. Parameters are bridge.py's: `VEL_KP = 10/s`, `VEL_K0 = 3/s`, `VEL_NULL_CAP_DPS = 12`, set C `VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3)` deg/s, `VEL_ACCEL_RAMP_S = 0.12 s`, `DLS_LAMBDA = 0.01`, `dt_max = 2/30 s`.

### 1.2 What is added

- **b2 orientation (D6.2).** `qd_ori = N1 . J2+ . kp_ori . e2`, with `N1` from `dls_operator(position_only=True)`, `e_w = log(R^T R_d)` in the body frame, `J2+` a damped inverse with `lam2 = 0.05` and `kp_ori = 10/s` (both the Experiment 5 values in `docs/research/ik-orientation-5dof.md`, not tuned).
- **Mode switch (D6.4).** `none` (no orientation term), `pitch` (`e2 = u_pitch^T e_w`, `J2 = u_pitch^T Jw`, one row), `roll` (same with `u_roll`), `pitch_roll` (`e2 = e_w`, `J2 = Jw`, three rows, as Experiment 5's `b_ch`). `u_pitch = Jw[:,1]/|Jw[:,1]|`, `u_roll = -Jw[:,4]/|Jw[:,4]|`. The single-axis projection (D6.1) is implemented by projecting both the error and the Jacobian rows onto the axis; projecting only the error and keeping the three rows was not run (question 11).
- **Posture term.** `qd_post = Na . k0 (theta_pref - theta)` with `Na = I - Ja+ Ja`, `Ja = [J1; J2]`, damped with the primary `lam`. In mode `none` this is exactly bridge.py's `N . k0 (theta_pref - theta)`. In `pitch` or `roll` one DOF is left for it; in `pitch_roll` about none (the projector is damped, so not exactly none).
- **Secondary term.** `qd_sec = qd_ori + qd_post`. Each budget rule scales `qd_task` and `qd_sec` (each by one scalar, so directions are kept), then sums them; the accel limiter and clip follow unchanged.
- **Saturated-joint mask (D6.3, "clip + mask").** A joint that sits at a URDF limit (within 1e-6 rad) and whose unmasked secondary component pushes further into it is removed from the secondary task: with `W` = diag of free joints, `qd_ori = W N1w (J2 W)+ kp_ori e2`, `N1w = I - (J1 W)+ (J1 W)`, and the posture likewise with `Ja W`. The primary task is not masked; the clip still acts on it.

### 1.3 Budget rules compared

| name | rule | task term scaled into | secondary term scaled into |
|---|---|---|---|
| base12 | baseline (bridge.py today) | `v_max - 12 deg/s` (box) | 2-norm <= 12 deg/s |
| base30 | baseline with a larger scalar cap | `v_max - 30 deg/s` (box) | 2-norm <= 30 deg/s |
| A30, A45 | Option A | full `v_max` (box) | 2-norm <= 30 or 45 deg/s, then the asymmetric headroom `[-v_max - qd1, v_max - qd1]` (box) |
| B1 | Option B, reserve (pan, lift, elbow, wflex, wroll) = (0, 15, 15, 15, 30) deg/s | `v_max - reserve` (box) | reserve (box) |
| B2 | Option B, reserve (0, 20, 20, 20, 35) | `v_max - reserve` | reserve |
| B3 | Option B, reserve (5, 15, 15, 15, 30) | `v_max - reserve` | reserve |
| C10 | Option C, reserve 10 deg/s on every joint | `v_max - 10 deg/s` (box) | the asymmetric headroom after the task term (always contains the 10 deg/s reserve); no 2-norm cap |

B3 is B1 with 5 deg/s on pan. It was added to test what the pan entry of the reserve does (see 3.1). Scenario 5 also runs every non-baseline rule with the posture part alone first scaled to a 12 deg/s 2-norm ("+post12").

### 1.4 What is simplified

- Targets are task-space `(x, z)` with y held at `T_rest[1]`, as in `velocity_step`; no pan target and no 3-D hand position.
- `R_d` is built from joint space (`R_from_joints`): R depends only on pan, the pitch sum and wrist_roll, so a pitch step shifts wrist_flex and a roll step shifts wrist_roll in a copy of the start pose and takes the FK rotation. Every step in scenarios 1 and 2 is therefore exactly reachable in orientation. Reachability of position plus pitch was checked with the closed-form solver of `experiments/ik_orientation/compare_orientation_ik.py` (D6.7 oracle use): the +45 deg pitch step at NEUTRAL is unreachable, so scenario 1 uses -45 deg and reports +45 deg separately as `pitch45unreach`.
- Uniform dt = 1/30 s in scenarios 1, 2, 4 and 5. Scenario 3 uses the jittered cadence of `tests/test_velocity.py` check (e), with the real one-euro filter (`RobotArm.map_target` on a simulated clock), but without `MarkerlessTeleop` and its ready-pose gate: the arm starts armed at PARK. Orientation targets are held between camera frames like the position target and are not filtered.
- No servo model: the commanded pose is the simulated pose (the hardware finding that the command leads the servos is not modelled).

### 1.5 Equivalence checks (`check_equivalence.py`, `results/equivalence.json`)

1. `Sim(base12, mode none)` against `RobotArm.velocity_step` over 864 ticks from PARK: dt None, 260 draws from U[20, 50] ms, a 250 ms stall, exactly `dt_max`, `dt_max x 1.0001`, then 1/30 s; target jumping every 45 ticks across the 20 annulus points. Result: **bit-identical on every tick** (`theta_prev` and `qdot_prev`, max difference 0.0), 3 skipped ticks, 25 clipped ticks, 0 mismatches in `s_task`, `s_null`, `s_acc`.
2. The b2 secondary step (mode `pitch_roll`, `k0 = 0`, caps out of the way) against Experiment 5's `b_ch` formula `J1+ v_des + N1 (J2+ w_des)`, re-typed, at 200 random configurations: max difference 2.8e-14 rad/s.
3. Sanity check, not an equivalence: scenario 3's `none / base12` against `tests/test_velocity.py` check (e) velocity rows, run the same day. Camera 20 Hz, path 0.25 Hz, hold 12 s: jerk RMS 8861 vs 8655 deg/s^3, EE-to-target RMS 26.9 vs 26.8 mm. Hold 1.5 s: 9766 vs 9464, 36.1 vs 36.2 mm. They differ because the test arms through the gate and this harness does not.

### 1.6 Commands

```sh
python3 -m experiments.orientation_budget.check_equivalence
python3 -m experiments.orientation_budget.scenarios --scenario s1 --budget 140   # s2, s3, s5 likewise
python3 -m experiments.orientation_budget.scenarios --scenario s4 --budget 150   # run twice (cached, resumes)
python3 -m experiments.orientation_budget.check_residuals
python3 -m experiments.orientation_budget.summarize      # the tables below
python3 -m experiments.orientation_budget.plots          # docs/media/tests/orientation_budget_*.png
```

Table conventions: "set by" columns count ticks on which that joint (or "norm", the 2-norm cap) set the scale below 1; "never" means the threshold was not reached and held by the end of the run; peak speeds are of the final per-tick command.

## 2. Findings in brief (measured, no ranking)

1. **Pan reserve 0 freezes the whole secondary term in Option B.** Every orientation and posture vector here has a small nonzero pan component, so a uniform box scale against a 0 deg/s pan bound is 0 on every tick: B1 and B2 never move orientation or posture in any scenario (secondary scale set by pan on 100% of ticks). B3 (pan 5 deg/s) behaves like the other rules.
2. **Roll speed is set by wrist_roll.** A +90 deg roll at NEUTRAL settles to 1 deg in 7.47 s (base12), 3.03 s (base30, A30, B3) and 2.13 s (A45, C10); under A45 and C10 wrist_roll runs at its 44.3 deg/s cap and sets the scale. Position excursion 0.02 mm for every rule that moves.
3. **Pitch and pitch_roll leave a residual of 1.6 to 3.7 deg after 12 s in every rule that moves** (base12 in pitch_roll had not converged by 12 s: 18.4 and 21.7 deg). With `k0 = 0` the pitch residual vanishes (0.05 deg at 12 s, 0.00 at 30 s at NEUTRAL), so in pitch mode it is the posture term acting against orientation through the damped projector `Na`. In pitch_roll a 1.5 to 1.8 deg residual stays at 30 s even with `k0 = 0` (b2 stalls slowly).
4. **Option A stalls orientation while position saturates.** In the 318 mm step with both orientation axes, A30 and A45 kept a mean secondary scale of 0.00 on the task-saturated ticks (100% of them below 0.05) and still had 85 / 83 deg of the 98 deg error after 1 s; C10 had 51 deg, base30 and B3 62 and 63 deg. On the teleop-like ramp no rule except base30 saturated the task at all.
5. **A larger scalar cap costs position.** base30 was the slowest to reach 1 mm in the step (1.33 s against 1.03 to 1.13 s) and had the worst cadence tracking with pitch active on the 0.25 Hz paths (EE-to-target RMS 53 to 64 mm, against 30 to 42 mm for the other rules that move, B1 and B2 excluded).
6. **Joint stops (D6.3).** With pitch targets that are unreachable at 12 or 13 of the 20 annulus targets, b2 + clip leaves the EE stationary off target (deadlock: >= 1 mm and < 0.5 deg/s) on up to 12 of 20 targets, with a maximum final error of up to 20.3 mm that grows with the orientation budget (base12 in the pitch + roll set is the exception: 0 deadlocks, because its orientation had not reached a stop in 10 s). Clip + mask reduces the maximum to 1.8 to 4.2 mm and the deadlocks to at most 8, but does not remove them. Without orientation targets, or with roll only, all 20 targets converge (max 0.39 / 0.59 mm) and the mask changes nothing.
7. **Arming transient.** The current 12 deg/s cap gives a 9.07 s settle and 0.114 mm EE excursion (PARK on target). A30 30 deg/s and 4.47 s, A45 45 deg/s and 3.53 s, B3 19.7 deg/s and 6.6 s, C10 (no 2-norm cap) 139 deg/s with lift at its 120.2 deg/s cap and 2.47 s. Capping the posture part separately at 12 deg/s returns every rule to the baseline transient. In pitch and pitch_roll modes the posture settle does not finish in 20 s and the pitch drifts up to about 9 deg.

## 3. Scenario results

### 3.1 Scenario 1: orientation steps at a fixed position

Starts: NEUTRAL (EE (0.300, 0.299) m, pitch -7.1 deg) and "forward" `[0, 10, 0, 35, 0]` deg (EE (0.357, 0.086) m, pitch 45 deg). Steps: +90 deg roll (mode roll), -45 deg pitch (mode pitch), both (mode pitch_roll); and +45 deg pitch at NEUTRAL (`pitch45unreach`, unreachable per the closed form). Position target held at the start EE; 12 s.

![Scenario 1](../media/tests/orientation_budget_s1_steps.png)

**neutral, roll90** (mode roll, d_pitch +0 deg, d_roll +90 deg, initial error 90.0 deg)

| rule | t 5 deg (s) | t 1 deg (s) | err at 12 s (deg) | pos exc max (mm) | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak posture (deg/s) | secondary scale set by (ticks) | task scale set by | accel scale set by |
|---|---|---|---|---|---|---|---|---|---|
| base12 | 7.13 | 7.47 | 0.00 | 0.02 | 0 / 0 / 0 / 0 / 12 | 0.1 | norm 223 | - | - |
| base30 | 2.87 | 3.03 | 0.00 | 0.02 | 1 / 0 / 1 / 1 / 30 | 0.1 | norm 88 | - | wroll 2 |
| A30 | 2.87 | 3.03 | 0.00 | 0.02 | 1 / 0 / 1 / 1 / 30 | 0.1 | norm 88 | - | wroll 2 |
| A45 | 2.00 | 2.13 | 0.00 | 0.02 | 1 / 0 / 1 / 1 / 44 | 0.1 | wroll 60 | - | wroll 3 |
| B1 | never | never | 90.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B2 | never | never | 90.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B3 | 2.87 | 3.03 | 0.00 | 0.02 | 1 / 0 / 1 / 1 / 30 | 0.1 | wroll 88 | - | wroll 2 |
| C10 | 2.00 | 2.13 | 0.00 | 0.02 | 1 / 0 / 1 / 1 / 44 | 0.1 | wroll 60 | - | wroll 3 |

**neutral, pitch45** (mode pitch, d_pitch -45 deg, d_roll +0 deg, initial error 45.0 deg)

| rule | t 5 deg (s) | t 1 deg (s) | err at 12 s (deg) | pos exc max (mm) | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak posture (deg/s) | secondary scale set by (ticks) | task scale set by | accel scale set by |
|---|---|---|---|---|---|---|---|---|---|
| base12 | 8.93 | never | 2.17 | 0.50 | 0 / 6 / 7 / 11 / 0 | 2.9 | norm 217 | - | - |
| base30 | 5.17 | never | 1.64 | 0.50 | 0 / 8 / 18 / 28 / 0 | 2.9 | norm 56 | - | wflex 1 |
| A30 | 5.17 | never | 1.64 | 0.50 | 0 / 8 / 18 / 28 / 0 | 2.9 | norm 56 | - | wflex 1 |
| A45 | 4.67 | never | 1.62 | 0.50 | 0 / 9 / 27 / 39 / 0 | 2.9 | norm 19 | - | wflex 1 |
| B1 | never | never | 45.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B2 | never | never | 45.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B3 | 6.93 | never | 1.76 | 0.50 | 0 / 7 / 12 / 15 / 0 | 2.9 | wflex 138 | - | - |
| C10 | 4.63 | never | 1.62 | 0.50 | 0 / 10 / 32 / 42 / 0 | 2.9 | - | - | wflex 2 |

**neutral, both** (mode pitch_roll, d_pitch -45 deg, d_roll +90 deg, initial error 98.4 deg)

| rule | t 5 deg (s) | t 1 deg (s) | err at 12 s (deg) | pos exc max (mm) | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak posture (deg/s) | secondary scale set by (ticks) | task scale set by | accel scale set by |
|---|---|---|---|---|---|---|---|---|---|
| base12 | never | never | 18.39 | 0.20 | 0 / 5 / 6 / 11 / 12 | 1.1 | norm 360 | - | - |
| base30 | 7.87 | never | 2.46 | 0.51 | 1 / 9 / 15 / 28 / 30 | 2.9 | norm 133 | - | wroll 2 |
| A30 | 7.87 | never | 2.46 | 0.51 | 1 / 9 / 15 / 28 / 30 | 2.9 | norm 133 | - | wroll 2 |
| A45 | 6.53 | never | 2.36 | 0.51 | 1 / 9 / 22 / 40 / 44 | 2.9 | wroll 40, norm 33 | - | wroll 3 |
| B1 | never | never | 98.42 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B2 | never | never | 98.42 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B3 | 9.33 | never | 2.76 | 0.51 | 1 / 8 / 11 / 15 / 30 | 2.9 | wflex 124, wroll 82 | - | wroll 2 |
| C10 | 6.43 | never | 2.35 | 0.51 | 1 / 9 / 29 / 43 / 44 | 2.9 | wroll 60 | - | wroll 4 |

**neutral, pitch45unreach** (mode pitch, d_pitch +45 deg, d_roll +0 deg, initial error 45.0 deg)

| rule | t 5 deg (s) | t 1 deg (s) | err at 12 s (deg) | pos exc max (mm) | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak posture (deg/s) | secondary scale set by (ticks) | task scale set by | accel scale set by |
|---|---|---|---|---|---|---|---|---|---|
| base12 | never | never | 25.19 | 1.01 | 0 / 4 / 8 / 9 / 0 | 16.3 | norm 143 | - | - |
| base30 | never | never | 25.19 | 1.01 | 0 / 10 / 21 / 23 / 0 | 16.3 | norm 34 | - | wflex 1 |
| A30 | never | never | 25.19 | 1.01 | 0 / 10 / 21 / 23 / 0 | 16.3 | norm 34 | - | wflex 1 |
| A45 | never | never | 25.19 | 1.01 | 0 / 12 / 29 / 35 / 0 | 16.3 | norm 9 | - | wflex 1 |
| B1 | never | never | 45.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B2 | never | never | 45.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B3 | never | never | 25.19 | 1.01 | 0 / 8 / 16 / 15 / 0 | 16.3 | wflex 62 | - | - |
| C10 | never | never | 25.19 | 1.01 | 0 / 12 / 32 / 40 / 0 | 16.3 | - | - | wflex 2 |

**forward, roll90** (mode roll, d_pitch +0 deg, d_roll +90 deg, initial error 90.0 deg)

| rule | t 5 deg (s) | t 1 deg (s) | err at 12 s (deg) | pos exc max (mm) | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak posture (deg/s) | secondary scale set by (ticks) | task scale set by | accel scale set by |
|---|---|---|---|---|---|---|---|---|---|
| base12 | 7.27 | 7.70 | 0.01 | 0.18 | 0 / 2 / 6 / 7 / 12 | 9.9 | norm 232 | - | - |
| base30 | 2.93 | 3.17 | 0.01 | 0.18 | 1 / 4 / 12 / 14 / 30 | 18.3 | norm 90 | - | wroll 2 |
| A30 | 2.93 | 3.17 | 0.01 | 0.18 | 1 / 4 / 12 / 14 / 30 | 18.3 | norm 90 | - | wroll 2 |
| A45 | 2.00 | 2.20 | 0.01 | 0.18 | 1 / 5 / 15 / 18 / 44 | 23.9 | norm 47, wroll 13 | - | wroll 3 |
| B1 | never | never | 90.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B2 | never | never | 90.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B3 | 2.83 | 3.03 | 0.01 | 0.18 | 1 / 4 / 13 / 15 / 30 | 20.1 | wroll 86 | - | wroll 2 |
| C10 | 1.97 | 2.17 | 0.01 | 0.18 | 1 / 6 / 16 / 18 / 44 | 24.9 | wroll 58 | - | wroll 3 |

**forward, pitch45** (mode pitch, d_pitch -45 deg, d_roll +0 deg, initial error 45.0 deg)

| rule | t 5 deg (s) | t 1 deg (s) | err at 12 s (deg) | pos exc max (mm) | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak posture (deg/s) | secondary scale set by (ticks) | task scale set by | accel scale set by |
|---|---|---|---|---|---|---|---|---|---|
| base12 | 9.53 | never | 3.15 | 0.54 | 0 / 4 / 8 / 11 / 0 | 3.3 | norm 222 | - | - |
| base30 | 5.63 | never | 2.59 | 0.54 | 0 / 9 / 20 / 27 / 0 | 3.4 | norm 59 | - | wflex 1 |
| A30 | 5.63 | never | 2.59 | 0.54 | 0 / 9 / 20 / 27 / 0 | 3.4 | norm 59 | - | wflex 1 |
| A45 | 5.13 | never | 2.57 | 0.54 | 0 / 14 / 30 / 35 / 0 | 3.4 | norm 18 | - | wflex 1 |
| B1 | never | never | 45.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B2 | never | never | 45.00 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B3 | 7.17 | never | 2.69 | 0.54 | 0 / 7 / 15 / 15 / 0 | 3.4 | wflex 136 | - | - |
| C10 | 5.07 | never | 2.57 | 0.54 | 0 / 16 / 34 / 36 / 0 | 3.4 | - | - | wflex 1 |

**forward, both** (mode pitch_roll, d_pitch -45 deg, d_roll +90 deg, initial error 98.4 deg)

| rule | t 5 deg (s) | t 1 deg (s) | err at 12 s (deg) | pos exc max (mm) | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak posture (deg/s) | secondary scale set by (ticks) | task scale set by | accel scale set by |
|---|---|---|---|---|---|---|---|---|---|
| base12 | never | never | 21.69 | 0.14 | 0 / 3 / 7 / 11 / 12 | 0.7 | norm 360 | - | - |
| base30 | 8.67 | never | 3.27 | 0.56 | 1 / 7 / 18 / 28 / 30 | 3.5 | norm 142 | - | wroll 2 |
| A30 | 8.67 | never | 3.27 | 0.56 | 1 / 7 / 18 / 28 / 30 | 3.5 | norm 142 | - | wroll 2 |
| A45 | 7.27 | never | 3.10 | 0.56 | 1 / 10 / 27 / 37 / 44 | 3.5 | wroll 48, norm 29 | - | wroll 3 |
| B1 | never | never | 98.42 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B2 | never | never | 98.42 | 0.00 | 0 / 0 / 0 / 0 / 0 | 0.0 | pan 360 | - | - |
| B3 | 10.13 | never | 3.66 | 0.56 | 1 / 6 / 14 / 15 / 30 | 3.5 | wflex 130, wroll 86 | - | wroll 2 |
| C10 | 7.20 | never | 3.10 | 0.56 | 1 / 13 / 33 / 39 / 44 | 3.5 | wroll 61 | - | wroll 6 |

Notes:
- Posture shares the budget only where it has work to do. At NEUTRAL (`theta = theta_pref`) the posture part stays below 0.1 deg/s in roll mode. At the forward start the posture is far from `theta_pref`, and in roll mode its in-plane DOF is free: the posture part averages 2.0 deg/s over the first 2 s under base12 (peak 9.9) and 11.0 to 11.4 deg/s under A45 and C10 (peak 23.9 to 24.9), while the pitch drifts from 45 to 37.4 deg (pitch floats in roll mode). Under base12 both parts share the one 12 deg/s 2-norm.
- In roll mode the full SO(3) error at NEUTRAL ends at 2.66 deg although the roll error is 0.00 deg: pitch moved from -7.1 to -5.1 deg.
- Residual check (`check_residuals.py`, `results/residual_checks.json`; A45, 30 s, error at 12 s / 30 s): NEUTRAL pitch 1.62 / 1.57 deg with `k0 = 3`, 0.05 / 0.00 with `k0 = 0`; forward pitch 2.57 / 2.52 vs 0.09 / 0.00; NEUTRAL pitch_roll 2.36 / 2.27 vs 1.76 / 1.76; forward pitch_roll 3.10 / 2.96 vs 1.47 / 1.45.
- `pitch45unreach`: every rule that moves stops at 25.19 deg with 1.01 mm excursion. With `k0 = 0` (same script) it stops at 20.5 deg with the elbow at -71.6 deg, near the stretched-elbow configuration (-73.82 deg), where the smallest singular value of `[J1; u_pitch^T Jw]` is 0.0019 (0.033 at the `k0 = 3` stopping pose).

### 3.2 Scenario 2: large reach with simultaneous orientation

From NEUTRAL to r = 0.315 m at -40 deg (318 mm away), with -45 deg pitch, +90 deg roll, both, or none. Profiles: step (target jumps at t = 0) and ramp (raised cosine over 1.5 s for position and orientation together). 10 s. Position error is measured against the target commanded on that tick. "Mean orientation-term speed on those" is the 2-norm of the scaled orientation part on task-saturated ticks; the orientation error itself also changes on those ticks because moving the position moves the wrist.

![Scenario 2](../media/tests/orientation_budget_s2_combined.png)

**step, none**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by |
|---|---|---|---|---|---|---|
| base12 | 50.5 | 318.0 | 1.10 | 0.24 | 24 | wflex 20, lift 4 |
| base30 | 58.8 | 318.0 | 1.33 | 0.24 | 32 | wflex 28, lift 4 |
| A30 | 47.8 | 318.0 | 1.03 | 0.24 | 23 | wflex 19, lift 4 |
| A45 | 47.8 | 318.0 | 1.03 | 0.24 | 23 | wflex 19, lift 4 |
| B1 | 51.6 | 318.0 | 1.10 | 0.00 | 25 | wflex 21, lift 4 |
| B2 | 53.5 | 318.0 | 1.13 | 0.00 | 27 | wflex 23, lift 4 |
| B3 | 51.6 | 318.0 | 1.10 | 0.24 | 25 | wflex 21, lift 4 |
| C10 | 49.8 | 318.0 | 1.07 | 0.24 | 23 | wflex 19, lift 4 |

**step, roll90**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by | t ori 5 deg (s) | t ori 1 deg (s) | ori err at 1 s (deg) | ori err 10 s (deg) | task-saturated ticks | mean s_sec on those | share s_sec < 0.05 | mean orientation-term speed on those (deg/s) | secondary scale set by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | 50.5 | 318.0 | 1.07 | 0.23 | 24 | wflex 20, lift 4 | 7.00 | 7.43 | 69.2 | 0.05 | 24 | 0.02 | 1.00 | 12.0 | norm 218 |
| base30 | 59.6 | 318.8 | 1.30 | 0.23 | 32 | wflex 27, lift 5 | 2.83 | 3.13 | 53.8 | 0.05 | 32 | 0.06 | 0.44 | 30.0 | norm 84 |
| A30 | 48.2 | 318.0 | 1.03 | 0.23 | 23 | wflex 19, lift 3, elbow 1 | 3.10 | 3.40 | 61.0 | 0.05 | 23 | 0.04 | 0.48 | 20.9 | norm 86, wflex 4, lift 3 |
| A45 | 48.0 | 318.0 | 1.03 | 0.23 | 23 | wflex 19, lift 4 | 2.30 | 2.60 | 55.3 | 0.05 | 23 | 0.06 | 0.39 | 26.8 | wroll 57, wflex 5, lift 4 |
| B1 | 51.6 | 318.0 | 1.10 | 0.00 | 25 | wflex 21, lift 4 | never | never | 79.6 | 79.58 | 25 | 0.00 | 1.00 | 0.0 | pan 300 |
| B2 | 53.5 | 318.0 | 1.13 | 0.00 | 27 | wflex 23, lift 4 | never | never | 79.6 | 79.56 | 27 | 0.00 | 1.00 | 0.0 | pan 300 |
| B3 | 51.6 | 318.0 | 1.10 | 0.23 | 25 | wflex 21, lift 4 | 2.80 | 3.13 | 53.5 | 0.05 | 25 | 0.06 | 0.44 | 30.0 | wroll 84 |
| C10 | 50.9 | 318.6 | 1.07 | 0.23 | 24 | wflex 20, lift 4 | 1.97 | 2.27 | 41.8 | 0.05 | 24 | 0.09 | 0.00 | 43.9 | wroll 56 |

**step, pitch45**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by | t ori 5 deg (s) | t ori 1 deg (s) | ori err at 1 s (deg) | ori err 10 s (deg) | task-saturated ticks | mean s_sec on those | share s_sec < 0.05 | mean orientation-term speed on those (deg/s) | secondary scale set by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | 51.4 | 318.6 | 1.13 | 0.44 | 26 | wflex 23, lift 3 | 4.27 | never | 18.1 | 2.02 | 26 | 0.53 | 0.00 | 11.3 | norm 79 |
| base30 | 60.6 | 319.5 | 1.37 | 0.44 | 33 | wflex 29, lift 4 | 3.97 | never | 17.7 | 2.01 | 33 | 0.91 | 0.00 | 20.9 | norm 9 |
| A30 | 47.8 | 318.0 | 1.03 | 0.44 | 23 | wflex 19, lift 4 | 3.60 | never | 16.8 | 1.99 | 23 | 0.04 | 0.96 | 0.2 | wflex 20, lift 3 |
| A45 | 47.8 | 318.0 | 1.03 | 0.44 | 23 | wflex 19, lift 4 | 3.60 | never | 16.8 | 1.99 | 23 | 0.04 | 0.96 | 0.2 | wflex 20, lift 3 |
| B1 | 51.6 | 318.0 | 1.10 | 0.00 | 25 | wflex 21, lift 4 | never | never | 19.2 | 19.25 | 25 | 0.00 | 1.00 | 0.0 | pan 300 |
| B2 | 53.5 | 318.0 | 1.13 | 0.00 | 27 | wflex 23, lift 4 | never | never | 19.1 | 19.31 | 27 | 0.00 | 1.00 | 0.0 | pan 300 |
| B3 | 52.8 | 318.9 | 1.13 | 0.44 | 26 | wflex 22, lift 4 | 3.77 | never | 17.7 | 2.00 | 26 | 0.80 | 0.00 | 18.1 | wflex 38 |
| C10 | 50.9 | 318.6 | 1.13 | 0.44 | 26 | wflex 22, lift 4 | 3.67 | never | 17.5 | 1.99 | 26 | 0.59 | 0.00 | 13.4 | wflex 21 |

**step, both**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by | t ori 5 deg (s) | t ori 1 deg (s) | ori err at 1 s (deg) | ori err 10 s (deg) | task-saturated ticks | mean s_sec on those | share s_sec < 0.05 | mean orientation-term speed on those (deg/s) | secondary scale set by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | 50.5 | 318.0 | 1.07 | 0.40 | 24 | wflex 20, lift 4 | never | never | 80.0 | 7.16 | 24 | 0.01 | 1.00 | 12.0 | norm 276 |
| base30 | 59.6 | 318.8 | 1.30 | 0.47 | 32 | wflex 27, lift 5 | 6.13 | never | 62.4 | 2.98 | 32 | 0.04 | 1.00 | 30.0 | norm 91 |
| A30 | 47.8 | 318.0 | 1.00 | 0.47 | 23 | wflex 19, lift 4 | 6.77 | never | 84.9 | 3.08 | 23 | 0.00 | 1.00 | 1.3 | norm 91, wflex 19, lift 3 |
| A45 | 47.8 | 318.0 | 0.93 | 0.47 | 23 | wflex 19, lift 4 | 5.83 | never | 82.6 | 2.95 | 23 | 0.00 | 1.00 | 1.9 | wroll 56, wflex 19, norm 5, lift 3 |
| B1 | 51.6 | 318.0 | 1.10 | 0.00 | 25 | wflex 21, lift 4 | never | never | 91.6 | 91.61 | 25 | 0.00 | 1.00 | 0.0 | pan 300 |
| B2 | 53.5 | 318.0 | 1.13 | 0.00 | 27 | wflex 23, lift 4 | never | never | 91.6 | 91.62 | 27 | 0.00 | 1.00 | 0.0 | pan 300 |
| B3 | 51.7 | 318.1 | 1.10 | 0.47 | 25 | wflex 21, lift 4 | 6.17 | never | 62.8 | 2.99 | 25 | 0.04 | 1.00 | 30.0 | wroll 88, wflex 23 |
| C10 | 50.9 | 318.6 | 1.07 | 0.47 | 25 | wflex 21, lift 4 | 5.13 | never | 50.5 | 2.90 | 25 | 0.06 | 0.08 | 43.9 | wroll 60 |

**ramp, none**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by |
|---|---|---|---|---|---|---|
| base12 | 6.1 | 22.3 | 1.67 | 0.24 | 0 | - |
| base30 | 6.7 | 23.2 | 1.70 | 0.24 | 12 | wflex 12 |
| A30 | 6.1 | 22.3 | 1.67 | 0.24 | 0 | - |
| A45 | 6.1 | 22.3 | 1.67 | 0.24 | 0 | - |
| B1 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - |
| B2 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - |
| B3 | 6.1 | 22.3 | 1.67 | 0.24 | 0 | - |
| C10 | 6.1 | 22.3 | 1.67 | 0.24 | 0 | - |

**ramp, roll90**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by | t ori 5 deg (s) | t ori 1 deg (s) | ori err at 1 s (deg) | ori err 10 s (deg) | task-saturated ticks | mean s_sec on those | share s_sec < 0.05 | mean orientation-term speed on those (deg/s) | secondary scale set by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | 6.1 | 22.2 | 1.67 | 0.23 | 0 | - | 7.07 | 7.47 | 52.9 | 0.05 | 0 | n/a | n/a | n/a | norm 216 |
| base30 | 6.6 | 23.0 | 1.67 | 0.23 | 12 | wflex 12 | 2.93 | 3.23 | 39.3 | 0.05 | 12 | 0.11 | 0.00 | 30.0 | norm 80 |
| A30 | 6.1 | 22.2 | 1.67 | 0.23 | 0 | - | 2.93 | 3.27 | 39.3 | 0.05 | 0 | n/a | n/a | n/a | norm 80 |
| A45 | 6.1 | 22.2 | 1.67 | 0.23 | 0 | - | 2.10 | 2.40 | 29.7 | 0.05 | 0 | n/a | n/a | n/a | wroll 51 |
| B1 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - | never | never | 63.0 | 79.46 | 0 | n/a | n/a | n/a | pan 299 |
| B2 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - | never | never | 63.0 | 79.46 | 0 | n/a | n/a | n/a | pan 299 |
| B3 | 6.1 | 22.2 | 1.67 | 0.23 | 0 | - | 2.93 | 3.23 | 39.3 | 0.05 | 0 | n/a | n/a | n/a | wroll 80 |
| C10 | 6.1 | 22.2 | 1.67 | 0.23 | 0 | - | 2.10 | 2.40 | 29.7 | 0.05 | 0 | n/a | n/a | n/a | wroll 51 |

**ramp, pitch45**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by | t ori 5 deg (s) | t ori 1 deg (s) | ori err at 1 s (deg) | ori err 10 s (deg) | task-saturated ticks | mean s_sec on those | share s_sec < 0.05 | mean orientation-term speed on those (deg/s) | secondary scale set by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | 6.1 | 22.3 | 1.67 | 0.44 | 0 | - | 4.40 | never | 14.1 | 2.03 | 0 | n/a | n/a | n/a | norm 62 |
| base30 | 6.4 | 22.3 | 1.70 | 0.44 | 10 | wflex 9, lift 1 | 3.90 | never | 13.8 | 2.00 | 10 | 1.00 | 0.00 | 19.0 | - |
| A30 | 6.1 | 22.3 | 1.70 | 0.44 | 0 | - | 3.87 | never | 13.8 | 2.00 | 0 | n/a | n/a | n/a | - |
| A45 | 6.1 | 22.3 | 1.70 | 0.44 | 0 | - | 3.87 | never | 13.8 | 2.00 | 0 | n/a | n/a | n/a | - |
| B1 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - | never | never | 15.9 | 19.61 | 0 | n/a | n/a | n/a | pan 299 |
| B2 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - | never | never | 15.9 | 19.61 | 0 | n/a | n/a | n/a | pan 299 |
| B3 | 6.1 | 22.3 | 1.70 | 0.44 | 0 | - | 3.90 | never | 13.8 | 2.00 | 0 | n/a | n/a | n/a | wflex 14 |
| C10 | 6.1 | 22.3 | 1.70 | 0.44 | 0 | - | 3.87 | never | 13.8 | 2.00 | 0 | n/a | n/a | n/a | - |

**ramp, both**

| rule | pos track RMS (mm) | pos track max (mm) | t pos 1 mm (s) | pos err 10 s (mm) | task-scaled ticks | task scale set by | t ori 5 deg (s) | t ori 1 deg (s) | ori err at 1 s (deg) | ori err 10 s (deg) | task-saturated ticks | mean s_sec on those | share s_sec < 0.05 | mean orientation-term speed on those (deg/s) | secondary scale set by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | 6.1 | 22.2 | 1.67 | 0.40 | 0 | - | never | never | 58.5 | 7.59 | 0 | n/a | n/a | n/a | norm 276 |
| base30 | 6.6 | 22.8 | 1.67 | 0.47 | 11 | wflex 11 | 6.23 | never | 44.6 | 3.00 | 11 | 0.05 | 0.27 | 30.0 | norm 87 |
| A30 | 6.1 | 22.2 | 1.67 | 0.47 | 0 | - | 6.23 | never | 44.6 | 3.00 | 0 | n/a | n/a | n/a | norm 87 |
| A45 | 6.1 | 22.3 | 1.67 | 0.47 | 0 | - | 5.33 | never | 35.2 | 2.91 | 0 | n/a | n/a | n/a | wroll 50, norm 6 |
| B1 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - | never | never | 69.1 | 91.67 | 0 | n/a | n/a | n/a | pan 299 |
| B2 | 6.1 | 22.2 | 1.67 | 0.00 | 0 | - | never | never | 69.1 | 91.67 | 0 | n/a | n/a | n/a | pan 299 |
| B3 | 6.1 | 22.2 | 1.67 | 0.47 | 0 | - | 6.33 | never | 44.6 | 3.01 | 0 | n/a | n/a | n/a | wroll 84, wflex 24 |
| C10 | 6.1 | 22.3 | 1.67 | 0.47 | 0 | - | 5.33 | never | 35.2 | 2.91 | 0 | n/a | n/a | n/a | wroll 55 |

Notes:
- Without posture motion (B1, B2) the final position error is 0.00 mm; every rule whose posture term acts ends at 0.23 to 0.47 mm (a steady balance between the posture term and the task term, as in scenario 5's 0.45 deg/s residual secondary speed).
- No rule reached 1 deg in pitch or pitch_roll within 10 s (residual 2.0 deg pitch, 2.9 to 3.1 deg pitch_roll; base12 7.2 to 7.6 deg in pitch_roll).

### 3.3 Scenario 3: perception cadence

As `tests/test_velocity.py` check (e): free-running camera at 20 or 15 Hz (period jitter U[0.8, 1.2]), control at 1/30 s with 2 ms normal jitter, operator path radius 0.206 -> 0.29 m and angle -69 -> -15 deg as a raised cosine at 0.25 or 0.125 Hz, after a 12 s or 1.5 s hold at PARK. Orientation path on the same raised cosine: +90 deg roll and -30 deg pitch from PARK's orientation, sampled at camera frames. Scored over the moving span (from hold + 0.4 s). Orientation RMS is the mode-projected error of the command against the true (unsampled) operator orientation.

**cam20_f0.25_h12**

| mode | rule | jerk RMS lift/elbow/wflex (deg/s^3) | jerk RMS all 5 | hold ticks (%) | EE-to-target RMS (mm) | ori RMS (deg) | ori max (deg) | peak qd per joint (deg/s) |
|---|---|---|---|---|---|---|---|---|
| none | base12 | 8861 | 6863 | 0.0 | 26.9 | - | - | 0 / 12 / 35 / 35 / 0 |
| none | base30 | 8497 | 6581 | 0.0 | 27.1 | - | - | 0 / 11 / 35 / 33 / 0 |
| none | A30 | 8861 | 6863 | 0.0 | 26.9 | - | - | 0 / 12 / 35 / 35 / 0 |
| none | A45 | 8861 | 6863 | 0.0 | 26.9 | - | - | 0 / 12 / 35 / 35 / 0 |
| none | B1 | 9863 | 7640 | 0.0 | 49.6 | - | - | 0 / 105 / 112 / 49 / 0 |
| none | B2 | 9639 | 7467 | 0.0 | 54.5 | - | - | 0 / 100 / 107 / 44 / 0 |
| none | B3 | 8861 | 6863 | 0.0 | 26.9 | - | - | 0 / 12 / 35 / 35 / 0 |
| none | C10 | 8861 | 6863 | 0.0 | 26.9 | - | - | 0 / 12 / 35 / 35 / 0 |
| roll | base12 | 8945 | 6963 | 0.0 | 27.0 | 37.4 | 68.2 | 2 / 11 / 33 / 37 / 13 |
| roll | base30 | 8314 | 6501 | 0.0 | 27.2 | 26.8 | 41.5 | 3 / 9 / 33 / 33 / 31 |
| roll | A30 | 8694 | 6793 | 0.0 | 27.0 | 26.8 | 41.5 | 3 / 10 / 33 / 36 / 31 |
| roll | A45 | 8792 | 7079 | 0.0 | 27.0 | 17.0 | 26.1 | 3 / 10 / 33 / 35 / 44 |
| roll | B1 | 9863 | 7640 | 0.0 | 49.6 | 53.9 | 88.8 | 0 / 105 / 112 / 49 / 0 |
| roll | B2 | 9639 | 7467 | 0.0 | 54.5 | 53.9 | 88.9 | 0 / 100 / 107 / 44 / 0 |
| roll | B3 | 8693 | 6787 | 0.0 | 27.0 | 26.7 | 41.4 | 3 / 10 / 33 / 36 / 31 |
| roll | C10 | 8792 | 7079 | 0.0 | 27.0 | 17.0 | 26.1 | 3 / 10 / 33 / 35 / 44 |
| pitch | base12 | 9871 | 7646 | 0.0 | 33.0 | 10.1 | 16.7 | 0 / 98 / 118 / 57 / 0 |
| pitch | base30 | 6805 | 5271 | 0.0 | 53.2 | 9.6 | 15.8 | 0 / 66 / 99 / 41 / 0 |
| pitch | A30 | 10316 | 7991 | 0.0 | 30.3 | 9.9 | 16.3 | 0 / 120 / 127 / 64 / 0 |
| pitch | A45 | 10316 | 7991 | 0.0 | 30.3 | 9.9 | 16.3 | 0 / 120 / 127 / 64 / 0 |
| pitch | B1 | 9863 | 7640 | 0.0 | 49.6 | 14.2 | 27.2 | 0 / 105 / 112 / 49 / 0 |
| pitch | B2 | 9639 | 7467 | 0.0 | 54.5 | 14.1 | 26.0 | 0 / 100 / 107 / 44 / 0 |
| pitch | B3 | 9443 | 7315 | 0.0 | 34.9 | 9.9 | 16.1 | 0 / 91 / 115 / 54 / 0 |
| pitch | C10 | 9601 | 7437 | 0.0 | 32.1 | 9.9 | 16.1 | 0 / 102 / 119 / 59 / 0 |
| pitch_roll | base12 | 10088 | 7845 | 0.0 | 40.3 | 38.8 | 68.8 | 2 / 99 / 115 / 55 / 14 |
| pitch_roll | base30 | 7227 | 5639 | 0.0 | 59.2 | 28.0 | 38.8 | 2 / 73 / 97 / 37 / 31 |
| pitch_roll | A30 | 10273 | 8099 | 0.0 | 31.9 | 34.5 | 56.1 | 3 / 120 / 127 / 64 / 32 |
| pitch_roll | A45 | 10464 | 8234 | 0.0 | 31.3 | 27.6 | 44.8 | 3 / 120 / 127 / 64 / 44 |
| pitch_roll | B1 | 9863 | 7640 | 0.0 | 49.6 | 56.6 | 93.4 | 0 / 105 / 112 / 49 / 0 |
| pitch_roll | B2 | 9639 | 7467 | 0.0 | 54.5 | 56.6 | 94.1 | 0 / 100 / 107 / 44 / 0 |
| pitch_roll | B3 | 9079 | 7072 | 0.0 | 38.8 | 28.4 | 40.3 | 3 / 95 / 112 / 50 / 32 |
| pitch_roll | C10 | 10081 | 7901 | 0.0 | 32.8 | 19.5 | 27.9 | 3 / 109 / 117 / 58 / 44 |

**cam15_f0.25_h12**

| mode | rule | jerk RMS lift/elbow/wflex (deg/s^3) | jerk RMS all 5 | hold ticks (%) | EE-to-target RMS (mm) | ori RMS (deg) | ori max (deg) | peak qd per joint (deg/s) |
|---|---|---|---|---|---|---|---|---|
| none | base12 | 12364 | 9577 | 0.0 | 28.2 | - | - | 0 / 13 / 39 / 37 / 0 |
| none | base30 | 10503 | 8136 | 0.0 | 28.6 | - | - | 0 / 12 / 38 / 34 / 0 |
| none | A30 | 12364 | 9577 | 0.0 | 28.2 | - | - | 0 / 13 / 39 / 37 / 0 |
| none | A45 | 12364 | 9577 | 0.0 | 28.2 | - | - | 0 / 13 / 39 / 37 / 0 |
| none | B1 | 13625 | 10554 | 0.0 | 50.3 | - | - | 0 / 105 / 112 / 49 / 0 |
| none | B2 | 12822 | 9932 | 0.0 | 55.3 | - | - | 0 / 100 / 107 / 44 / 0 |
| none | B3 | 12364 | 9577 | 0.0 | 28.2 | - | - | 0 / 13 / 39 / 37 / 0 |
| none | C10 | 12364 | 9577 | 0.0 | 28.2 | - | - | 0 / 13 / 39 / 37 / 0 |
| roll | base12 | 12261 | 9535 | 0.0 | 28.3 | 37.4 | 68.3 | 2 / 13 / 36 / 41 / 13 |
| roll | base30 | 9989 | 7820 | 0.0 | 28.8 | 27.0 | 42.0 | 3 / 10 / 35 / 34 / 31 |
| roll | A30 | 11959 | 9333 | 0.0 | 28.3 | 27.0 | 42.0 | 3 / 11 / 36 / 38 / 32 |
| roll | A45 | 12152 | 9668 | 0.0 | 28.3 | 17.8 | 27.1 | 3 / 11 / 36 / 37 / 44 |
| roll | B1 | 13625 | 10554 | 0.0 | 50.3 | 53.7 | 88.8 | 0 / 105 / 112 / 49 / 0 |
| roll | B2 | 12822 | 9932 | 0.0 | 55.3 | 53.7 | 88.9 | 0 / 100 / 107 / 44 / 0 |
| roll | B3 | 11920 | 9303 | 0.0 | 28.4 | 27.1 | 41.9 | 3 / 11 / 36 / 38 / 32 |
| roll | C10 | 12152 | 9668 | 0.0 | 28.3 | 17.8 | 27.1 | 3 / 11 / 36 / 37 / 44 |
| pitch | base12 | 13379 | 10363 | 0.0 | 34.3 | 10.0 | 16.7 | 0 / 96 / 118 / 57 / 0 |
| pitch | base30 | 8586 | 6651 | 0.0 | 53.9 | 9.6 | 15.8 | 0 / 68 / 101 / 43 / 0 |
| pitch | A30 | 13746 | 10648 | 0.0 | 31.6 | 9.9 | 16.2 | 0 / 120 / 127 / 64 / 0 |
| pitch | A45 | 13746 | 10648 | 0.0 | 31.6 | 9.9 | 16.2 | 0 / 120 / 127 / 64 / 0 |
| pitch | B1 | 13625 | 10554 | 0.0 | 50.3 | 14.3 | 27.0 | 0 / 105 / 112 / 49 / 0 |
| pitch | B2 | 12822 | 9932 | 0.0 | 55.3 | 14.2 | 25.9 | 0 / 100 / 107 / 44 / 0 |
| pitch | B3 | 12835 | 9942 | 0.0 | 36.1 | 9.9 | 16.1 | 0 / 90 / 115 / 54 / 0 |
| pitch | C10 | 13227 | 10245 | 0.0 | 33.5 | 9.9 | 16.1 | 0 / 101 / 120 / 59 / 0 |
| pitch_roll | base12 | 13394 | 10404 | 0.0 | 41.4 | 38.7 | 68.8 | 2 / 102 / 115 / 55 / 14 |
| pitch_roll | base30 | 9140 | 7127 | 0.0 | 60.2 | 28.6 | 38.9 | 3 / 73 / 97 / 37 / 31 |
| pitch_roll | A30 | 13640 | 10790 | 0.0 | 33.3 | 33.6 | 53.8 | 3 / 120 / 127 / 64 / 32 |
| pitch_roll | A45 | 14075 | 11037 | 0.0 | 32.9 | 27.5 | 43.9 | 3 / 120 / 127 / 64 / 44 |
| pitch_roll | B1 | 13625 | 10554 | 0.0 | 50.3 | 56.5 | 93.4 | 0 / 105 / 112 / 49 / 0 |
| pitch_roll | B2 | 12822 | 9932 | 0.0 | 55.3 | 56.4 | 94.1 | 0 / 100 / 107 / 44 / 0 |
| pitch_roll | B3 | 12023 | 9352 | 0.0 | 40.2 | 28.9 | 40.8 | 3 / 95 / 112 / 51 / 32 |
| pitch_roll | C10 | 13595 | 10648 | 0.0 | 34.3 | 19.9 | 28.4 | 3 / 106 / 117 / 57 / 44 |

**cam20_f0.125_h12**

| mode | rule | jerk RMS lift/elbow/wflex (deg/s^3) | jerk RMS all 5 | hold ticks (%) | EE-to-target RMS (mm) | ori RMS (deg) | ori max (deg) | peak qd per joint (deg/s) |
|---|---|---|---|---|---|---|---|---|
| none | base12 | 4532 | 3510 | 0.0 | 15.1 | - | - | 0 / 6 / 19 / 18 / 0 |
| none | base30 | 4532 | 3510 | 0.0 | 15.1 | - | - | 0 / 6 / 19 / 18 / 0 |
| none | A30 | 4532 | 3510 | 0.0 | 15.1 | - | - | 0 / 6 / 19 / 18 / 0 |
| none | A45 | 4532 | 3510 | 0.0 | 15.1 | - | - | 0 / 6 / 19 / 18 / 0 |
| none | B1 | 6165 | 4776 | 0.0 | 29.8 | - | - | 0 / 105 / 90 / 49 / 0 |
| none | B2 | 6031 | 4672 | 0.0 | 31.7 | - | - | 0 / 100 / 91 / 44 / 0 |
| none | B3 | 4532 | 3510 | 0.0 | 15.1 | - | - | 0 / 6 / 19 / 18 / 0 |
| none | C10 | 4532 | 3510 | 0.0 | 15.1 | - | - | 0 / 6 / 19 / 18 / 0 |
| roll | base12 | 4545 | 3553 | 0.0 | 15.1 | 29.9 | 48.3 | 1 / 5 / 17 / 19 / 13 |
| roll | base30 | 4525 | 3820 | 0.0 | 15.1 | 5.7 | 9.9 | 1 / 6 / 18 / 18 / 31 |
| roll | A30 | 4525 | 3820 | 0.0 | 15.1 | 5.7 | 9.9 | 1 / 6 / 18 / 18 / 31 |
| roll | A45 | 4471 | 4524 | 0.0 | 15.1 | 4.0 | 6.2 | 1 / 6 / 18 / 18 / 41 |
| roll | B1 | 6165 | 4776 | 0.0 | 29.8 | 54.0 | 88.6 | 0 / 105 / 90 / 49 / 0 |
| roll | B2 | 6031 | 4672 | 0.0 | 31.7 | 54.0 | 88.7 | 0 / 100 / 91 / 44 / 0 |
| roll | B3 | 4526 | 3823 | 0.0 | 15.1 | 5.7 | 9.8 | 1 / 6 / 18 / 18 / 31 |
| roll | C10 | 4471 | 4524 | 0.0 | 15.1 | 4.0 | 6.2 | 1 / 6 / 18 / 18 / 41 |
| pitch | base12 | 6385 | 4946 | 0.0 | 15.1 | 9.2 | 16.5 | 0 / 63 / 37 / 56 / 0 |
| pitch | base30 | 5256 | 4071 | 0.0 | 17.1 | 8.5 | 14.0 | 0 / 56 / 57 / 39 / 0 |
| pitch | A30 | 6957 | 5389 | 0.0 | 15.1 | 8.5 | 14.0 | 0 / 64 / 35 / 64 / 0 |
| pitch | A45 | 6957 | 5389 | 0.0 | 15.1 | 8.5 | 14.0 | 0 / 64 / 35 / 64 / 0 |
| pitch | B1 | 6165 | 4776 | 0.0 | 29.8 | 16.6 | 36.8 | 0 / 105 / 90 / 49 / 0 |
| pitch | B2 | 6031 | 4672 | 0.0 | 31.7 | 16.9 | 36.7 | 0 / 100 / 91 / 44 / 0 |
| pitch | B3 | 6305 | 4884 | 0.0 | 15.2 | 8.5 | 14.0 | 0 / 63 / 39 / 53 / 0 |
| pitch | C10 | 6533 | 5060 | 0.0 | 15.1 | 8.5 | 14.0 | 0 / 61 / 36 / 58 / 0 |
| pitch_roll | base12 | 7897 | 6129 | 0.0 | 15.6 | 31.9 | 49.7 | 1 / 88 / 56 / 52 / 14 |
| pitch_roll | base30 | 5229 | 4666 | 0.0 | 17.2 | 11.0 | 18.0 | 1 / 60 / 58 / 39 / 31 |
| pitch_roll | A30 | 6848 | 5816 | 0.0 | 15.1 | 11.4 | 17.7 | 1 / 67 / 34 / 63 / 31 |
| pitch_roll | A45 | 6279 | 6921 | 0.0 | 15.0 | 8.8 | 13.7 | 1 / 65 / 35 / 63 / 44 |
| pitch_roll | B1 | 6165 | 4776 | 0.0 | 29.8 | 57.3 | 91.6 | 0 / 105 / 90 / 49 / 0 |
| pitch_roll | B2 | 6031 | 4672 | 0.0 | 31.7 | 57.4 | 91.6 | 0 / 100 / 91 / 44 / 0 |
| pitch_roll | B3 | 6229 | 5431 | 0.0 | 15.2 | 10.8 | 17.4 | 2 / 64 / 39 / 53 / 31 |
| pitch_roll | C10 | 5933 | 6793 | 0.0 | 15.1 | 8.8 | 13.7 | 1 / 61 / 36 / 58 / 44 |

**cam20_f0.25_h1.5**

| mode | rule | jerk RMS lift/elbow/wflex (deg/s^3) | jerk RMS all 5 | hold ticks (%) | EE-to-target RMS (mm) | ori RMS (deg) | ori max (deg) | peak qd per joint (deg/s) |
|---|---|---|---|---|---|---|---|---|
| none | base12 | 9766 | 7565 | 0.0 | 36.1 | - | - | 0 / 111 / 120 / 58 / 0 |
| none | base30 | 7551 | 5849 | 0.0 | 33.0 | - | - | 0 / 34 / 54 / 33 / 0 |
| none | A30 | 9256 | 7169 | 0.0 | 27.1 | - | - | 0 / 51 / 55 / 56 / 0 |
| none | A45 | 8911 | 6902 | 0.0 | 27.1 | - | - | 0 / 28 / 37 / 35 / 1 |
| none | B1 | 10485 | 8122 | 0.0 | 49.8 | - | - | 0 / 105 / 112 / 49 / 0 |
| none | B2 | 9906 | 7674 | 0.0 | 54.8 | - | - | 0 / 100 / 107 / 44 / 0 |
| none | B3 | 8914 | 6905 | 0.0 | 39.9 | - | - | 0 / 99 / 119 / 56 / 0 |
| none | C10 | 8860 | 6863 | 0.0 | 27.1 | - | - | 0 / 12 / 37 / 35 / 0 |
| roll | base12 | 10299 | 7986 | 0.0 | 36.3 | 39.8 | 74.6 | 1 / 109 / 116 / 60 / 13 |
| roll | base30 | 7178 | 5643 | 0.0 | 35.1 | 29.0 | 51.6 | 2 / 30 / 52 / 47 / 31 |
| roll | A30 | 9434 | 7372 | 0.0 | 27.2 | 29.1 | 51.7 | 2 / 49 / 47 / 58 / 31 |
| roll | A45 | 8900 | 7210 | 0.0 | 27.1 | 17.3 | 27.1 | 3 / 28 / 35 / 35 / 44 |
| roll | B1 | 10485 | 8122 | 0.0 | 49.8 | 53.8 | 88.8 | 0 / 105 / 112 / 49 / 0 |
| roll | B2 | 9906 | 7674 | 0.0 | 54.8 | 53.8 | 88.9 | 0 / 100 / 107 / 44 / 0 |
| roll | B3 | 9331 | 7311 | 0.0 | 39.7 | 30.4 | 56.1 | 2 / 106 / 116 / 56 / 32 |
| roll | C10 | 8825 | 7187 | 0.0 | 27.1 | 17.2 | 26.6 | 3 / 11 / 35 / 36 / 44 |
| pitch | base12 | 10028 | 7768 | 0.0 | 36.0 | 10.9 | 17.7 | 0 / 116 / 120 / 59 / 0 |
| pitch | base30 | 6236 | 4831 | 0.0 | 54.5 | 9.5 | 15.7 | 0 / 69 / 103 / 43 / 0 |
| pitch | A30 | 10249 | 7939 | 0.0 | 32.3 | 10.0 | 16.2 | 0 / 120 / 127 / 64 / 0 |
| pitch | A45 | 10205 | 7905 | 0.0 | 32.8 | 9.9 | 16.2 | 0 / 120 / 127 / 64 / 0 |
| pitch | B1 | 10485 | 8122 | 0.0 | 49.8 | 14.2 | 27.0 | 0 / 105 / 112 / 49 / 0 |
| pitch | B2 | 9906 | 7674 | 0.0 | 54.8 | 14.1 | 25.9 | 0 / 100 / 107 / 44 / 0 |
| pitch | B3 | 9558 | 7404 | 0.0 | 37.3 | 9.9 | 16.0 | 0 / 106 / 116 / 61 / 0 |
| pitch | C10 | 9669 | 7489 | 0.0 | 33.6 | 9.9 | 16.1 | 0 / 109 / 120 / 62 / 0 |
| pitch_roll | base12 | 10438 | 8123 | 0.0 | 41.8 | 39.8 | 69.9 | 2 / 109 / 113 / 54 / 14 |
| pitch_roll | base30 | 7205 | 5618 | 0.0 | 63.6 | 28.1 | 39.1 | 2 / 84 / 97 / 38 / 31 |
| pitch_roll | A30 | 10362 | 8294 | 0.0 | 34.8 | 35.6 | 62.5 | 3 / 120 / 126 / 64 / 32 |
| pitch_roll | A45 | 10369 | 8245 | 0.0 | 34.9 | 29.5 | 55.8 | 3 / 120 / 127 / 64 / 44 |
| pitch_roll | B1 | 10485 | 8122 | 0.0 | 49.8 | 56.5 | 93.4 | 0 / 105 / 112 / 49 / 0 |
| pitch_roll | B2 | 9906 | 7674 | 0.0 | 54.8 | 56.5 | 94.1 | 0 / 100 / 107 / 44 / 0 |
| pitch_roll | B3 | 9494 | 7403 | 0.0 | 41.1 | 28.3 | 39.7 | 3 / 106 / 112 / 54 / 32 |
| pitch_roll | C10 | 10141 | 8024 | 0.0 | 35.3 | 19.6 | 28.1 | 3 / 110 / 117 / 59 / 44 |

Notes:
- Hold ticks were 0.0% in every run.
- With mode none and a 12 s hold, A30, A45, B3 and C10 are identical to base12 (the posture has settled and the task term never needed the extra headroom). B1 and B2 differ because their posture never settled from PARK: EE-to-target RMS 49.6 / 54.5 mm against 26.9 mm, peak lift 100 to 105 deg/s.
- With the 1.5 s hold (moving during the posture settle), mode none: A30, A45 and C10 27.1 mm, base12 36.1, base30 33.0, B3 39.9.

### 3.4 Scenario 4: joint stops (D6.3), clip vs clip + mask

The 20-target annulus sweep of `tests/test_velocity.py` check (a) (r in {0.175, 0.206, 0.25, 0.315} m x angle in {-80, -40, 0, 40, 80} deg), each from PARK at rest, 10 s. Orientation sets: none; +90 deg roll (mode roll); absolute pitch 90 deg (down) and -45 deg (up) (mode pitch); pitch 90 deg + roll 90 deg (mode pitch_roll). Closed-form reachability of position plus pitch within the URDF limits: pitch 90 deg at 8 of 20 targets (all at -80 or -40 deg), pitch -45 deg at 7 of 20, pitch 90 + roll 90 at 8 of 20. So most pitch targets drive a joint into a stop by construction.

Columns: final position error (3-D, including y); converged = below 1 mm at 10 s; deadlock = at least 1 mm and every joint below 0.5 deg/s over the last second; position error pooled over the ticks of the last 2 s on which some joint sits at a limit; per-tick clip drag = EE distance between the clipped and the unclipped integrated pose on clipped ticks (this includes task motion removed by the clip, so it is a per-tick size, not a drift); mask ticks = ticks on which the mask removed at least one joint.

![Scenario 4](../media/tests/orientation_budget_s4_jointstops.png)

**none**

| rule | limits | final pos err med/p95/max (mm) | conv < 1 mm | deadlock | moving, unconverged | pos err on at-limit ticks, last 2 s, med/p95/max (mm) | at-limit ticks (last 2 s) | per-tick clip drag med/p95/max (mm) | targets clipped | mask ticks |
|---|---|---|---|---|---|---|---|---|---|---|
| base12 | clip | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.36 / 5.91 / 6.15 | 14 | 0 |
| base12 | mask | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.40 / 5.91 / 6.15 | 14 | 18 |
| base30 | clip | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 2.16 / 5.82 / 6.16 | 8 | 0 |
| base30 | mask | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 2.16 / 5.82 / 6.16 | 8 | 51 |
| A30 | clip | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.30 / 5.93 / 6.17 | 17 | 0 |
| A30 | mask | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.30 / 5.93 / 6.17 | 17 | 22 |
| A45 | clip | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.22 / 5.93 / 6.17 | 16 | 0 |
| A45 | mask | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.22 / 5.93 / 6.17 | 16 | 29 |
| B1 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 0 |
| B1 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 13 |
| B2 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 0 |
| B2 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 13 |
| B3 | clip | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.40 / 5.91 / 6.15 | 11 | 0 |
| B3 | mask | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.40 / 5.91 / 6.15 | 11 | 22 |
| C10 | clip | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.76 / 5.82 / 6.17 | 10 | 0 |
| C10 | mask | 0.20 / 0.27 / 0.39 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.76 / 5.82 / 6.17 | 10 | 9 |

**roll90**

| rule | limits | final pos err med/p95/max (mm) | conv < 1 mm | deadlock | moving, unconverged | pos err on at-limit ticks, last 2 s, med/p95/max (mm) | at-limit ticks (last 2 s) | per-tick clip drag med/p95/max (mm) | targets clipped | mask ticks | final ori err med/p95/max (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | clip | 0.24 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.51 / 5.91 / 6.17 | 18 | 0 | 0.2 / 2.1 / 2.4 |
| base12 | mask | 0.24 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.51 / 5.91 / 6.17 | 18 | 16 | 0.2 / 2.1 / 2.4 |
| base30 | clip | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.07 / 5.87 / 6.15 | 11 | 0 | 0.1 / 0.8 / 0.8 |
| base30 | mask | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.07 / 5.87 / 6.15 | 11 | 35 | 0.1 / 0.8 / 0.8 |
| A30 | clip | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.38 / 5.93 / 6.17 | 18 | 0 | 0.1 / 0.8 / 0.8 |
| A30 | mask | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.38 / 5.93 / 6.17 | 18 | 19 | 0.1 / 0.8 / 0.8 |
| A45 | clip | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.22 / 5.93 / 6.17 | 18 | 0 | 0.1 / 0.8 / 0.8 |
| A45 | mask | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 3.25 / 5.93 / 6.17 | 18 | 22 | 0.1 / 0.8 / 0.8 |
| B1 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 0 | 78.3 / 88.6 / 88.8 |
| B1 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 13 | 78.3 / 88.6 / 88.8 |
| B2 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 0 | 78.3 / 88.6 / 88.8 |
| B2 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 13 | 78.3 / 88.6 / 88.8 |
| B3 | clip | 0.27 / 0.58 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.34 / 5.91 / 6.15 | 11 | 0 | 0.1 / 0.8 / 0.8 |
| B3 | mask | 0.27 / 0.58 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.32 / 5.90 / 6.15 | 11 | 26 | 0.1 / 0.8 / 0.8 |
| C10 | clip | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.82 / 5.89 / 6.15 | 10 | 0 | 0.1 / 0.8 / 0.8 |
| C10 | mask | 0.27 / 0.59 / 0.59 | 20 | 0 | 0 | n/a / n/a / n/a | 0 | 4.84 / 5.89 / 6.15 | 10 | 28 | 0.1 / 0.8 / 0.8 |

**pitch_down90**

| rule | limits | final pos err med/p95/max (mm) | conv < 1 mm | deadlock | moving, unconverged | pos err on at-limit ticks, last 2 s, med/p95/max (mm) | at-limit ticks (last 2 s) | per-tick clip drag med/p95/max (mm) | targets clipped | mask ticks | final ori err med/p95/max (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | clip | 0.65 / 2.43 / 5.34 | 12 | 5 | 3 | 2.28 / 5.06 / 5.34 | 88 | 2.06 / 5.86 / 6.15 | 15 | 0 | 48.1 / 123.8 / 145.6 |
| base12 | mask | 0.53 / 1.88 / 2.01 | 14 | 4 | 2 | 0.31 / 0.37 / 0.45 | 67 | 2.73 / 5.88 / 6.15 | 15 | 108 | 48.1 / 123.8 / 145.6 |
| base30 | clip | 1.53 / 6.98 / 10.19 | 9 | 11 | 0 | 4.54 / 10.19 / 10.19 | 240 | 1.64 / 5.45 / 6.16 | 11 | 0 | 37.7 / 123.8 / 145.4 |
| base30 | mask | 0.61 / 2.02 / 2.22 | 12 | 8 | 0 | 0.37 / 0.79 / 0.91 | 183 | 0.17 / 5.55 / 6.16 | 11 | 550 | 37.3 / 123.8 / 145.4 |
| A30 | clip | 1.53 / 6.98 / 10.19 | 9 | 11 | 0 | 4.54 / 10.19 / 10.19 | 240 | 1.64 / 5.66 / 6.17 | 18 | 0 | 37.7 / 123.8 / 145.4 |
| A30 | mask | 0.61 / 2.02 / 2.22 | 12 | 8 | 0 | 0.37 / 0.79 / 0.91 | 184 | 0.20 / 5.74 / 6.17 | 18 | 528 | 37.3 / 123.8 / 145.4 |
| A45 | clip | 1.53 / 6.98 / 10.19 | 9 | 11 | 0 | 4.54 / 10.19 / 10.19 | 240 | 1.64 / 5.53 / 6.17 | 17 | 0 | 37.7 / 123.8 / 145.4 |
| A45 | mask | 0.68 / 2.02 / 2.22 | 12 | 8 | 0 | 0.37 / 0.79 / 0.91 | 183 | 0.17 / 5.67 / 6.17 | 17 | 632 | 37.2 / 123.8 / 145.4 |
| B1 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 0 | 89.8 / 138.1 / 156.6 |
| B1 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 12 | 89.8 / 138.1 / 156.6 |
| B2 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 0 | 89.9 / 138.2 / 156.7 |
| B2 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 13 | 89.9 / 138.2 / 156.7 |
| B3 | clip | 1.53 / 6.98 / 10.19 | 9 | 10 | 1 | 6.81 / 10.19 / 10.19 | 229 | 1.64 / 5.70 / 6.15 | 14 | 0 | 37.7 / 123.8 / 145.4 |
| B3 | mask | 0.61 / 2.02 / 2.22 | 12 | 7 | 1 | 0.32 / 0.83 / 1.26 | 177 | 0.23 / 5.75 / 6.15 | 14 | 410 | 37.3 / 123.8 / 145.4 |
| C10 | clip | 1.53 / 6.98 / 10.19 | 9 | 11 | 0 | 4.54 / 10.19 / 10.19 | 240 | 1.64 / 5.41 / 6.17 | 13 | 0 | 37.7 / 123.8 / 145.4 |
| C10 | mask | 0.61 / 2.02 / 2.22 | 12 | 8 | 0 | 0.37 / 0.79 / 0.91 | 183 | 0.13 / 5.52 / 6.17 | 13 | 724 | 37.3 / 123.8 / 145.4 |

**pitch_up45**

| rule | limits | final pos err med/p95/max (mm) | conv < 1 mm | deadlock | moving, unconverged | pos err on at-limit ticks, last 2 s, med/p95/max (mm) | at-limit ticks (last 2 s) | per-tick clip drag med/p95/max (mm) | targets clipped | mask ticks | final ori err med/p95/max (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | clip | 0.89 / 7.18 / 8.16 | 11 | 6 | 3 | 3.18 / 8.16 / 8.16 | 347 | 1.49 / 5.69 / 6.15 | 19 | 0 | 18.4 / 124.5 / 127.4 |
| base12 | mask | 0.47 / 2.26 / 3.22 | 16 | 3 | 1 | 0.81 / 3.22 / 3.22 | 307 | 0.57 / 5.63 / 6.15 | 19 | 1205 | 18.4 / 124.6 / 127.4 |
| base30 | clip | 1.76 / 13.15 / 16.86 | 8 | 11 | 1 | 5.94 / 16.86 / 16.86 | 600 | 1.64 / 5.72 / 6.17 | 19 | 0 | 18.0 / 124.7 / 127.4 |
| base30 | mask | 0.53 / 2.27 / 3.22 | 13 | 3 | 4 | 0.81 / 3.22 / 3.22 | 499 | 0.25 / 3.80 / 6.17 | 19 | 1917 | 18.0 / 124.6 / 127.4 |
| A30 | clip | 1.76 / 13.15 / 16.86 | 8 | 11 | 1 | 5.93 / 16.86 / 16.86 | 600 | 1.64 / 5.57 / 6.17 | 19 | 0 | 17.9 / 124.7 / 127.4 |
| A30 | mask | 0.63 / 2.80 / 3.22 | 12 | 3 | 5 | 0.81 / 3.22 / 3.22 | 497 | 0.25 / 5.06 / 6.17 | 19 | 1705 | 17.9 / 124.6 / 127.4 |
| A45 | clip | 1.76 / 17.51 / 20.34 | 8 | 11 | 1 | 5.93 / 20.34 / 20.34 | 600 | 1.64 / 5.90 / 6.17 | 19 | 0 | 17.8 / 124.9 / 127.4 |
| A45 | mask | 0.47 / 3.24 / 3.73 | 14 | 3 | 3 | 0.81 / 3.73 / 3.73 | 499 | 0.24 / 4.95 / 6.17 | 19 | 1804 | 17.8 / 124.6 / 127.4 |
| B1 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 0 | 45.2 / 129.6 / 137.7 |
| B1 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 923 | 45.2 / 129.6 / 137.7 |
| B2 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 0 | 45.1 / 129.6 / 137.7 |
| B2 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 947 | 45.1 / 129.6 / 137.7 |
| B3 | clip | 1.76 / 10.40 / 13.42 | 9 | 11 | 0 | 4.50 / 13.42 / 13.42 | 600 | 1.52 / 5.61 / 6.16 | 19 | 0 | 18.1 / 124.6 / 127.4 |
| B3 | mask | 0.47 / 2.62 / 3.22 | 15 | 3 | 2 | 0.81 / 3.22 / 3.22 | 492 | 0.25 / 5.42 / 6.16 | 19 | 1546 | 18.1 / 124.6 / 127.4 |
| C10 | clip | 1.76 / 17.51 / 20.34 | 8 | 11 | 1 | 6.09 / 20.34 / 20.34 | 600 | 1.64 / 5.90 / 6.73 | 19 | 0 | 17.8 / 125.1 / 127.4 |
| C10 | mask | 0.47 / 3.27 / 4.21 | 14 | 3 | 3 | 0.81 / 4.21 / 4.21 | 500 | 0.24 / 4.96 / 6.17 | 19 | 1951 | 17.8 / 124.6 / 127.4 |

**pr_down90_roll90**

| rule | limits | final pos err med/p95/max (mm) | conv < 1 mm | deadlock | moving, unconverged | pos err on at-limit ticks, last 2 s, med/p95/max (mm) | at-limit ticks (last 2 s) | per-tick clip drag med/p95/max (mm) | targets clipped | mask ticks | final ori err med/p95/max (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base12 | clip | 0.12 / 0.80 / 1.79 | 19 | 0 | 1 | n/a / n/a / n/a | 0 | 3.15 / 5.90 / 6.17 | 18 | 0 | 63.1 / 123.0 / 143.1 |
| base12 | mask | 0.12 / 0.80 / 1.79 | 19 | 0 | 1 | n/a / n/a / n/a | 0 | 3.15 / 5.90 / 6.17 | 18 | 15 | 63.1 / 123.0 / 143.1 |
| base30 | clip | 1.66 / 10.33 / 11.39 | 8 | 11 | 1 | 8.40 / 11.39 / 11.39 | 240 | 1.64 / 5.70 / 6.14 | 18 | 0 | 35.9 / 121.3 / 142.9 |
| base30 | mask | 0.72 / 2.01 / 2.23 | 12 | 7 | 1 | 0.27 / 0.97 / 1.08 | 206 | 0.59 / 5.72 / 6.14 | 18 | 453 | 35.3 / 121.3 / 142.9 |
| A30 | clip | 1.66 / 10.33 / 11.39 | 8 | 11 | 1 | 10.27 / 11.39 / 11.39 | 237 | 1.64 / 5.80 / 6.17 | 18 | 0 | 36.0 / 121.3 / 142.9 |
| A30 | mask | 0.71 / 2.01 / 2.23 | 12 | 7 | 1 | 0.29 / 0.99 / 1.08 | 202 | 0.49 / 5.82 / 6.17 | 18 | 423 | 35.3 / 121.3 / 142.9 |
| A45 | clip | 1.66 / 10.33 / 11.39 | 8 | 12 | 0 | 8.40 / 11.39 / 11.39 | 240 | 1.64 / 5.68 / 6.17 | 18 | 0 | 35.9 / 121.3 / 142.9 |
| A45 | mask | 0.72 / 2.01 / 2.23 | 12 | 8 | 0 | 0.27 / 0.99 / 1.23 | 204 | 0.26 / 5.72 / 6.17 | 18 | 602 | 35.2 / 121.3 / 142.9 |
| B1 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 0 | 119.5 / 150.6 / 163.4 |
| B1 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.08 / 5.81 / 6.17 | 18 | 12 | 119.5 / 150.6 / 163.4 |
| B2 | clip | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 0 | 119.6 / 150.6 / 163.5 |
| B2 | mask | 0.00 / 0.00 / 0.00 | 20 | 0 | 0 | 0.00 / 0.00 / 0.00 | 120 | 1.19 / 5.80 / 6.17 | 18 | 13 | 119.6 / 150.6 / 163.5 |
| B3 | clip | 1.66 / 10.33 / 11.39 | 8 | 10 | 2 | 10.27 / 11.39 / 11.39 | 218 | 1.64 / 5.78 / 6.17 | 18 | 0 | 36.0 / 121.3 / 142.9 |
| B3 | mask | 0.71 / 2.01 / 2.23 | 12 | 7 | 1 | 0.28 / 0.78 / 1.00 | 185 | 0.97 / 5.79 / 6.17 | 18 | 365 | 35.3 / 121.3 / 142.9 |
| C10 | clip | 1.66 / 10.33 / 11.39 | 8 | 12 | 0 | 8.40 / 11.39 / 11.39 | 240 | 1.64 / 5.62 / 6.14 | 18 | 0 | 35.9 / 121.3 / 142.9 |
| C10 | mask | 0.72 / 2.01 / 2.23 | 12 | 8 | 0 | 0.27 / 0.99 / 1.23 | 204 | 0.26 / 5.66 / 6.14 | 18 | 703 | 35.2 / 121.3 / 142.9 |

Notes:
- No masked run ended with a meaningfully larger maximum final error than the clip-only run of the same rule and set (the one larger value is base12, pitch 90 + roll 90: 1.786150 vs 1.786144 mm).
- base12 in the pitch 90 + roll 90 set converged 19/20 because, at 12 deg/s, the orientation had not yet driven any joint to a stop by 10 s (no at-limit ticks in the last 2 s; final orientation error median 63.1 deg against 35.9 deg for the faster rules). Its result depends on the 10 s horizon.
- B1 and B2 converge on every target in every set only because their secondary term never moves (2.1).

### 3.5 Scenario 5: arming transient

At arming the target is PARK's EE and `R_d` is PARK's orientation (a latched relative mapping gives zero orientation error at arming), so only the posture term acts. Starts: the real PARK (whose EE is 1.27 mm off the held y, which the task term corrects) and PARK with pan nudged onto the held y (`park_on_target`, copied from `tests/test_velocity.py` check (c)). 20 s.

![Scenario 5](../media/tests/orientation_budget_s5_arming.png)

**park** (posture distance at start 114.6 deg)

| mode | rule | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak secondary (deg/s) | settle, secondary < 0.5 deg/s (s) | EE excursion max (mm) | ori excursion max (deg) | posture dist at 20 s (deg) | secondary scale set by (ticks) |
|---|---|---|---|---|---|---|---|---|
| none | base12 | 7 / 11 / 7 / 7 / 1 | 12.0 | 9.07 | 1.274 | 29.33 | 62.1 | norm 234 |
| none | base30 | 7 / 27 / 17 / 16 / 1 | 30.0 | 4.47 | 1.274 | 29.33 | 62.1 | norm 88 |
| none | A30 | 7 / 27 / 17 / 16 / 1 | 30.0 | 4.47 | 1.274 | 29.33 | 62.1 | norm 88 |
| none | A45 | 5 / 40 / 26 / 24 / 1 | 45.0 | 3.53 | 1.275 | 29.33 | 62.1 | norm 56 |
| none | B1 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| none | B2 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| none | B3 | 7 / 15 / 12 / 10 / 1 | 19.7 | 6.57 | 1.274 | 29.33 | 62.1 | lift 155 |
| none | C10 | 4 / 120 / 61 / 64 / 2 | 139.0 | 2.47 | 1.322 | 29.33 | 62.1 | wflex 7, lift 7 |
| none | A30+post12 | 7 / 11 / 7 / 7 / 1 | 12.0 | 9.07 | 1.274 | 29.33 | 62.1 | - |
| none | A45+post12 | 7 / 11 / 7 / 7 / 1 | 12.0 | 9.07 | 1.274 | 29.33 | 62.1 | - |
| none | B1+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| none | B2+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| none | B3+post12 | 7 / 11 / 7 / 7 / 1 | 12.0 | 9.07 | 1.274 | 29.33 | 62.1 | - |
| none | C10+post12 | 7 / 11 / 7 / 7 / 1 | 12.0 | 9.07 | 1.274 | 29.33 | 62.1 | - |
| roll | base12 | 7 / 11 / 7 / 7 / 1 | 12.0 | 9.07 | 1.278 | 29.31 | 62.1 | norm 234 |
| roll | base30 | 7 / 27 / 17 / 16 / 1 | 30.0 | 4.47 | 1.278 | 29.31 | 62.1 | norm 88 |
| roll | A30 | 7 / 27 / 17 / 16 / 1 | 30.0 | 4.47 | 1.278 | 29.31 | 62.1 | norm 88 |
| roll | A45 | 5 / 40 / 26 / 24 / 1 | 45.0 | 3.53 | 1.278 | 29.31 | 62.1 | norm 56 |
| roll | B1 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| roll | B2 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| roll | B3 | 7 / 15 / 12 / 10 / 1 | 19.7 | 6.60 | 1.278 | 29.31 | 62.1 | lift 155 |
| roll | C10 | 4 / 120 / 61 / 64 / 1 | 139.0 | 2.47 | 1.326 | 29.31 | 62.1 | wflex 7, lift 7 |
| roll | A30+post12 | 7 / 11 / 7 / 7 / 2 | 12.1 | 9.07 | 1.278 | 29.31 | 62.1 | - |
| roll | A45+post12 | 7 / 11 / 7 / 7 / 2 | 12.1 | 9.07 | 1.278 | 29.31 | 62.1 | - |
| roll | B1+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| roll | B2+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| roll | B3+post12 | 7 / 11 / 7 / 7 / 2 | 12.1 | 9.07 | 1.278 | 29.31 | 62.1 | - |
| roll | C10+post12 | 7 / 11 / 7 / 7 / 2 | 12.1 | 9.07 | 1.278 | 29.31 | 62.1 | - |
| pitch | base12 | 7 / 10 / 3 / 8 / 1 | 12.0 | never | 1.535 | 8.95 | 79.9 | norm 101 |
| pitch | base30 | 6 / 25 / 7 / 18 / 2 | 30.0 | never | 1.762 | 8.95 | 79.9 | norm 26 |
| pitch | A30 | 6 / 25 / 7 / 18 / 2 | 30.0 | never | 1.762 | 8.95 | 79.9 | norm 26 |
| pitch | A45 | 5 / 37 / 9 / 28 / 3 | 45.0 | never | 1.944 | 8.95 | 79.9 | norm 12 |
| pitch | B1 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch | B2 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch | B3 | 7 / 16 / 5 / 12 / 2 | 19.9 | never | 1.631 | 8.95 | 79.9 | lift 51 |
| pitch | C10 | 4 / 59 / 11 / 45 / 5 | 82.5 | never | 2.053 | 8.95 | 79.9 | - |
| pitch | A30+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.469 | 8.95 | 79.9 | - |
| pitch | A45+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.469 | 8.95 | 79.9 | - |
| pitch | B1+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch | B2+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch | B3+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.469 | 8.95 | 79.9 | - |
| pitch | C10+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.469 | 8.95 | 79.9 | - |
| pitch_roll | base12 | 7 / 10 / 3 / 8 / 1 | 12.0 | never | 1.527 | 8.94 | 79.9 | norm 101 |
| pitch_roll | base30 | 6 / 25 / 7 / 18 / 0 | 30.0 | never | 1.756 | 8.94 | 79.9 | norm 26 |
| pitch_roll | A30 | 6 / 25 / 7 / 18 / 0 | 30.0 | never | 1.756 | 8.94 | 79.9 | norm 26 |
| pitch_roll | A45 | 5 / 37 / 9 / 28 / 0 | 45.0 | never | 1.940 | 8.94 | 79.9 | norm 12 |
| pitch_roll | B1 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch_roll | B2 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch_roll | B3 | 7 / 16 / 5 / 12 / 1 | 19.9 | never | 1.624 | 8.94 | 79.9 | lift 51 |
| pitch_roll | C10 | 5 / 59 / 11 / 45 / 0 | 82.3 | never | 2.050 | 8.94 | 79.9 | - |
| pitch_roll | A30+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.460 | 8.94 | 79.9 | - |
| pitch_roll | A45+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.460 | 8.94 | 79.9 | - |
| pitch_roll | B1+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch_roll | B2+post12 | 7 / 0 / 0 / 0 / 1 | 0.0 | 0.03 | 1.268 | 0.64 | 114.6 | pan 600 |
| pitch_roll | B3+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.460 | 8.94 | 79.9 | - |
| pitch_roll | C10+post12 | 7 / 10 / 2 / 8 / 1 | 12.0 | never | 1.460 | 8.94 | 79.9 | - |

**park_on_target** (posture distance at start 114.6 deg)

| mode | rule | peak qd pan/lift/elbow/wflex/wroll (deg/s) | peak secondary (deg/s) | settle, secondary < 0.5 deg/s (s) | EE excursion max (mm) | ori excursion max (deg) | posture dist at 20 s (deg) | secondary scale set by (ticks) |
|---|---|---|---|---|---|---|---|---|
| none | base12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.36 | 62.1 | norm 234 |
| none | base30 | 0 / 27 / 17 / 16 / 1 | 30.0 | 4.47 | 0.116 | 29.36 | 62.1 | norm 88 |
| none | A30 | 0 / 27 / 17 / 16 / 1 | 30.0 | 4.47 | 0.116 | 29.36 | 62.1 | norm 88 |
| none | A45 | 0 / 40 / 26 / 24 / 1 | 45.0 | 3.53 | 0.124 | 29.36 | 62.1 | norm 56 |
| none | B1 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| none | B2 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| none | B3 | 0 / 15 / 12 / 10 / 0 | 19.7 | 6.57 | 0.114 | 29.36 | 62.1 | lift 155 |
| none | C10 | 0 / 120 / 61 / 64 / 2 | 139.0 | 2.47 | 0.390 | 29.36 | 62.1 | wflex 7, lift 7 |
| none | A30+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.36 | 62.1 | - |
| none | A45+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.36 | 62.1 | - |
| none | B1+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| none | B2+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| none | B3+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.36 | 62.1 | - |
| none | C10+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.36 | 62.1 | - |
| roll | base12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.31 | 62.1 | norm 234 |
| roll | base30 | 0 / 27 / 17 / 16 / 0 | 30.0 | 4.47 | 0.116 | 29.31 | 62.1 | norm 88 |
| roll | A30 | 0 / 27 / 17 / 16 / 0 | 30.0 | 4.47 | 0.116 | 29.31 | 62.1 | norm 88 |
| roll | A45 | 0 / 40 / 26 / 24 / 0 | 45.0 | 3.53 | 0.125 | 29.31 | 62.1 | norm 56 |
| roll | B1 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| roll | B2 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| roll | B3 | 0 / 15 / 12 / 10 / 0 | 19.7 | 6.60 | 0.114 | 29.31 | 62.1 | lift 155 |
| roll | C10 | 0 / 120 / 61 / 64 / 0 | 139.0 | 2.47 | 0.390 | 29.31 | 62.1 | wflex 7, lift 7 |
| roll | A30+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.31 | 62.1 | - |
| roll | A45+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.31 | 62.1 | - |
| roll | B1+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| roll | B2+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| roll | B3+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.31 | 62.1 | - |
| roll | C10+post12 | 0 / 11 / 7 / 7 / 0 | 12.0 | 9.07 | 0.114 | 29.31 | 62.1 | - |
| pitch | base12 | 0 / 10 / 3 / 8 / 1 | 12.0 | never | 0.865 | 9.04 | 79.9 | norm 101 |
| pitch | base30 | 0 / 25 / 7 / 18 / 2 | 30.0 | never | 1.223 | 9.04 | 79.9 | norm 26 |
| pitch | A30 | 0 / 25 / 7 / 18 / 2 | 30.0 | never | 1.223 | 9.04 | 79.9 | norm 26 |
| pitch | A45 | 0 / 37 / 9 / 28 / 3 | 45.0 | never | 1.478 | 9.04 | 79.9 | norm 12 |
| pitch | B1 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch | B2 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch | B3 | 0 / 16 / 5 / 12 / 1 | 19.9 | never | 1.025 | 9.04 | 79.9 | lift 51 |
| pitch | C10 | 0 / 59 / 11 / 45 / 5 | 82.5 | never | 1.676 | 9.04 | 79.9 | - |
| pitch | A30+post12 | 0 / 10 / 2 / 8 / 1 | 12.0 | never | 0.741 | 9.04 | 79.9 | - |
| pitch | A45+post12 | 0 / 10 / 2 / 8 / 1 | 12.0 | never | 0.741 | 9.04 | 79.9 | - |
| pitch | B1+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch | B2+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch | B3+post12 | 0 / 10 / 2 / 8 / 1 | 12.0 | never | 0.741 | 9.04 | 79.9 | - |
| pitch | C10+post12 | 0 / 10 / 2 / 8 / 1 | 12.0 | never | 0.741 | 9.04 | 79.9 | - |
| pitch_roll | base12 | 0 / 10 / 3 / 8 / 0 | 12.0 | never | 0.865 | 8.90 | 79.9 | norm 101 |
| pitch_roll | base30 | 0 / 25 / 7 / 18 / 0 | 30.0 | never | 1.223 | 8.90 | 79.9 | norm 26 |
| pitch_roll | A30 | 0 / 25 / 7 / 18 / 0 | 30.0 | never | 1.223 | 8.90 | 79.9 | norm 26 |
| pitch_roll | A45 | 0 / 37 / 9 / 28 / 0 | 45.0 | never | 1.478 | 8.90 | 79.9 | norm 12 |
| pitch_roll | B1 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch_roll | B2 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch_roll | B3 | 0 / 16 / 5 / 12 / 0 | 19.9 | never | 1.025 | 8.90 | 79.9 | lift 51 |
| pitch_roll | C10 | 0 / 59 / 11 / 45 / 0 | 82.3 | never | 1.676 | 8.90 | 79.9 | - |
| pitch_roll | A30+post12 | 0 / 10 / 2 / 8 / 0 | 12.0 | never | 0.741 | 8.90 | 79.9 | - |
| pitch_roll | A45+post12 | 0 / 10 / 2 / 8 / 0 | 12.0 | never | 0.741 | 8.90 | 79.9 | - |
| pitch_roll | B1+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch_roll | B2+post12 | 0 / 0 / 0 / 0 / 0 | 0.0 | 0.03 | 0.000 | 0.00 | 114.6 | pan 600 |
| pitch_roll | B3+post12 | 0 / 10 / 2 / 8 / 0 | 12.0 | never | 0.741 | 8.90 | 79.9 | - |
| pitch_roll | C10+post12 | 0 / 10 / 2 / 8 / 0 | 12.0 | never | 0.741 | 8.90 | 79.9 | - |

Notes:
- After the settle the secondary term keeps about 0.45 deg/s (base12, park_on_target, value at 20 s) balanced by the task term; the EE sits 0.113 mm from its start.
- Roll mode matches mode none (the in-plane posture DOF is free), and pitch floats by 29.3 deg during the settle.
- In pitch and pitch_roll modes the posture can only use wrist_roll and pan, but it still moves lift and wrist_flex through the damped `Na`: the smallest singular value of `[J1; u_pitch^T Jw]` at PARK is 0.0146 (`check_residuals.py`), and the orientation term holds pitch only to within about 9 deg. The secondary term is still at 4.5 deg/s after 20 s (base12, park_on_target).

## 4. Trade-offs and questions for Jaime

Numbered for reference. None is answered here.

1. **Pan in Option B's reserve.** With pan reserved at 0 deg/s, B as specified never moves orientation or posture (2.1). Keep B with a pan entry above 0 (B3 used 5 deg/s), drop pan's small components from the secondary term before scaling (a per-joint operation, against the uniform-scaling rule), or drop B?
2. **Posture budget at arming.** A, B3 and C10 raise the arming posture speed from 12 to 19.7, 30, 45 or 139 deg/s (C10 has no 2-norm cap and drives lift to its 120.2 deg/s cap). A separate 12 deg/s cap on the posture part returns every rule to the baseline 9.07 s / 0.114 mm settle. Should the posture keep its own cap inside whichever rule is chosen, and should C have a 2-norm cap at all?
3. **Posture against orientation.** In pitch mode the posture term pulls pitch off target through the damped projector (1.6 to 3.2 deg steady residual in scenario 1; about 9 deg pitch drift and no settle within 20 s at arming). Options this study did not test: lower `k0` while pitch is active, posture off in pitch modes, a different damping for `Na`, or a posture term built only from the joints left free (wrist_roll). Which of these, if any, is worth a run?
4. **b2 residual in pitch_roll.** With `k0 = 0`, pitch_roll still keeps 1.5 to 1.8 deg after 30 s. Is that acceptable for teleop (the operator closes the loop visually), or is it a reason to revisit b1 (D6.2's upgrade path)?
5. **Stall under Option A.** A gives position the whole `v_max` box and so the fastest steps (1.03 s to 1 mm), and orientation then waits: the secondary scale was 0.00 on every task-saturated tick of the combined step. On the teleop-like ramp no task saturation occurred under A. How large and fast will hand-teleop position steps be in practice?
6. **Scalar cap raise.** base30 behaves like A30 for orientation-only moves but takes 30 deg/s from every joint's task budget: slowest position step and worst cadence tracking with pitch active. Is a scalar raise still a candidate?
7. **wrist_roll cap.** Roll speed saturates at wrist_roll's 44.3 deg/s (D2.2, untested on hardware): 90 deg in about 2.1 s at best. Any reserve or cap above 44.3 deg/s on wrist_roll buys nothing. Is 2 s per 90 deg acceptable, or does the wrist_roll cap itself need revisiting after the roll-first bring-up?
8. **Joint stops (D6.3).** b2 + clip deadlocks off target when pitch is unreachable, and the drift grows with the orientation budget (pitch -45: 8.2 mm max at 12 deg/s, 16.9 at 30, 20.3 at 45). The mask cuts the maximum to 1.8 to 4.2 mm but leaves 3 to 8 stationary targets with 1 to 4 mm error. Is that within tolerance, or does it point to the next step D6.3 names (SNS on the position task)?
9. **Unreachable pitch requests.** Pitch 90 deg down is reachable at 8 of the 20 annulus targets and -45 deg up at 7. Should the hand pipeline limit pitch requests (for example with the closed-form solver as a reachability check, D6.7), or should the IK absorb them?
10. **Mask definition.** Implemented: a joint is masked when it sits at a limit and the unmasked secondary pushes outward; the primary task is not masked. Alternatives not run: also mask on the primary, or mask whenever the joint was clipped on the previous tick.
11. **Single-axis projection detail (D6.1).** Implemented: one projected Jacobian row with the projected error. Not run: the three angular rows with the error projected onto the axis. Which one is intended?
12. **Gains.** `kp_ori = 10/s` and `lam2 = 0.05` are Experiment 5's values, not tuned; the orientation times above scale with them until a cap binds.
13. **Roll mode lets pitch float.** In roll mode pitch moved by 2 deg during the roll step at NEUTRAL, by 7.6 deg at the forward start while posture settled, and by 29 deg during the arming settle. Is that acceptable for the roll-first bring-up (D6.4), given that the in-plane posture freedom is the reason roll goes first?

## 5. Files

- `experiments/orientation_budget/obsim.py`: simulator and budget rules.
- `experiments/orientation_budget/check_equivalence.py`: equivalence checks; `results/equivalence.json`.
- `experiments/orientation_budget/check_residuals.py`: the `k0` residual and singular-value side checks; `results/residual_checks.json`.
- `experiments/orientation_budget/scenarios.py`: scenarios 1 to 5, cached per configuration in `results/s1` to `results/s5`.
- `experiments/orientation_budget/summarize.py`: the tables in section 3.
- `experiments/orientation_budget/plots.py`: `docs/media/tests/orientation_budget_s1_steps.png`, `..._s2_combined.png`, `..._s4_jointstops.png`, `..._s5_arming.png`.
