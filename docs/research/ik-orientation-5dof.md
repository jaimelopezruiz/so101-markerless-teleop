# Adding Orientation to the SO-101 5-DOF IK Task: Survey and Options

Date: 2026-12-07. Decision support only (Ticket G8). Nothing here modifies `kinematics/`, `urdf/`, `bridge/`, or `tests/`, and no option is chosen. Section 5 compares all five options side by side and Section 6 lists the trade-offs and open choices for Jaime.

Conventions: All kinematic matrices, link dimensions, singular values, and benchmark numbers for the SO-101 were computed directly from the repo's `urdf/so101_new_calib.urdf` and `kinematics/` (read-only). For local code, "verified directly" means read from source on disk (repo files, local `lerobot 0.5.1` install). For external sources the label says how far each one was opened: "full text read" (the document itself was opened), "record and abstract read" (a publisher or index record with the abstract; full text not opened, usually paywalled), or "docs read" (a library's documentation page). Claims about a source's content beyond what was opened are marked UNVERIFIED.

Correction pass, 2026-12-07 evening to 2026-12-08: this document was corrected after the review `agent-reports/G8-review.md` (velocity caps updated to set C, Experiment 5 rerun and relabelled, singularity statement in 4.4 corrected, decision D1 addressed in 4.5, leakage bound and several source labels corrected, tone neutralised). Changes are listed in `agent-reports/G8-corrections.md`. All benchmark numbers below come from the reruns on 2026-12-07 and 2026-12-08 (Linux VM on Jaime's computer, numpy 2.2.6), which agree on every non-timing value; timings quoted are from the 2026-12-08 run.

---

## 1. Context: why orientation matters now, and what the hand signal looks like

Right now, both IK paths in the repo are position-only:

- `kinematics/ik.py::dls_operator` slices `JacobianBody` with `LINEAR_ROWS = slice(3, 6)` when `position_only=True`, leaving the three angular rows `[0, 1, 2]` free.
- `bridge/bridge.py::RobotArm.solve` calls `IKinBodyDLS(..., position_only=True, theta_pref=self.theta_pref, k0=0.3)`, and `RobotArm.velocity_step` computes `qd_task = J_pinv @ (R^T @ (kp * (p_des - p)))` plus `qd_null = N @ (k0 * (theta_pref - theta))`.
- Because orientation floats, the gripper angle is whatever the null-space posture bias happens to produce. In the 2026-12-07 RAI hardware pilot (`experiments/rai_offset_compliance/SESSION-NOTES-2026-12-07.md`), position-only IK let the gripper tilt about 8 deg between the start pose and contact. The experiment worked around this locally with `lock_orientation` (full-pose `IKinBodyDLS(..., position_only=False)` along a vertical line inside the arm's plane); in the 20 mm stiff press the pitch sum held within 1.4 deg. Locking orientation cost approach length: the notes say the approach was shortened to 60 mm so the wrist stays inside its limit, and for the later hand-posed contact pose the approach was 40 mm ("60 mm would exceed the wrist limit").

When moving to hand-landmark teleoperation (`docs/research/hand-teleop-sota.md`, `perception/hand_probe.py`), the operator's hand provides an orientation signal alongside position:

- `perception/hand_probe.py::palm_frame_angles_deg` builds an orthonormal palm frame from MediaPipe's 3D `world_landmarks` (wrist 0, index MCP 5, middle MCP 9, pinky MCP 17) and returns `(roll_deg, pitch_deg)`, in that order, from an intrinsic Z-X-Y Euler decomposition in a camera-facing frame. These are camera-frame hand angles (pitch: finger tilt toward the camera; roll: twist about the palm's long axis). They are not the arm's pitch `phi = theta_2 + theta_3 + theta_4` and roll `rho = -theta_5` without a defined mapping (reference pose, signs, offsets), and away from the zero pose a hand yaw also changes the Z-X-Y pitch and roll. Its roll convention bug (roll read about -170 deg for a right palm facing the camera) was fixed on 2026-12-07: the across-palm vector sign per handedness was swapped (`agent-reports/2026-12-07-hand-probe-fixes.md`). Pitch is unchanged by the fix, and roll values stored in CSVs captured before it convert exactly as corrected roll = stored roll + 180 deg (wrapped). The Z-X-Y camera-frame caveat above still applies after the fix.
- That signal is noticeably noisier than hand position: roll degrades when the palm turns edge-on to the camera, fingers self-occlude at large roll angles, Euler extraction hits gimbal lock at `|pitch| = 90 deg`, and the hand can easily ask for a yaw or extreme pitch that the 5-DOF arm cannot reach. In the closest published SO-ARM101 hand-teleop study (Chiche et al., arXiv 2603.11383, summarised in `docs/research/hand-teleop-sota.md`; full text read), Section IV-F says the DLS formulation prioritises position accuracy over orientation, and Section VI-E reports a mean orientation error of 163.4 deg (std 5.6 deg), which the authors attribute to the 5-DOF chain. A mean that close to 180 deg with a small spread could also come from a frame-convention offset (an inference from the G8 review, not from the paper), so this is weak evidence for the 5-DOF explanation.

An orientation-aware IK law therefore needs to do two things well: track the orientations the SO-101 can actually make, and degrade cleanly when the hand asks for an orientation the arm cannot make.

---

## 2. What orientation a 5-DOF SO-101 can actually control (from its screw axes)

### 2.1 The arm's actual screw axes (`urdf/so101_new_calib.urdf`)

Running `urdf.parser.findMnS()` on the repo's URDF produces the home configuration `M` (end-effector `gripper_frame_link` at `theta = 0`), the space-frame screw axes `Slist` (columns 1 to 5: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`), and the body-frame screw axes `Blist = Ad(M^-1) Slist`:

| Joint (URDF limits, deg) | Home origin `q_i` in space frame (m) | Space angular axis `omega_si` | Space linear part `v_si = -omega x q` | Body angular axis `omega_bi` (at `theta=0`) |
|---|---|---|---|---|
| 1. `shoulder_pan` (`[-110.0, +110.0]`) | `[0.03884, 0.00000, 0.06240]` | `[ 0,  0, -1]` | `[ 0.00000,  0.03884, 0.00000]` | `[ 0.99882, -0.04866,  0.00000]` |
| 2. `shoulder_lift` (`[-100.0, +100.0]`) | `[0.06923, -0.01828, 0.11660]` | `[ 0,  1,  0]` | `[-0.11660,  0.00000, 0.06923]` | `[ 0.04866,  0.99882,  0.00000]` |
| 3. `elbow_flex` (`[-96.83, +96.83]`) | `[0.09723, -0.01828, 0.22917]` | `[ 0,  1,  0]` | `[-0.22917,  0.00000, 0.09723]` | `[ 0.04866,  0.99882,  0.00000]` |
| 4. `wrist_flex` (`[-95.0, +95.0]`) | `[0.23213, -0.01828, 0.23437]` | `[ 0,  1,  0]` | `[-0.23437,  0.00000, 0.23213]` | `[ 0.04866,  0.99882,  0.00000]` |
| 5. `wrist_roll` (`[-157.2, +162.8]`) | `[0.29323, -0.00018, 0.23437]` | `[-1,  0,  0]` | `[ 0.00000, -0.23437, -0.00018]` | `[ 0.00000,  0.00000, -1.00000]` |

Home end-effector frame `M`:

- Position: `p_0 = [0.39136, -0.00001, 0.22647] m`.
- Rotation `M_R`: body `+z_b` points along space `+x_s` (forward along the gripper), body `+y_b` points along space `+y_s` (tilted by a fixed `0.04868 rad = 2.79 deg` calibration roll baked into the `wrist_roll` URDF origin), and body `+x_b` points along space `-z_s` (down, tilted by 2.79 deg).
- **Important eccentricity:** `gripper_frame_link` sits `98.13 mm` forward along `wrist_roll` and **`7.902 mm` radially off the `wrist_roll` axis** (`Blist[3:6, 4] = [-0.00022, -0.00790, 0.0]`). Spinning `wrist_roll` through its full range moves the gripper frame by up to about `15.6 to 15.8 mm` depending on the sampling of the sweep (max `|dy| = 8.07 mm`), which is why `trajectory.py` refuses non-zero roll unless the IK accounts for it.

### 2.2 Why full 6-D pose tracking is impossible in general

A rigid-body pose in 3D (`SE(3)`) has **6 independent coordinates**: 3 for position `(x, y, z)` and 3 for orientation (say yaw, pitch, roll). The SO-101 has only **5 arm joints** (`n = 5`). Geometrically, the forward kinematics map `FK: R^5 -> SE(3)` sweeps out at most a 5-dimensional surface inside 6-dimensional pose space. Its body Jacobian `Jb(theta)` is a **6 x 5 matrix**, so its column space has dimension at most 5. Any desired 6-D twist `V_d` with a component perpendicular to those 5 columns has no exact solution (`rank(Jb) <= 5 < 6`).

The SO-101's screw axes also give the end-effector rotation in closed form. Because `omega_s1 = [0, 0, -1]`, `omega_s2 = omega_s3 = omega_s4 = [0, 1, 0]`, and `omega_s5 = [-1, 0, 0]`, the Product of Exponentials rotation collapses into a simple three-angle Z-Y-X product:

```text
R_sb(theta) = R_z(-theta_1) @ R_y(theta_2 + theta_3 + theta_4) @ R_x(-theta_5) @ M_R
```

Verified over 50 random in-limits configurations against `FKinBody`: max Frobenius norm difference is `3.34e-5` (purely from the URDF rounding `pi/2` to `1.5708`).

Read that equation from left to right. Each joint group sets one rotation angle:

1. **Yaw (`psi = -theta_1`) is set solely by `shoulder_pan`.** To place the gripper at a target `(x, y)` in the horizontal plane, `shoulder_pan` must point the arm's vertical plane at `(x, y)` (up to a tiny `<= 8.07 mm` shift from the `wrist_roll` offset). Once `(x, y)` is fixed, `theta_1` is locked. You cannot independently turn the gripper left or right in yaw without swinging the whole arm sideways off the target position.
2. **Pitch (`phi = theta_2 + theta_3 + theta_4`) is set by the three parallel pitch joints.** Inside the vertical arm plane, `shoulder_lift`, `elbow_flex`, and `wrist_flex` have 3 joints to satisfy 3 planar numbers: horizontal reach `r`, height `z`, and gripper pitch `phi`. That is an exact 3-for-3 match (as long as the wrist center stays inside the 2-link reach and the joints stay within limits).
3. **Roll (`rho = -theta_5`) is set solely by `wrist_roll`.** Rotating `theta_5` twists the gripper about its own pointing axis `z_b` (`omega_b5 = [0, 0, -1]`), independently of `(x, y, z)` and `phi` (except for the `7.902 mm` radial offset, which joints 1 to 4 compensate slightly).

### 2.3 A subtle geometric fact: what the "blocked" orientation axis actually is

At any pose, with position `(x, y, z)` held fixed (`theta_1` locked), the two rotational axes you CAN still command are:

- `u_pitch`: the common axis of joints 2, 3, 4 (horizontal, perpendicular to the arm's vertical plane), and
- `u_roll`: the gripper pointing axis `z_b` (inside the arm's vertical plane, tilted by `phi`).

Away from the pan axis, the one rotational axis you cannot command at fixed position is their cross product `u_blocked = u_pitch x u_roll`. (Near the pan axis this fails: within about 2 cm horizontal distance of it, `shoulder_pan` can yaw the gripper with little position change. The G8 review found the blocked axis had a component above 0.1 in the zero-linear-velocity angular subspace in 5.2% of 2000 random in-limit configurations, all of them near the pan axis; see also singularity 2 in Section 4.4.)

- **When the gripper is horizontal (`phi = 0`):** `u_roll` points forward and `u_pitch` points sideways, so `u_blocked` is **world yaw (vertical)**. You control position + pitch + roll; world yaw is tied to `shoulder_pan`.
- **When the gripper points straight down (`phi = +90 deg`, top-down grasping):** `u_roll` points straight down, parallel to `shoulder_pan` (`-z_s`). Now `wrist_roll` controls world yaw. What becomes impossible instead is sideways wrist tilt (tilting the gripper left/right out of the arm's vertical plane).
- **Orientation singularity at `phi = +/-90 deg`:** Looking at the top 3 angular rows `J_omega = Jb[0:3, :]` alone, its singular values drop from `[1.732, 1.000, 1.000]` at `phi = 0` to `[1.732, 1.414, 0.000]` at `phi = 90 deg`, because `omega_s1` and `omega_s5` become collinear. The 5-DOF task Jacobian `[u_pitch, u_roll, v_b]` does not lose rank there at the tested poses (min singular value 0.0725 at the Experiment 5 vertical pose (10, 10, 20, 60, 45) deg and 0.0776 at (0, 30, 30, 30, 0) deg; `experiments/ik_orientation/check_singularity_leakage.py`), because `shoulder_pan` still produces lateral linear velocity `v_y` while `wrist_roll` produces vertical spin.

### 2.4 Pitfall for body-frame row slicing (`Jb` rotates with `wrist_roll`)

Because `kinematics/ik.py` uses the **body Jacobian** `Jb` (expressed in the moving gripper frame), the three pitch axes in `Jb` rotate as `wrist_roll` (`theta_5`) turns:

- At `theta_5 = 0`: `Jb[0:3, 1:4] = [0.049, 0.999, 0]` (pitch is body `omega_y`; yaw is body `omega_x`).
- At `theta_5 = 45 deg`: `Jb[0:3, 1:4] = [-0.672, 0.741, 0]` (pitch is split roughly evenly between `omega_x` and `omega_y`; not 0.707 each, because of the 2.79 deg calibration tilt).
- At `theta_5 = 90 deg`: `Jb[0:3, 1:4] = [-0.999, +0.049, 0]` (pitch is now body `omega_x`, and body `omega_y` is now yaw).

(Values at `THETALIST_NEUTRAL` with `wrist_roll` varied; `check_singularity_leakage.py` prints `[0.04866, 0.99882, 0]`, `[-0.67186, 0.74068, 0]`, `[-0.99882, 0.04866, 0]`.)

Measured smallest singular value of the 5x5 Jacobian across `wrist_roll` at `THETALIST_NEUTRAL`:

| `wrist_roll` (deg) | `min_sv` of naive body rows `[1,2,3,4,5]` | `min_sv` of arm-plane `[u_pitch, u_roll, v_b]` | `min_sv` of full 6x5 `Jb` |
|---:|---:|---:|---:|
| 0.0 | 0.06760 | 0.06764 | 0.06764 |
| 45.0 | 0.05782 | 0.06764 | 0.06765 |
| 87.21 | 0.00900 | 0.06767 | 0.06768 |
| 90.0 | **0.00451** (15x drop) | **0.06767** | **0.06768** |

**Takeaway:** Simply extending `LINEAR_ROWS = slice(3, 6)` to a static body-row slice like `slice(1, 6)` (dropping `omega_bx` and keeping `omega_by, omega_bz`) breaks whenever `|wrist_roll|` approaches 90 deg, because body `omega_by` turns into the uncontrollable yaw axis. Any row-selection scheme must project onto the arm's actual `[u_pitch, u_roll]` axes (or work in the pre-roll wrist frame), not fixed body indices `[1, 2]`.

---

## 3. Plain-language and mathematical guide to the five options

For every option below, let `T_sb = FKinBody(M, Blist, theta)` be the current pose, `p_d, R_d` be the desired position and rotation, and let the decoupled body-frame position and orientation errors be:

```text
e_v = R_sb^T (p_d - p_sb)                  (3-vector, metres)
e_w = so3ToVec(MatrixLog3(R_sb^T R_d))     (3-vector, radians)
```

*(Side note on `MatrixLog6` vs decoupled errors: `IKinBodyDLS` currently computes `Vb = se3ToVec(MatrixLog6(T_sb^-1 T_sd))`. When `R_d` carries a large unreachable orientation error, `MatrixLog6`'s inverse left-Jacobian mixes `e_w` into the linear part `Vb[3:6]`, curving position steps. `bridge.py::velocity_step` already avoids this by using `e_v = R_sb^T (p_d - p_sb)` directly, which is the cleaner choice whenever orientation can be unreachable.)*

---

### Option (a): Task rows (position plus pitch and roll in one weighted DLS)

**What the arm visibly does:**
You tell the solver to hit 5 numbers at once: `(x, y, z)` position plus gripper `pitch` and `roll`. With both pitch and roll on, the task Jacobian `J_t` is square (5x5). Away from a singularity and with no joint at a limit, the system has an exact solution, so the arm moves to match all five together and there is no slack left. If the hand twists in yaw (the 6th axis), the explicit-angle variant (a2) never sees the yaw (if the input mapping keeps yaw out of the angles, see (a2) below), and the projected-axis variant (a1) passes on only the component along the controllable axes (for example along `wrist_roll` when pitched downward). If the operator asks for a position and pitch pair that would put `wrist_flex` or `shoulder_lift` past a joint limit, the clamp at the stop makes the effective problem non-square, and the clamped step no longer solves the position rows: in Experiment 4 (benchmark solver, in-loop clamping, `w_ori = 0.2`) position drifted about 5 cm (median). That drift comes from the clamp, not from a least-squares trade built into (a). How the drift depends on `w_ori` was not measured: (a) was run only at `w_ori = 0.2`.

**Maths in brief:**
Build a 5x5 weighted task Jacobian `J_t` and 5-vector error `e_t`:

- **Variant (a1), arm-plane projection of any 3x3 target `R_d`:**
  Take the two controllable unit axes in the current body frame directly from `Jb`:
  `u_pitch = Jb[0:3, 1] / ||Jb[0:3, 1]||`, `u_roll = -Jb[0:3, 4] / ||Jb[0:3, 4]|| = [0, 0, 1]`.
  Let `P = [u_pitch^T; u_roll^T]` (2x3). Then:
  ```text
  J_t = [ w_ori * (P @ Jb[0:3, :]) ;  Jb[3:6, :] ]      (5 x 5)
  e_t = [ w_ori * (P @ e_w)        ;  e_v        ]      (5,)
  dq  = J_t^T (J_t J_t^T + lam^2 I_5)^-1 e_t
  ```
- **Variant (a2), explicit 5-DOF coordinates `(phi_d, rho_d, p_d)`:**
  If the hand pipeline supplies scalar arm angles `(phi_d, rho_d)` directly, yaw never enters the IK:
  ```text
  J_pr = [[0, 1, 1, 1,  0],
          [0, 0, 0, 0, -1]]
  J_t  = [ w_ori * J_pr ;  Jb[3:6, :] ]                  (5 x 5)
  e_t  = [ w_ori * [wrap(phi_d - phi), wrap(rho_d - rho)] ;  e_v ]
  ```
  Caveat: the yaw immunity is a property of the IK given `(phi_d, rho_d)`. It is not automatically a property of the hand-to-arm pipeline. `palm_frame_angles_deg` returns camera-frame Z-X-Y `(roll_deg, pitch_deg)`, which are not `phi` and `rho` without a defined mapping, and a hand yaw changes those Z-X-Y angles away from the zero pose. Experiment 3 feeds `a_pr_angle` the true target pitch and roll, so its 0.00 mm result holds by construction.
- **What `w_ori` does with 5 rows:** With `J_t` square and invertible, scaling the orientation rows by `w_ori` does not change the undamped step (the row scaling cancels in `J_t^-1 e_t`). `w_ori` matters in two places only: through the damping `lam`, and when a clamp at a joint stop makes the effective problem non-square. On the damping: linear rows are in metres (typical singular values `0.08 to 0.45 m/rad`) while angular rows are in radians (typical singular values `1.0 to 1.78 rad/rad`), so with a single scalar `lam = 0.01` and no unit scaling, damping acts much more on the position directions than on the orientation directions. A weight `w_ori` around `0.1 to 0.25 m/rad` (roughly the arm's characteristic length, about 0.2 m) evens this out.

**Primary sources:**
- Wampler (1986), *"Manipulator Inverse Kinematic Solutions Based on Vector Formulations and Damped Least-Squares Methods"*, IEEE Trans. SMC-16(1), pp. 93-101 (record and abstract read: damped least-squares reformulation for use near singularities; full text not opened).
- Nakamura and Hanafusa (1986), *"Inverse Kinematic Solutions with Singularity Robustness for Robot Manipulator Control"*, ASME JDSMC, Vol. 108(3), pp. 163-171 (record and abstract read: the singularity-robust inverse; full text not opened).
- Chiaverini, Siciliano, Egeland (1994), *"Review of the damped least-squares inverse kinematics with experiments on an industrial robot manipulator"*, IEEE Trans. CST, Vol. 2(2), pp. 123 onwards (full text read: weighted DLS with a 6x6 task-dependent weighting matrix, the "user-defined accuracy strategy").
- Huo and Baron (2008), *"The Joint-Limits and Singularity Avoidance in Robotic Welding"*, Industrial Robot, Vol. 35(5), pp. 456-464 (record and abstract read; full text not opened). Setting: a six-axis industrial robot on an arc-welding task. The electrode's required twist is split, using its symmetry axis, into a task-relevant component and a redundant component, and the redundancy is used for joint-limit and singularity avoidance. That is a redundant robot on a 5-D task, the opposite of the SO-101 (a 5-DOF arm that cannot reach 6-D). Cited here only as an analogy for splitting a twist into task-relevant and other components.

**Fit with existing architecture:**
- **`dls_operator` and `LINEAR_ROWS`:** Fits as a small generalization. Instead of a boolean `position_only` slicing static `LINEAR_ROWS = slice(3, 6)`, the operator needs a task projection/weight matrix `W_task` (3x6 for position-only, 5x6 for `(a1)`, 6x6 for `(c)`) or a row builder, while keeping `LINEAR_ROWS` as the 3x6 special case. Remember: static body-row slicing `Jb[[1,2,3,4,5]]` fails near `|wrist_roll| = 90 deg`.
- **Null-space posture term (`theta_pref`, `k0`):** Has nothing to act on when both pitch and roll are active. For a full-rank 5x5 `J_t`, `N = I_5 - J_t^+ J_t` is ~0 everywhere except right at singularities. The arm no longer drifts toward `theta_pref`, because pitch and roll already uniquely fix the arm shape (up to elbow-up/down branch). If Jaime only turns on pitch (4x5) or roll (4x5), 1 DOF of null space remains.
- **T3 velocity law (`velocity_step`):** Fits the existing structure. Replace the task error with `[w_ori * kp_ori * e_pr; kp_pos * e_v]` and keep uniform box-scaling to `v_max` and the acceleration ramp unchanged; with no posture null term, the full `v_max` budget can go to the task. Under the set C caps (`VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3)`, decisions.md D2.1/D2.2), `wrist_roll` at 44.3 deg/s is the joint that most often sets the uniform scale in the reorientation cases of Experiment 5.

---

### Option (b): Task priority (position first, orientation in the null space)

**What the arm visibly does:**
Position has priority; orientation only gets whatever freedom is left over after the gripper hits `(x, y, z)`. When a pose is reachable, the arm reaches both position and pitch/roll accurately (just like Option (a)), because a 5-DOF arm has `5 - 3 = 2` DOFs of null space at any fixed position, and those 2 DOFs are literally pitch (in-plane elbow/wrist self-motion) and roll (`wrist_roll`). When the operator asks for an **impossible yaw**, the gripper stays planted on `(x, y, z)` and only adjusts pitch/roll as best it can. When the operator asks for an **impossible pitch that hits a joint limit**, pure task priority tries to hold position and stop rotating, with one practical catch: per-joint clamping after adding `dq_1 + dq_2` breaks the null-space cancellation and lets the secondary task drag the gripper off target (measured in Experiment 4 below, with the benchmark solver).

**Maths in brief:**
Split the Jacobian into primary position `J_1 = Jb[3:6, :]` (3x5) and secondary orientation `J_2 = Jb[0:3, :]` (3x5, accepts any 3x3 `R_d` without dropping yaw):

1. **Primary task (already exists in `dls_operator(..., position_only=True)`):**
   ```text
   J_1^+ = J_1^T (J_1 J_1^T + lam_1^2 I_3)^-1
   N_1   = I_5 - J_1^+ J_1
   dq_1  = J_1^+ e_1             (where e_1 = e_v, or kp_p * e_v in velocity mode)
   ```
2. **Secondary task (two standard variants in the literature):**
   - **(b1) Nakamura / Siciliano-Slotine (projected Jacobian, damped):**
     Compute the secondary Jacobian restricted to the primary null space, `J_2_bar = J_2 @ N_1` (3x5, rank at most 2), take its damped pseudoinverse with damping `lam_2`, and compensate for the orientation change already caused by `dq_1`:
     ```text
     J_2_bar^+ = J_2_bar^T (J_2_bar J_2_bar^T + lam_2^2 I_3)^-1
     dq_2      = N_1 @ J_2_bar^+ @ (e_2 - J_2 @ dq_1)
     dq        = dq_1 + dq_2
     ```
     *(Pre-multiplying by `N_1` ensures `dq_2` stays inside the primary null space even when `N_1` is slightly non-idempotent from damping.)*
   - **(b2) Chiaverini (1997) singularity-robust simplified projection:**
     Avoid inverting `J_2 @ N_1` altogether (which removes algorithmic singularities at the cost of slower, approximate orientation convergence):
     ```text
     dq_2 = N_1 @ (J_2^+ @ e_2)
     dq   = dq_1 + dq_2
     ```
3. **Why algorithmic singularities happen in (b1):** Even when `J_1` and `J_2` are both well-conditioned on their own, `J_2 @ N_1` ALWAYS has rank at most 2 (since `rank(N_1) = 2`), so one of its 3 singular values is identically zero (the blocked direction), and a second singular value approaches zero whenever orientation conflicts with position (e.g. elbow stretched, where the planar self-motion collapses and pitch can no longer change without moving the gripper). That is why `J_2_bar` **must** use a damped inverse (`lam_2 > 0`), never an undamped Moore-Penrose pseudoinverse.

**Primary sources:**
- Nakamura, Hanafusa, Yoshikawa (1987), *"Task-Priority Based Redundancy Control of Robot Manipulators"*, IJRR, Vol. 6(2), pp. 3-15, DOI `10.1177/027836498700600201` (record and abstract read: subtasks ranked by priority, lower ones using the remaining degrees of freedom, built on Jacobian pseudoinverses; full text not opened, so the exact `(J_2 N_1)^+` form is the standard attribution, not checked in the paper).
- Siciliano and Slotine (1991), *"A General Framework for Managing Multiple Tasks in Highly Redundant Robotic Systems"*, ICAR '91, vol. 2, pp. 1211-1216, DOI `10.1109/ICAR.1991.240390` (record and abstract read: task-priority framework with a recursive implementation for multiple tasks; full text not opened).
- Chiaverini (1997), *"Singularity-Robust Task-Priority Redundancy Resolution for Real-Time Kinematic Control of Robot Manipulators"*, IEEE Trans. RA, Vol. 13(3), pp. 398-410, DOI `10.1109/70.585902` (record and abstract read: algorithmic singularities and a new singularity-robust task-priority technique; full text not opened, so the exact secondary-step formula used for `b_ch` is UNVERIFIED against the paper).
- Siciliano, Sciavicco, Villani, Oriolo (2009), *Robotics: Modelling, Planning and Control*, Springer, Ch. 3 "Differential Kinematics and Statics" (book not opened; a 2018 course slide deck that cites this chapter lists the DLS inverse, Jacobian pseudo-inverse and transpose algorithms, orientation error and redundancy; whether Ch. 3 covers task priority is UNVERIFIED).

**Fit with existing architecture:**
- **`dls_operator` and `LINEAR_ROWS`:** Reuses the existing primary-task operator: `dls_operator(Blist, theta, position_only=True, lam=lam)` already computes the `(J_1^+, N_1)` pair. Adding `(b1)` or `(b2)` only needs `J_2 = JacobianBody(Blist, theta)[:3, :]` (the complementary `ANGULAR_ROWS = slice(0, 3)`) on top of the existing `(J_1^+, N_1)` without changing `LINEAR_ROWS` or the primary task at all.
- **Null-space posture term (`theta_pref`, `k0`):** On a 5-DOF arm, `rank(J_1) = 3` and `rank(J_2 N_1) = 2`, so the tertiary null space `N_2 = N_1 (I - J_2_bar^+ J_2_bar)` has **dimension 0**. Orientation *replaces* the posture bias rather than sitting alongside it (unless you control only 1 orientation axis, e.g. pitch-only, leaving 1 DOF for `wrist_roll`/posture, or blend a small posture pull when orientation error is small).
- **T3 velocity law (`velocity_step`):** Matches the structure of the existing reserved-budget split. `bridge/bridge.py` already separates `qd_task` (uniformly scaled into the per-joint budget `v_max - null_cap`) and `qd_null` (scaled to `||qd_null||_2 <= null_cap`), then sums them. Putting orientation in `qd_null` keeps position's speed budget and straight-line direction separate from orientation.
  - Leakage: the bound in `PLAN.md`, `||v_leak|| <= (lam/2) ||qdot_null||`, comes from the singular values of `J_1 N_1`, so it holds with respect to the vector before projection, `y` in `qd_null = N_1 y`, not with respect to `||N_1 y||`. At `THETALIST_NEUTRAL` with `lam = 0.01`, the spectral norm of `J_1 N_1` is 0.00099 (below `lam/2 = 0.005`), but the ratio `||J_1 N_1 y|| / ||N_1 y||` is 0.100 for `y` along the top right-singular vector of `J_1 N_1`, 0.430 (= the largest singular value of `J_1`) for `y` along the top right-singular vector of `J_1`, and up to 0.101 over 20,000 random `y` (`check_singularity_leakage.py`). For (b1), `y = (J_2 N_1)^+ (...)` comes from a damped inverse of a nearly rank-deficient matrix, so capping `qd_null` does not bound the leak by `(lam/2) ||qd_null||`. In Experiment 3, `b_ns` leaked up to 54.98 mm (max) and 5.66 mm (p95) in the position-level benchmark solver (those figures also include the in-loop clamp). `PLAN.md`'s own shorthand has the same ambiguity.
  - Speed budget under set C: `null_cap` is a 2-norm budget and `validate_velocity_params` requires every `v_max` to exceed it, so with `VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3)` an orientation null budget must stay below 44.3 deg/s (`wrist_roll`). The task term then gets `v_max - null_cap` per joint: for example a 30 deg/s null budget leaves `wrist_roll` 14.3 deg/s of task budget and `wrist_flex` 33.6 deg/s, and because the task term is scaled uniformly, any task demand on those joints above that slows the whole position step. The current `VEL_NULL_CAP_DPS = 12 deg/s` was sized for posture settling; whether it is enough for hand wrist tracking has not been tested.

---

### Option (c): Orientation as a soft weighted error (full 6-D weighted DLS)

**What the arm visibly does:**
Keep all 6 rows of `Jb` (3 orientation + 3 position) and hand the solver a full 6-D target pose `T_sd`, just like `IKinBodyDLS(position_only=False)`, **but scale the 3 orientation rows down by a small weight `w_ori`** (for example `0.01` to `0.1`). Because 6 constraints on 5 joints are over-constrained, the solver finds a least-squares compromise. With a very small weight (`w_ori = 0.01`, the same nominal weight as `lerobot 0.5.1`'s Placo default for the SO-101; see the note on Placo below), the arm tracks position first and turns the wrist slowly toward the target orientation, with about 0.1 mm median position drift under an impossible 30 deg yaw (Experiment 3). The trade-off is a single knob: raise `w_ori` and orientation converges faster, but impossible yaw drags the gripper sideways (median 10.7 mm at `w_ori = 0.1`, 59 mm at `w_ori = 0.3`, 127 mm at `w_ori = 1.0` for a 30 deg yaw error). Lower `w_ori` and position drift stays small, but orientation becomes slow because `w_ori^2` shrinks orientation singular values toward `lam^2`.

**Maths in brief:**
Define the diagonal 6x6 task weight matrix `W = diag(w_ori, w_ori, w_ori, 1, 1, 1)` (or separate `[w_wx, w_wy, w_wz, 1, 1, 1]`):

```text
min_dq  || W (Jb dq - e) ||^2  +  lam^2 || dq ||^2
```

where `e = [e_w; e_v]`. The closed-form solution is:

```text
J_w = W @ Jb                                            (6 x 5)
dq  = J_w^T (J_w J_w^T + lam^2 I_6)^-1 (W @ e)          (dual 6x6 form, matches dls_operator)
    = (Jb^T W^2 Jb + lam^2 I_5)^-1 (Jb^T W^2 e)         (primal 5x5 form, algebraically identical)
```

Notice what happens to the orientation eigenvalues when `w_ori` is small: an orientation singular value `sigma_ori ~ 1.0` becomes `w_ori * sigma_ori`. In DLS, its effective gain is `(w_ori^2 * sigma_ori^2) / (w_ori^2 * sigma_ori^2 + lam^2)`. With `lam = 0.01` and `w_ori = 0.01`, that ratio is `0.5`. So `w_ori = 0.01` cuts orientation convergence rate in half even far from singularities, and if `w_ori < lam`, damping swallows orientation almost completely.

**Primary sources:**
- Chiaverini, Siciliano, Egeland (1994), IEEE Trans. CST, Vol. 2(2) (full text read). Weighted DLS with a 6x6 weighting matrix; the paper says "lower weight should be put on the angular velocity component that is infeasible to the wrist" (at the wrist singularity of the 6-DOF robot studied). This is a direct precedent for down-weighting an infeasible angular direction, which is what (c) does.
- Buss, *"Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares Methods"* (full text read: the PDF is dated October 7, 2009, and the author's page calls it an "Unpublished survey", not a technical report; an earlier 2004 version is UNVERIFIED). It gives the per-singular-value DLS gain `sigma_i / (sigma_i^2 + lambda^2)`.
- Lynch and Park (2017), *Modern Robotics: Mechanics, Planning, and Control*, Ch. 6 (official Ch. 6 slides read: 6.1 analytic and 6.2 numerical IK, and "If there is no Δθ exactly satisfying (1), then Δθ* comes closest in the 2-norm sense"; the book text of 6.2 was not read, and no "6x5 for n < 6" wording was found).
- **Local `lerobot 0.5.1` source (verified directly on disk in `.venv/Lib/site-packages/lerobot/model/kinematics.py`):** `RobotKinematics.inverse_kinematics` defaults to `position_weight = 1.0` and `orientation_weight = 0.01`, calls `configure(..., "soft", position_weight, orientation_weight)` on Placo's frame task for the target frame, then `solver.solve(True)` once per call. These weights act inside Placo's own QP with its own regularisation, so `w_ori = 0.01` in this document's `c_wdls` (with `lam = 0.01`) has the same nominal weight but has not been shown to behave the same.

**Fit with existing architecture:**
- **`dls_operator` and `LINEAR_ROWS`:** Small change. In `dls_operator`, multiplying `J` by a 6-element weight vector `w = [w_ori, w_ori, w_ori, 1, 1, 1]` reduces to existing `position_only=True` when `w_ori = 0` and existing `position_only=False` when `w_ori = 1`. (Note `CLAUDE.md` invariant: keep `J_w.T @ inv(...)` ordering if refactoring `dls_operator`, and keep the `position_only` path bit-identical for `tests/test_ik.py --check`.)
- **Null-space posture term (`theta_pref`, `k0`):** Because `J_w` is 6x5 of rank 5, `N = I_5 - J_w^+ J_w` is close to 0 along well-weighted directions and approaches `I` along heavily damped orientation directions (when `w_ori ~ lam`). So `k0 (theta_pref - theta)` leaks unevenly into orientation rather than acting in a clean geometric null space.
- **T3 velocity law (`velocity_step`):** Fits `velocity_step` as a single `qd_task = J_w^+ @ (W @ [kp_o * e_w; kp_p * e_v])`, preserving uniform box scaling and acceleration limiting. However, because orientation and position are fused into one vector, an unreachable yaw causes steady-state position error even when the hand holds still.

---

### Option (d): Analytic wrist decoupling for this geometry

**Does analytic decoupling exist for the SO-101?**
Not in the classic 6-DOF Pieper sense; yes in an exact 5-DOF closed-form sense.

- Classic **Pieper wrist decoupling** (Pieper 1968) requires a 6-DOF arm whose last 3 axes intersect at a single wrist center (a spherical wrist), letting you solve joints 1 to 3 purely from the wrist-center position and joints 4 to 6 purely from the remaining rotation. The SO-101 has only a 2-axis wrist (`wrist_flex` and `wrist_roll`, no yaw wrist joint), and `gripper_frame_link` sits `159.2 mm` past `wrist_flex` and `7.902 mm` radially off `wrist_roll`.
- However, because joints 2, 3, and 4 all share the parallel pitch axis `[0, 1, 0]` in the arm plane and joint 5 (`wrist_roll`) rotates around the forearm axis inside that plane, the 5-DOF problem `(p_d, phi_d, theta_5_d)` has an exact closed-form geometric solution (up to 4 discrete branches: 2 pan orientations x elbow-up / elbow-down):

**Maths in brief (derived directly from `urdf/so101_new_calib.urdf`):**
Given desired gripper position `p_d = (x_d, y_d, z_d)`, desired arm-plane pitch `phi_d = theta_2 + theta_3 + theta_4`, and desired roll `theta_5 = -rho_d`:

1. **Compute the known wrist-to-gripper vector in the `theta_1 = 0` arm plane:**
   `w_arm(phi_d, theta_5) = R_y(phi_d) @ (d_45 + R_x(-theta_5) @ d_5e)`
   where `d_45 = q_5 - q_4 = [0.06110, 0.01810, 0.0] m` and `d_5e = p_0 - q_5 = [0.09813, 0.00017, -0.00790] m`.
   This gives the exact lateral offset `y_arm(theta_5) = q_4,y + w_arm,y` (at most `+/-8.07 mm`).
2. **Solve `shoulder_pan` (`theta_1`) from horizontal geometry:**
   Let `dx = x_d - q_1,x`, `dy = y_d - q_1,y`, `r_xy = hypot(dx, dy)`. Provided `r_xy >= |y_arm|`, the horizontal projection satisfies `dx sin(theta_1) + dy cos(theta_1) = y_arm`, giving two closed-form pan branches (forward-facing and flipped-over-shoulder):
   `theta_1 = arcsin(y_arm / r_xy) - atan2(dy, dx)` (and `pi - arcsin(...) - atan2(...)`).
3. **Subtract the wrist vector to find the `wrist_flex` center `(x_24, z_24)` in the vertical plane:**
   `r_arm = dx cos(theta_1) - dy sin(theta_1)`,
   `x_24 = r_arm - (q_2,x - q_1,x) - w_arm,x`, `z_24 = (z_d - q_1,z) - (q_2,z - q_1,z) - w_arm,z`.
4. **Solve the 2-link planar R-R arm (`q_2 -> q_3 -> q_4`) by the law of cosines:**
   With `L_1 = 0.11600 m` (home angle `alpha_1 = 13.97 deg` from `+z` toward `+x`, i.e. `76.03 deg` above `+x`) and `L_2 = 0.13500 m` (home angle `alpha_2 = 87.79 deg` from `+z`, i.e. `2.21 deg` above `+x`):
   `cos(beta) = (x_24^2 + z_24^2 - L_1^2 - L_2^2) / (2 L_1 L_2)`.
   If `|cos(beta)| <= 1`, the two elbow branches `delta = +/- arccos(cos(beta))` give `theta_3`, `theta_2`, and finally `theta_4 = phi_d - theta_2 - theta_3`.

Verified in `experiments/ik_orientation/compare_orientation_ik.py` (Experiment 1A): 150/150 (100.0%) on random reachable poses, max position error 0.01 mm, p95 rotation error 0.00 deg, 0.33 ms per solve in pure Python (2026-12-08 run).

**What the arm visibly does:**
On reachable targets it goes to the exact joint angles in one closed-form evaluation (about 0.3 ms in pure Python, no iterations, no local-minimum failures). On the 0.6 rad jumps of Experiment 1B it reached 100.0%, against 75.3% to 100.0% for the iterative benchmark solvers. On unreachable targets it has no answer: if `|cos(beta)| > 1` (target + pitch puts the wrist center outside `[|L_1 - L_2|, L_1 + L_2] = [19 mm, 251 mm]`) or if `theta_4` exceeds `+/-95 deg`, **no solution exists at all**. You get `[]` and must build an external fallback (for example holding the last pose, or doing a 1-D search over nearby feasible pitches `phi`). Near the elbow singularity (`cos(beta) -> 1`), a tiny 1 mm move of the hand causes a huge jump in `(theta_2, theta_3)` unless externally smoothed.

**Primary sources:**
- Pieper (1968), *"The Kinematics of Manipulators Under Computer Control"*, Stanford AI Memo AI-72 and PhD dissertation, 24 Oct 1968 (DTIC scan AD0680036 opened; abstract read: closed-form solutions for 6-DOF manipulators with three intersecting revolute axes).
- Lynch and Park (2017), *Modern Robotics*, Ch. 6.1 (Ch. 6 slides and table of contents read: 6.1 Analytic Inverse Kinematics, with 6R PUMA-type and Stanford-type arms; a planar 2R/3R treatment in the book text was not checked).
- SO-101 link dimensions and offset geometry verified directly from `urdf/so101_new_calib.urdf`.

**Fit with existing architecture:**
- **Limited fit with `dls_operator`, `LINEAR_ROWS`, and T3 `velocity_step`:** Analytic IK is a **position-level** map `(p_d, phi_d, rho_d) -> theta_d`, not a differential velocity operator. It bypasses `Blist`, `JacobianBody`, `dls_operator`, `LINEAR_ROWS`, and `theta_pref` completely, and hard-codes URDF-specific link lengths (`L_1, L_2, d_45, d_5e`). To use it with T3's continuous velocity law, you would have to track `theta_d - theta` in joint space (which curves the Cartesian path and loses straight-line EE motion), or fall back to DLS whenever `|cos(beta)| > 1`.

---

### Option (e): QP differential IK with orientation as a cost (e.g. `mink`, `Placo`, or custom 5-var QP)

**What the arm visibly does:**
At every control tick, a small convex quadratic program (QP) chooses the joint velocity `dq` that minimizes the weighted sum of squared position error, squared orientation error, a small damping/regularization term, and (optionally) a low-weight posture preference, **subject to hard linear inequalities** for joint position limits, velocity limits, and acceleration limits all at once. Option (e) was not benchmarked here, so what follows is what the formulation implies, not a measurement (UNTESTED). In free space it should behave like Option (c) (weighted DLS). At joint limits it differs by construction: when an infeasible pitch pushes `wrist_flex` into its `+95 deg` stop, the stop is a constraint of the QP, so the solver returns the best step that respects it, instead of a step that a later clip modifies. Whether that keeps position drift small on the SO-101 has not been measured. For strict priority (position strictly above orientation) together with hard joint limits, a hierarchical QP (HQP) can be used. One way is a cascade of small QPs (position first, then orientation constrained to keep the optimal position residual); Escande, Mansard and Wieber (2014) instead solve all priority levels in a single dedicated active-set method, and they note the repeated activations and deactivations that cascade approaches can suffer.

**Maths in brief:**
Standard single-level weighted QP (as in `mink` and `Placo`):

```text
min_dq   0.5 * w_pos^2 * || J_pos dq - v_des dt ||^2
       + 0.5 * w_ori^2 * || J_ori dq - w_des dt ||^2
       + 0.5 * lam^2   * || dq ||^2
       + 0.5 * w_post^2 * || dq - dq_pref ||^2

subject to:
    gain * (q_min - q) <= dq <= gain * (q_max - q)          (joint position limits)
    -v_max * dt        <= dq <= v_max * dt                  (joint velocity limits)
    (qdot_prev - a_max*dt)*dt <= dq <= (qdot_prev + a_max*dt)*dt  (optional accel limits)
```

The `0.5 * lam^2 * ||dq||^2` term above is a generic constant damping. Libraries differ: in `mink` (`kevinzakka/mink`, `FrameTask` + `solve_ik`), `position_cost`, `orientation_cost`, and `lm_damping` assemble the quadratic objective `0.5 dq^T H dq + c^T dq` passed to `qpsolvers` (e.g. DAQP, OSQP, ProxQP), and `lm_damping` is error-dependent Levenberg-Marquardt damping (the mink docs say "error-dependent"; the G8 review read the mink 1.3.0 source as `mu = lm_damping * ||weighted_error||^2`, added to the diagonal), not a constant `lam^2`. In `lerobot 0.5.1` (`lerobot/model/kinematics.py`), `Placo` solves its own soft-weighted QP with `position_weight = 1.0`, `orientation_weight = 0.01`. You can also choose whether `J_ori` is all 3 angular rows (like Option (c)) or the 2 projected `[u_pitch, u_roll]` rows (like Option (a1)) so impossible yaw never competes with position even at higher `w_ori`.

**Primary sources:**
- `kevinzakka/mink` (docs read: "Tasks and Limits" tutorial, `FrameTask(..., position_cost, orientation_cost)`, `lm_damping` as error-dependent LM damping, `ConfigurationLimit`, `VelocityLimit`; mink 1.3.0 source inspected by the G6 and G8 reviews, not in this correction pass).
- `lerobot 0.5.1` (`lerobot/model/kinematics.py::RobotKinematics`, using `Placo` `add_frame_task` + `configure(..., "soft", 1.0, 0.01)`; verified directly in local `.venv`). Placo docs read: a frame task lumps a position and an orientation task, and `configure(name, "soft", w_pos, w_ori)` sets their two weights.
- Escande, Mansard, Wieber (2014), *"Hierarchical quadratic programming: Fast online humanoid-robot motion generation"*, IJRR, Vol. 33(7), pp. 1006-1028, DOI `10.1177/0278364914521306` (bibliographic record read; open-access PDF opened: priority hierarchy that "can consider inequalities at any level", solved with a hierarchical active-set method).

**Fit with existing architecture:**
- **Project-goal tension:** `CLAUDE.md` states that writing kinematics from scratch (not calling an IK library) is a deliberate goal. Adopting `mink` pulls in `mujoco` + `qpsolvers` and replaces Jaime's `FKinBody`/`JacobianBody`, and adopting `Placo` replaces them with Pinocchio/C++.
- **Middle ground (custom 5-variable QP):** You *can* keep 100% of Jaime's `kinematics/core.py` (`FKinBody`, `JacobianBody`) and write a QP step in `bridge/` (roughly 50 lines, an estimate) calling a lightweight QP backend (e.g. `qpsolvers` / `daqp` / `osqp`, or `scipy.optimize.lsq_linear` for simple box bounds), which could unify G6 (joint limits) and G8 (orientation) into one solver. Note that a QP drops the strict T3 uniform-scaling rule when constraints bind (by design: it bends velocity direction around limits rather than deadlocking).

---

## 4. Behavior on unreachable orientations and near singularities (with SO-101 measurements)

To test these claims directly on the SO-101 URDF without touching `kinematics/`, `bridge/`, or `tests/`, we ran a standalone benchmark in `experiments/ik_orientation/compare_orientation_ik.py` (`SEED = 20261207`, importing `kinematics.core` and `urdf.parser` read-only). Full outputs are saved in `experiments/ik_orientation/results.json` and plotted in `docs/media/tests/g8_ik_orientation_comparison.png`.

The iterative solver in Experiments 1 to 4 (`solve_iterative`) is a benchmark solver, not `kinematics.ik.IKinBodyDLS`. The differences, each of which changes convergence rates and failure modes (most visibly in Experiments 1B and 4):

- errors: decoupled `R^T (p_d - p)` and `log(R^T R_d)`, not `MatrixLog6` of the pose error;
- step: the norm of each joint step is capped at 0.5 rad;
- early exit when a step is below 1e-5 rad;
- `maxiters = 80`, not 200;
- its own `dls_pinv`, not `dls_operator`;
- joints are clamped to the URDF limits every iteration (as `IKinBodyDLS` also does).

So the success rates below are rates for this solver, not for `IKinBodyDLS`. Experiment 5 is a separate simplified velocity loop, described in 4.4.

Reproducibility: rerun on 2026-12-07 and again on 2026-12-08 in the Linux VM (numpy 2.2.6); the two reruns agree on every non-timing value in `results.json`. Against the original run (before the correction pass, `results.json.bak-2026-12-07`), Experiments 1 to 3 reproduce exactly (Experiment 5 changed on purpose, with the set C caps); in Experiment 4, iterations that never converge at a joint stop are sensitive to floating point, and `a_pr (w=0.2)` moved by about 1.5 mm (median), other entries by under 0.4 mm. Treat Experiment 4 figures as good to about 2 mm. Timings vary by roughly 10 to 30% between runs; those quoted below are from the 2026-12-08 run.

### 4.1 Reachable targets and the `|wrist_roll| = 90 deg` body-row trap

- **Experiment 1A (150 random reachable targets, teleop-like warm start +/-0.2 rad = +/-11.5 deg, tolerance `ev = 5 mm`, `eomg = 0.01 rad = 0.57 deg`):**
  - `a_pr (w=0.2)`, `a_pr_angle (w=0.2)`, `b_ns (lam2=0.05)`, `c_wdls (w=1.0, 0.3, 0.1, 0.03)`, and `d_analytic` all achieve **100.0% full-pose convergence** (1.2 to 1.9 ms/solve in pure Python in this run; 0.33 ms for `d_analytic`).
  - `c_wdls (w=0.01)` drops to **99.3%** and takes about 5x longer than the larger weights (6.26 ms vs 1.19 to 1.22 ms for `w = 1.0` to `0.1`) because `w_ori = 0.01 = lam` halves the orientation step size.
  - `b_ch` (Chiaverini simplified projection) reaches **96.0%** and takes **12.62 ms** (about 10x slower) because dropping `(J_2 N_1)^+` slows orientation convergence.
- **Experiment 1B (150 random reachable targets, larger +/-0.6 rad = +/-34 deg jump):**
  - `d_analytic` reaches **100.0%** (no local minima), `c_wdls (w=0.1, 0.03)` reach **100.0%**, `a_pr_angle` reaches **99.3%**, `a_pr` and `b_ns` reach **98.0%**, `c_wdls (w=0.01)` drops to **94.7%** (13.86 ms), and `b_ch` drops to **75.3%** (27.69 ms).
- **Experiment 2 (100 reachable targets with `|wrist_roll| in [75, 105] deg`, +/-0.2 rad warm start):**
  - `a_naive` (dropping body row 0 `omega_bx`) drops to **92.0%** and slows from 2.06 ms (its Experiment 1A time) to 7.67 ms, about 3.7x, consistent with the `|wrist_roll| = 90 deg` body-row trap.
  - `a_pr`, `a_pr_angle`, `b_ns`, `c_wdls (w=0.1)`, and `d_analytic` all stay at **100.0%** (0.32 to 1.23 ms).

### 4.2 Unreachable orientation #1: impossible yaw (`+30 deg` world-z yaw at a reachable pose)

**Experiment 3** starts each solver *already sitting on a reachable pose* (100 non-vertical poses with `|phi| <= 60 deg`) and injects an unreachable `+30 deg` world-z yaw into `R_d`. Ideally, the arm should hold its position (`0 mm` drift):

| Method | Pos `< 5 mm` | Pos drift med / p95 / max (mm) | Final SO(3) ori err med (deg) | Pitch / Roll p95 change (deg) | What visibly happens |
|---|---:|---:|---:|---:|---|
| `(a) a_naive (w=0.2)` | 54.0% | 2.68 / 179.73 / 560.65 | 30.70 | 69.87 / 27.11 | Breaks down: roll mixes yaw into body `omega_y`, twisting pitch and moving position |
| `(a1) a_pr (w=0.2)` | 96.0% | **0.00 / 3.42 / 38.00** | 25.05 | 4.29 / 26.07 | Holds position in 96% of poses (4% above 5 mm, max 38.0 mm); `wrist_roll` takes the `sin(phi)*yaw` component. This is a first-order projection of the log error onto the pitch and roll axes, not shown to be the nearest achievable orientation |
| `(a2) a_pr_angle (w=0.2)` | **100.0%** | **0.00 / 0.00 / 0.00** | 30.00 | **0.00 / 0.00** | No change by construction: the solver is given the true target pitch and roll, so yaw never enters (see the input-mapping caveat under (a2)) |
| `(b1) b_ns (Nakamura)` | 94.0% | **0.07 / 5.66 / 54.98** | 24.70 | 4.17 / 25.86 | Near-zero median drift; 6% of poses above 5 mm (p95 5.66 mm, max 54.98 mm), leaking position through damped `N_1` plus clamping |
| `(b2) b_ch (Chiaverini)` | **100.0%** | **0.17 / 0.50 / 2.70** | 29.95 | 0.21 / 1.42 | Holds position (the small secondary step keeps damped leakage small) |
| `(c) c_wdls (w=1.0)` | 2.0% | **126.83 / 186.04 / 709.22** | 2.93 | 0.26 / 6.20 | Swings the arm about 13 cm sideways via `shoulder_pan` toward the impossible yaw |
| `(c) c_wdls (w=0.3)` | 2.0% | **59.44 / 78.17 / 80.50** | 14.13 | 2.33 / 18.47 | Still drags gripper ~6 cm sideways |
| `(c) c_wdls (w=0.1)` | 7.0% | **10.73 / 18.61 / 23.08** | 21.71 | 3.75 / 24.36 | Drags gripper ~1.1 cm sideways |
| `(c) c_wdls (w=0.03)` | 99.0% | 1.06 / 2.48 / 8.65 | 24.29 | 4.10 / 25.72 | ~1 mm drift, orientation still responsive |
| `(c) c_wdls (w=0.01)` | **100.0%** | **0.12 / 0.31 / 2.40** | 24.71 | 4.14 / 25.84 | Same nominal weight as `lerobot`'s Placo default (equivalence not shown); ~0.1 mm drift, slower orientation |
| `(d) d_analytic` | **100.0%** | **0.00 / 0.01 / 0.01** | 30.00 | **0.00 / 0.00** | Exact hold (yaw is not an input) |

### 4.3 Unreachable orientation #2: infeasible pitch (`+60 deg`, pushing joints into limits)

**Experiment 4** takes 100 poses where the target position `p_true` is reachable, but the requested pitch (`phi + 60 deg`) is confirmed infeasible by `d_analytic` (violates `wrist_flex` / `shoulder_lift` limits or 2-link wrist-center reach). This shows a failure mode of the iterative DLS benchmark solvers combined with per-joint clamping (the QP option (e) was not tested):

| Method | Pos `< 5 mm` | Pos drift med / p95 (mm) | Pitch err p95 (deg) | Why this happens |
|---|---:|---:|---:|---|
| `(a1) a_pr (w=0.2)` | 5.0% | 50.10 / 138.82 | 77.09 | With a joint clamped at its stop the 5x5 problem is effectively non-square; the clamped step drags position about 5 cm |
| `(a2) a_pr_angle (w=0.2)` | 4.0% | 53.96 / 201.27 | 84.94 | Same mechanism |
| `(b1) b_ns (Nakamura)` | **5.0%** | **38.04 / 171.97** | 89.78 | Interaction with clamping: `dq_2` pushes `wrist_flex` past its stop while moving shoulder/elbow to cancel EE motion; `np.clip` cuts only `wrist_flex`, which takes `dq_2` out of `null(J_1)` and drags the EE about 3.8 cm (median) |
| `(b2) b_ch (Chiaverini)` | **70.0%** | **0.33 / 31.23** | 59.08 | Small un-inverted `dq_2` lets primary `dq_1` hold position much better at stops |
| `(c) c_wdls (w=0.1)` | 11.0% | 34.97 / 171.57 | 78.23 | `w=0.1` still pulls position ~3.5 cm when pitch hits a stop |
| `(c) c_wdls (w=0.01)` | **69.0%** | **0.75 / 51.25** | 59.10 | Very low `w_ori` keeps median drift under 1 mm even at joint stops |
| `(d) d_analytic` | 100.0%* | 0.00* | 60.00* | Returns no solution (`[]`) and stays at the last pose (no partial rotation toward the requested pitch) |

**Link between G8 and G6 (joint limits):**
Putting orientation in the null space (`b_ns`) protects position from impossible yaw (0.07 mm median drift) but, in this benchmark, not from joint-limit-blocked pitch when per-joint clipping is applied afterwards. Clipping a joint inside a null-space step breaks the null-space identity `J_1 dq_2 = 0` (the same mechanism `PLAN.md` describes for velocity clipping). To keep position stationary when pitch hits a joint stop, you need either:
- a limit-aware secondary step (for example **SNS** from G6, or disabling saturated joints inside `N_1` / `J_2_bar`, or **QP** Option (e)), OR
- a very small orientation weight (`w_ori ~ 0.01`, or Chiaverini `b_ch`), accepting slower orientation response.

### 4.4 Near singularities, and a simplified velocity loop (Experiment 5)

There are four distinct singularities to understand on the SO-101. For each, the question is which task Jacobian loses rank.

1. **Elbow-stretched / inner-fold singularity (`delta = 0` at `elbow_flex = -73.82 deg`, or `delta = 180 deg`):** The 2-link shoulder-elbow chain loses radial velocity. The 3x5 position Jacobian does NOT lose rank there, because `wrist_flex` can still move the gripper radially: at `theta = (0, -10, -73.82, theta_4, 20) deg` its smallest singular value is 0.024 (`theta_4 = 10`), 0.035 (`theta_4 = -40`) and 0.056 (`theta_4 = 30`). It only becomes singular when all three links are aligned (`theta_4` near -5.05 deg: 0.00026). What is singular at `delta = 0` is the 5-D task with pitch held, `[u_pitch, u_roll, v_b]` (smallest singular value 4.2e-6 at all four `theta_4` values), and the full 6x5 `Jb` (also 4.2e-6): once pitch is fixed, the planar 3R chain loses one direction. Full singular values at `theta_4 = 10 deg`: position `[0.525, 0.0996, 0.024]`; 5-D task `[1.80, 1.39, 0.171, 0.0664, 4.2e-6]`; 6x5 `Jb` `[1.80, 1.40, 0.209, 0.171, 4.2e-6]` (`experiments/ik_orientation/check_singularity_leakage.py`). So the current position-only IK is not singular at `delta = 0`, while options (a) and (c), the secondary task of (b), and (d) are. DLS variants stay bounded there because `lam > 0`; analytic `(d)` turns small hand motions into large joint jumps (`d(beta)/d(r) -> infinity`). (QP `(e)` is expected to stay bounded through its regularisation; untested.)
2. **Overhead shoulder singularity (`r_xy -> |y_arm| <= 8.07 mm`, gripper directly above `shoulder_pan` axis):** `shoulder_pan` can no longer move the gripper sideways smoothly; DLS stays bounded through damping, whereas analytic `(d)` flips pan by 180 deg across the axis.
3. **Vertical-gripper orientation singularity (`phi = +/-90 deg`, top-down grasp):** `wrist_roll` and `shoulder_pan` axes become parallel, so the 3x5 orientation Jacobian `J_omega` drops to rank 2 (`sv = [1.732, 1.414, 0]`). The 5x5 task `[u_pitch, u_roll, v_b]` stays full rank at the tested poses (smallest singular value 0.0725 and 0.0776, see 2.3), and in Experiment 5 Case 2 `(a1)`, `(b1)` and `(c)` reach a top-down target. `(a2)` was not run in Experiment 5, and `(e)` was not tested.
4. **Algorithmic singularity in `(b1)` (`J_2 @ N_1` losing rank):** Occurs both permanently along the yaw axis (rank 2 out of 3) and transiently near elbow stretch (where planar self-motion collapses). Solved by damping `J_2_bar` with `lam_2` (e.g. `0.05`) or using Chiaverini's `(b2)` / QP `(e)`.

**Experiment 5 (simplified velocity loop, `dt = 1/30 s`, `Kp = 10/s` on position and orientation, `lam = 0.01`, `lam_2 = 0.05`, 3 s = 90 ticks, set C caps):**

This is NOT the T3 law in `bridge.RobotArm.velocity_step`. It has no `theta_pref` posture term, no `null_cap` budget split between task and null terms, no acceleration ramp (`accel_ramp_s`) and no `dt_max` handling. Each tick computes one differential step for the option under test, scales it uniformly so no joint exceeds `VEL_MAX_DPS`, integrates it, and clips joints at the URDF limits. The caps are set C, `VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3)` deg/s (decisions.md D2.1/D2.2), read from `bridge/bridge.py` by the script, which stops with an error if they differ from set C. Read it as a kinematic rollout of each option under the set C velocity box, not as a test of `velocity_step`. "Scaled ticks" counts ticks where the uniform scale was below 1, and the joint names say which joint set the scale on those ticks.

| Stress scenario | `a_pr (w=0.2)` | `b_ns (lam2=0.05)` | `b_ch (lam2=0.05)` | `c_wdls (w=0.1)` | `c_wdls (w=0.01)` |
|---|---|---|---|---|---|
| **Case 1: +30 deg unreachable yaw at NEUTRAL** (final pos / peak `\|qd\|`) | 0.00 mm / 37.1 deg/s | 0.12 mm / 28.1 | 0.20 mm / 8.9 | 17.35 mm / 37.2 | 0.20 mm / 14.0 |
| Case 1 scaled ticks | 0 | 0 | 0 | 0 | 0 |
| **Case 2: move to vertical-down grasp (`phi=90, roll=45`)** (final pos / final ori / peak `\|qd\|`) | 0.00 mm / 0.00 deg / 112.6 | 0.00 mm / 0.00 deg / 115.3 | 0.01 mm / 4.21 deg / 85.2 | 0.00 mm / 0.00 deg / 106.6 | 0.01 mm / 0.79 deg / 75.5 |
| Case 2 scaled ticks (of 90) | 34: wrist_roll 20, wrist_flex 14 | 34: wrist_roll 20, wrist_flex 14 | 30: wrist_roll 16, wrist_flex 14 | 34: wrist_roll 19, wrist_flex 15 | 32: wrist_roll 19, wrist_flex 13 |
| **Case 3: move into elbow-stretched configuration (`delta=0`)** (final pos / final ori / peak `\|qd\|`) | 0.05 mm / 0.00 deg / 44.3 | 0.01 mm / 0.00 deg / 49.8 | 0.01 mm / 0.98 deg / 44.3 | 0.05 mm / 0.01 deg / 44.3 | 0.02 mm / 0.58 deg / 54.0 |
| Case 3 scaled ticks (of 90) | 11: wrist_roll 11 | 11: wrist_roll 11 | 11: wrist_roll 11 | 11: wrist_roll 11 | 8: wrist_roll 8 |

Notes on the numbers (per-joint peaks are in `results.json`, key `peak_qd_per_joint_dps`):

- Case 1: no tick was scaled. Every method ends with about 26 to 30 deg of orientation error, since the yaw is unreachable; `c_wdls (w=0.1)` buys about 4 deg of it (26.07 deg final) with 17.35 mm of position drift. The peak for `a_pr` is `wrist_roll` (37.1 deg/s) and for `c_wdls (w=0.1)` it is `shoulder_pan` (37.2 deg/s).
- Case 2: the peaks (75.5 to 115.3 deg/s) are on `shoulder_lift`, under its 120.2 deg/s cap. `wrist_flex` and `wrist_roll` reach their caps (63.6 and 44.3 deg/s) in every method, and `wrist_roll` is the joint that sets the uniform scale most often (16 to 20 of 90 ticks), then `wrist_flex` (13 to 15).
- Case 3: the target sits where the 5-D task is singular (smallest singular value 4.2e-6, see item 1), yet every method ends within 0.05 mm. `wrist_roll` (20 deg roll change) is the only joint that set the scale. Peaks above 44.3 deg/s are other joints (`elbow_flex` 49.8 for `b_ns`, `wrist_flex` 54.0 for `c_wdls (w=0.01)`).
- `b_ch` and `c_wdls (w=0.01)` hold position within 0.20 mm in Case 1 but leave 0.6 to 4.2 deg of orientation error after 3 s in Cases 2 and 3.

So within this simplified loop and these three cases, `wrist_roll` at 44.3 deg/s is the binding joint for reorientation speed under set C. How this carries over to `velocity_step` (with its `null_cap` split and acceleration ramp) was not tested.

See figure: `docs/media/tests/g8_ik_orientation_comparison.png`.

### 4.5 Relation to decision D1 (joint limits)

`agent-tickets/decisions.md` D1 keeps per-joint clipping (option (a) of `docs/research/joint-limits-velocity-ik.md`) as the baseline for the hardware A/B and says to revisit it after this research and the A/B. Its rationale includes this premise: "If orientation rows are added for hand teleop, the task becomes 5-D on 5 joints, no redundancy remains, SNS degrades to uniform scaling (which deadlocks) and (d) has nothing to act on". Here "(d)" is null-space limit avoidance in the joint-limits document, not option (d) of this one. How that premise holds up depends on how orientation is added:

- **One-level tasks, options (a) and (c):** the premise holds. With pitch and roll in the same task as position, (a) is a 5-D task on 5 joints and (c) is a 6-D weighted task on 5 joints. `N` is about 0 away from singularities, so neither a posture term nor null-space joint-limit avoidance has anything to act on, and SNS applied to the whole task has no null space to move motion into.
- **Task priority, option (b):** the premise does not hold as stated. The primary task stays 3-D (position) on 5 joints, so 2 DOF of redundancy remain relative to it. SNS applied to the primary (position) task could, at a saturated joint, give up part of the lower-priority orientation task instead of falling back to uniform scaling. This document did not test SNS with (b); that behaviour is what the formulation implies, not a measurement. What D1 gets right for (b) as well: below orientation, a tertiary posture or limit-avoidance term has a null space of dimension 0 when both pitch and roll are active.
- **Partial orientation (pitch only or roll only) at the same priority as position:** a 4-D task on 5 joints, so 1 DOF of redundancy remains and the premise does not hold.
- **Evidence on clip combined with (b):** in Experiment 4 (requested pitch blocked by a joint limit), per-joint clamping combined with (b1) dragged the end-effector 38.04 mm (median) and 171.97 mm (p95); with (b2) the figures were 0.33 mm and 31.23 mm. These come from the position-level iterative benchmark solver `solve_iterative` (`np.clip` to the URDF limits after every iteration), not from T3's `velocity_step` with `_apply_joint_limits`, so they are not a measurement of the T3 clip.
- **Not measured here:** SNS or saturated-joint masking combined with (b), a QP (e), and the clip in the actual T3 velocity path with orientation rows.

---

## 5. Side-by-side comparison table

| Option | Controllable input | Immune to impossible yaw? | Position held if pitch hits a joint limit? | Behavior near singularities | Fits `dls_operator`, `LINEAR_ROWS`, T3 velocity law | What happens to `theta_pref` posture null space | Impl. complexity & deps |
|---|---|---|---|---|---|---|---|
| **(a1) Arm-plane 5-DOF rows `[u_pitch, u_roll, v_b]`** | Any 4x4 `T_sd` (projects `e_w` onto pitch & roll) | Mostly (median 0.00 mm; 4% of poses above 5 mm, max 38.0 mm; passes the `sin(phi)*yaw` component to roll) | No in the benchmark (50 mm median drift at `w=0.2` with in-loop clamping; only `w=0.2` tested) | Bounded via `lam`; avoids `roll=90` trap; full rank at `phi=90` (tested poses); 5-D task singular at the stretched elbow (4.2e-6) | Needs a 5x6 projection matrix instead of static `LINEAR_ROWS`; fits `velocity_step` | **Rank 0** when both pitch & roll active (1 DOF left if only one active) | **Low** (~15 lines pure numpy) |
| **(a2) Explicit `(phi, rho, p)` 5-DOF rows** | Scalar `(p_d, phi_d, rho_d)`; needs a defined mapping from the hand's camera-frame Z-X-Y angles (`hand_probe.py`), which are not `phi` and `rho` | Inside the IK yes, by construction (0.00 mm, yaw never enters); for the whole pipeline it depends on the hand-to-arm mapping | No in the benchmark (54 mm median drift at `w=0.2`) | Bounded via `lam`; Euler pitch/roll extracted from a hand frame has gimbal lock at `\|pitch\|=90`; 5-D task singular at the stretched elbow | Same as `(a1)`; input mapping from `palm_frame_angles_deg` still to define | **Rank 0** when both pitch & roll active | **Low** (~15 lines pure numpy) |
| **(b1) Task priority (Nakamura / Siciliano-Slotine)** | Any 4x4 `T_sd` (full `e_w` projected into `N_1`) | Mostly (median 0.07 mm; 6% of poses above 5 mm, p95 5.66 mm, max 54.98 mm) | No with per-iteration clip in the benchmark (38 mm median); limit-aware `N_1` / SNS on the position task UNTESTED | Needs `lam_2 > 0` on `J_2 N_1` for algorithmic singularities; primary (position) task not singular at the stretched elbow | Reuses `dls_operator(..., position_only=True)` `(J_1^+, N_1)` and T3's split task/null velocity budget | **Rank 0** (orientation replaces `theta_pref` in `N_1`) | **Low-Medium** (~25 lines pure numpy) |
| **(b2) Task priority (Chiaverini simplified)** | Any 4x4 `T_sd` | Yes in the benchmark (0.17 mm med, 0.50 mm p95, max 2.70 mm) | Mostly in the benchmark (0.33 mm med, 31 mm p95) | No `(J_2 N_1)` inverse, so no algorithmic singularity from it; slow orientation convergence (about 10x slower) | Same as `(b1)`, simpler secondary step | **Rank 0** | **Low** (~15 lines pure numpy) |
| **(c) Full 6-D weighted DLS (`w_ori` soft)** | Any 4x4 `T_sd` | Only with small `w_ori` (median `w=0.1` -> 10.7 mm; `w=0.01` -> 0.12 mm) | Only with small `w_ori` in the benchmark (`w=0.01` -> 0.75 mm med; `w=0.1` -> 35 mm) | Bounded via `lam`; `w_ori <= lam` makes orientation slow (6.3 to 13.9 ms per solve in the 2026-12-08 run); 6x5 `Jb` singular at the stretched elbow | One 6-weight vector in `dls_operator`; same nominal weight as `lerobot`'s Placo default `0.01` (equivalence not shown) | **Rank 0** (uneven leakage when `w_ori ~ lam`) | **Very low** (~10 lines pure numpy) |
| **(d) Analytic 5-DOF decoupling** | Scalar `(p_d, phi_d, th5_d)` | Yes (0.00 mm; yaw is not an input) | No compromise: returns no solution (`[]`) and stays at the last pose | Large joint jumps near elbow stretch (`delta=0`) and the overhead pan axis | Limited: position-level map, hard-codes URDF link lengths, bypasses PoE `Blist`/`dls_operator`/`velocity_step` | **None** (discrete branch pick only: elbow-up vs elbow-down) | **Medium** (~45 lines numpy + external infeasible fallback) |
| **(e) QP differential IK (`mink` / `Placo` / custom QP)** | Any 4x4 `T_sd` (can weight all 6 or `[u_pitch, u_roll, v_b]`) | Depends on `w_ori` (expected yes with HQP or a 2-row `[u_pitch, u_roll]` cost; UNTESTED) | Expected, UNTESTED: joint limits are QP constraints, so there is no separate clip step; not benchmarked here | Regularisation (mink: error-dependent LM damping); untested here; G6 argues (not measured: (e) was not prototyped in G6) that a weighted QP avoids the straight-line deadlock on non-convex chords | Mixed: `mink`/`Placo` break from-scratch rule; a custom 5-var QP over `JacobianBody` could take the place of the task step in `velocity_step` (not prototyped), and drops strict uniform scaling when limits bind | Soft low-weight `PostureTask` (only acts along free/weakly-weighted DOFs) | **Medium** (custom 5-var QP + solver dep) to **High** (`mink`/`Placo`) |

*(Note on naive body-row slicing `Jb[[1,2,3,4,5]]`: omitted from the viable options table because it loses rank near `|wrist_roll| = 90 deg` and reaches 179.73 mm p95 position drift under +30 deg yaw in Experiment 3.)*

---

## 6. Trade-offs and open choices for Jaime

Nothing below is decided, and this document does not choose an option. Each item is a design choice for Jaime before touching `kinematics/` or `bridge/`:

1. **Input contract from hand tracking:** does the hand pipeline give the IK two arm angles (`phi_d`, `rho_d`) or a full palm rotation `R_d`? Two angles suit `(a2)` and `(d)` and keep yaw out of the IK, but they need a defined mapping from `palm_frame_angles_deg`'s camera-frame Z-X-Y `(roll_deg, pitch_deg)` (reference pose, signs, offsets, what happens at the clutch); that function's roll convention bug was fixed on 2026-12-07, and pre-fix CSV roll values need + 180 deg. Its roll sign is also the same for both hands in image terms, so the same anatomical twist reads + for a right hand and - for a left hand (an open question in the hand-probe fixes report). A full `R_d` suits `(a1)`, `(b)`, `(c)` and `(e)`, avoids Euler gimbal lock near top-down grasps, and lets `wrist_roll` take over world yaw when the gripper points down.
2. **Position priority versus compromise:** when the hand asks for an orientation that conflicts with position (impossible yaw, or a pitch that hits a joint limit), should position always win, or is some position error acceptable to get the wrist angle closer? Measured in the benchmark: `(a1)`/`(a2)` hold position against yaw but drift about 5 cm (median, `w_ori = 0.2`) when pitch hits a stop with clamping; `(b1)` holds against yaw but drifts 38 mm (median) at a stop with clamping; `(b2)` and `(c)` with `w_ori = 0.01` drift under 1 mm (median) in both cases but converge orientation more slowly; `(e)` was not tested.
3. **D1 revisit (joint limits):** if orientation goes in as a lower-priority task `(b)`, 2 DOF of redundancy remain under the position task (Section 4.5), so D1's premise that SNS would degrade to uniform scaling does not apply to that option. Does per-joint clipping stay the joint-limit rule, given the Experiment 4 drift at joint stops (benchmark solver, not the T3 path)? Or should joint limits and orientation be designed together (SNS on the position task, masking saturated joints in `N_1`, or a QP)?
4. **How many orientation DOFs to enable first:** pitch and roll together, only one of them at first, or behind a switch? With both on, `theta_pref` has no freedom left to act on (`3 + 2 = 5`); with one on, 1 DOF remains. Locking pitch also shortened the usable approach in the RAI experiment (`SESSION-NOTES-2026-12-07.md`).
5. **Speed budget under set C:** with `VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3)`, how much joint speed goes to orientation and how much to position? `wrist_roll` (44.3 deg/s) is the tightest cap; in Experiment 5 it set the uniform scale on 16 to 20 of 90 ticks of the top-down move and on all scaled ticks of the stretched-elbow move. If orientation goes into the T3 null term `(b)`, `null_cap` must stay below 44.3 deg/s, and whatever it takes is removed from every joint's task budget (`v_max - null_cap`). The current `VEL_NULL_CAP_DPS = 12 deg/s` was sized for posture settling.
6. **Near full extension:** with pitch held, the 5-D task is singular at the stretched elbow (smallest singular value 4.2e-6), while the current position-only task is not (0.024 or more at the tested wrist angles). Accept damped behaviour there, or limit pitch requests near full reach?
7. **Role of the closed form `(d)`:** live controller, a reachability check before commanding (is this `(p, pitch, roll)` feasible?), or none? It solves reachable poses in about 0.3 ms with no local minima but has no graceful fallback on unreachable ones and bypasses `Blist` and `velocity_step`.
8. **Solver dependency for `(e)`:** `CLAUDE.md` makes from-scratch kinematics a deliberate goal. Is a small custom QP over Jaime's own `JacobianBody` (with a QP backend such as `qpsolvers`/`daqp`/`osqp`) acceptable, or should the solver stay pure NumPy?

---

## 7. Sources

### Verified directly in this repository / local environment
- `kinematics/core.py`, `kinematics/ik.py` (`IKinBodyDLS`, `dls_operator`, `LINEAR_ROWS`)
- `urdf/parser.py`, `urdf/so101_new_calib.urdf` (exact joint screw axes, link lengths, 2.79 deg static roll offset, 7.902 mm gripper-frame radial eccentricity)
- `bridge/bridge.py` (`RobotArm.solve`, `RobotArm.velocity_step`, T3 limiter geometry, `VEL_MAX_DPS` set C, `VEL_NULL_CAP_DPS`, `validate_velocity_params`)
- `agent-tickets/decisions.md` (D1 joint limits, D2.1/D2.2 velocity caps set C)
- `experiments/rai_offset_compliance/trajectory.py` and `SESSION-NOTES-2026-12-07.md` (local `lock_orientation` workaround and reach shrinkage)
- `docs/research/hand-teleop-sota.md` and `perception/hand_probe.py` (`palm_frame_angles_deg`, hand orientation noise/occlusion limits)
- `PLAN.md` (T3 uniform scaling rule, damped-projector leakage bound `(lam/2) ||qdot_null||`; see the leakage note under option (b) for what that bound does and does not cover)
- Local `lerobot 0.5.1` install (`.venv/Lib/site-packages/lerobot/model/kinematics.py::RobotKinematics`): Placo soft frame-task defaults `position_weight = 1.0`, `orientation_weight = 0.01`, one `solver.solve(True)` per call.
- `experiments/ik_orientation/compare_orientation_ik.py` (Experiments 1 to 5) and `experiments/ik_orientation/check_singularity_leakage.py` (singular values at the stretched elbow and vertical poses, leakage ratios, body pitch-axis rows).

### Primary literature and external libraries

Opened on 2026-12-07 for the correction pass and reopened on 2026-12-08 to confirm the labels (Pieper scan, Wampler, Nakamura and Hanafusa, Nakamura et al., Siciliano and Slotine, Chiaverini 1994 and 1997, Buss, Huo and Baron, Escande et al., Chiche et al., Lynch and Park slides and preprint table of contents, mink and Placo docs). Labels: "full text read", "record and abstract read" (full text not opened), "docs read". Bibliographic details of every entry were also checked in `agent-reports/G8-review.md`.

- C. W. Wampler, *"Manipulator Inverse Kinematic Solutions Based on Vector Formulations and Damped Least-Squares Methods"*, IEEE Transactions on Systems, Man, and Cybernetics, Vol. SMC-16, No. 1, pp. 93-101, 1986, DOI `10.1109/TSMC.1986.289285`. Record and abstract read (scilit); full text not opened.
- Y. Nakamura and H. Hanafusa, *"Inverse Kinematic Solutions with Singularity Robustness for Robot Manipulator Control"*, ASME Journal of Dynamic Systems, Measurement, and Control, Vol. 108, No. 3, pp. 163-171, 1986, DOI `10.1115/1.3143764`. Record and abstract read (scilit); full text not opened.
- Y. Nakamura, H. Hanafusa, and T. Yoshikawa, *"Task-Priority Based Redundancy Control of Robot Manipulators"*, International Journal of Robotics Research (IJRR), Vol. 6, No. 2, pp. 3-15, 1987, DOI `10.1177/027836498700600201`. Record (bibbase) and abstract (scilit) read; full text not opened.
- B. Siciliano and J.-J. E. Slotine, *"A General Framework for Managing Multiple Tasks in Highly Redundant Robotic Systems"*, Fifth International Conference on Advanced Robotics (ICAR '91), vol. 2, pp. 1211-1216, 1991, DOI `10.1109/ICAR.1991.240390`. Record (bibbase) and abstract (scilit) read; full text not opened.
- S. Chiaverini, B. Siciliano, and O. Egeland, *"Review of the damped least-squares inverse kinematics with experiments on an industrial robot manipulator"*, IEEE Transactions on Control Systems Technology, Vol. 2, No. 2, June 1994, pp. 123 onwards (running heads reach p. 133). Full text read (copy hosted on a personal site).
- S. Chiaverini, *"Singularity-Robust Task-Priority Redundancy Resolution for Real-Time Kinematic Control of Robot Manipulators"*, IEEE Transactions on Robotics and Automation, Vol. 13, No. 3, pp. 398-410, June 1997, DOI `10.1109/70.585902`. Record and abstract read; full text not opened.
- S. R. Buss, *"Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares Methods"*, unpublished survey, UCSD, PDF dated October 7, 2009 (an earlier 2004 version is UNVERIFIED). Full text read.
- D. L. Pieper, *"The Kinematics of Manipulators Under Computer Control"*, Stanford Artificial Intelligence Memo AI-72 / PhD dissertation, Stanford University, October 24, 1968 (DTIC AD0680036). Scan opened; abstract read.
- L. Huo and L. Baron, *"The Joint-Limits and Singularity Avoidance in Robotic Welding"*, Industrial Robot: An International Journal, Vol. 35, No. 5, pp. 456-464, 2008, DOI `10.1108/01439910810893626`. Record and abstract read; full text not opened. Six-axis robot, arc welding; used here only as an analogy (see option (a)).
- B. Siciliano, L. Sciavicco, L. Villani, and G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer-Verlag, 2009 (Ch. 3, "Differential Kinematics and Statics"). Book not opened; chapter topics taken from a 2018 course slide deck that cites it; task-priority coverage in Ch. 3 UNVERIFIED.
- K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017 (Ch. 6). Official Ch. 6 slides and the book's table of contents read; Section 6.2 book text not read.
- A. Escande, N. Mansard, and P.-B. Wieber, *"Hierarchical quadratic programming: Fast online humanoid-robot motion generation"*, International Journal of Robotics Research (IJRR), Vol. 33, No. 7, pp. 1006-1028, 2014, DOI `10.1177/0278364914521306`. Bibliographic record read (AIST); open-access PDF (LAAS) opened.
- H. Chiche, A. Jamme, T. R. Martinez, G. Gomes, *"Vision-Based Hand Shadowing for Robotic Manipulation via Inverse Kinematics"*, arXiv 2603.11383. Full text read (Sections IV-F and VI-E).
- `kevinzakka/mink`, https://github.com/kevinzakka/mink. Docs read ("Tasks and Limits" tutorial and tasks API page); mink 1.3.0 source inspected in the G6 and G8 reviews, not in this pass.
- Rhoban `Placo` (`add_frame_task`, `configure(name, "soft", position_weight, orientation_weight)`). Docs read (position, orientation and frame tasks page); local `lerobot 0.5.1` wrapper read.
