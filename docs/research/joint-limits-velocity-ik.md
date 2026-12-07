# Joint Limits in Velocity-Level Inverse Kinematics: Options and Offline Comparison

Date: 2026-12-06. Decision support for T3 open decision 1 (`RobotArm._apply_joint_limits` in `bridge/bridge.py`, Ticket G6). Nothing here changes `bridge/bridge.py`, `kinematics/`, `urdf/`, or `PLAN.md`, and no option is chosen; Section 4 compares all five options side by side and Section 5 lists the trade-offs for Jaime.

## 1. Context: why joint limits collide with the T3 limiter geometry

In `bridge/bridge.py::RobotArm.velocity_step`, the controller computes a joint velocity command at each tick `dt` from the body-frame linear Jacobian `J` (3x5, position-only) and its damped pseudoinverse `J+` and null-space projector `N = I - J+ J`:

- Primary task velocity: `qd_task = J+ R^T Kp (p_des - p)`
- Secondary posture velocity: `qd_null = N k0 (theta_pref - theta)`

`PLAN.md` locks a strict geometry rule for velocity and acceleration limits: **uniform scaling everywhere, never per-joint clipping**. Multiplying all five entries of `qd_task` by the same scalar `s in [0, 1]` preserves the vector's direction, so `J (s qd_task) = s (J qd_task)`: the end-effector arrives slower, but stays on the exact straight line toward `p_des`. Similarly, uniformly scaling `qd_null` keeps it inside the null space of `J`.

**Why joint position limits are harder than velocity limits:** The SO-101 has 5 arm joints, of which 3 pitch joints (`shoulder_lift`, `elbow_flex`, `wrist_flex`) control planar `(x, z)` reach (1 DOF of in-plane redundancy for 2D position), `shoulder_pan` controls `y`, and `wrist_roll` has almost zero effect on gripper tip position. At `THETALIST_PARK`, `elbow_flex` starts at `96.53 deg` (only `0.27 deg` from its `96.83 deg` URDF limit) and `shoulder_lift` starts at `-97.14 deg` (`2.86 deg` from `-100.0 deg`). When a joint hits its hard stop mid-motion, the controller faces an unavoidable choice: either break the straight-line direction, redistribute the motion onto the remaining redundant joints, or slow/stop the whole arm.

## 2. Plain-language and mathematical guide to the five options

### Option (a): Clip the joint (current provisional stand-in)

- **What the arm visibly does:** When one joint reaches its stop (for example, `elbow_flex` at `96.83 deg` or `wrist_flex` at `95.0 deg`), that joint simply stops moving while the other four joints keep executing their originally computed velocities. Visually, the gripper bends or swings off the straight line to the target (detouring around the joint stop), and once the remaining joints carry the arm into a configuration where the blocked joint wants to move back inward, normal straight-line tracking resumes. On the exact tick the joint hits the stop, its velocity drops abruptly to zero, which can produce a small jerk or exceed `a_max`.
- **Maths in brief:** Compute `qd` normally, integrate `theta_raw = theta + qd * dt`, then clamp element-wise:
  `theta_next = clip(theta_raw, q_min, q_max)`, and record the realised velocity `qd_real = (theta_next - theta) / dt` so `qdot_prev` does not keep pushing into the wall. Because clamping zeroes only one coordinate of `qd`, it acts as a non-uniform diagonal scaling `D qd` (`D_ii = 0` on the clamped joint, `1` elsewhere), so `J (D qd)` is no longer parallel to `v_des`.
- **Fit with existing architecture:** Already implemented as the provisional `_apply_joint_limits` body (4 lines of code). Breaks the uniform-scaling geometry rule only on ticks where a limit is active; leaves the null-space posture term untouched.
- **Implementation cost:** Zero (already written).
- **Source:** Standard position-level clamping (same rule already used per iteration in `kinematics/ik.py::IKinBodyDLS`).

### Option (b): Fold position limits into per-joint velocity bounds under uniform box scaling

- **What the arm visibly does:** As any joint approaches its position limit, the controller shrinks the allowable velocity of that joint toward zero and then scales the **entire** 5-joint velocity vector down by the same factor. Visually, the gripper stays tightly glued to the straight line to the target, **slowing down sharply as soon as any single joint nears a stop**. If the straight-line DLS command still wants to push a joint that is already sitting at its stop (`q_i = q_max` with `qd_task,i > 0`), the uniform scale factor becomes `s = 0` and **the entire arm freezes (deadlocks)** rather than letting the other joints steer around the limit.
- **Maths in brief:** Convert joint position limits into asymmetric 1-step velocity bounds:
  `qdot_min_pos = (q_min - theta) / dt <= qd <= (q_max - theta) / dt = qdot_max_pos`.
  Intersect these with the velocity box `[-v_max, +v_max]` (giving `lo_i <= 0 <= hi_i`), and compute the largest uniform scalar `s in [0, 1]` such that `lo_i <= s * v_i <= hi_i` for every joint `i`:
  `s = min(1, min_{v_i > hi_i} hi_i / v_i, min_{v_i < lo_i} lo_i / v_i)`.
  Note that `mink`'s `ConfigurationLimit` uses this same linear position-to-velocity bound form (`q_min - q <= dq <= q_max - q`, optionally scaled by a gain in `(0, 1]`, default `0.95`), except `mink` solves a QP that can shift velocity onto other joints whereas uniform scaling cannot.
- **Fit with existing architecture:** Directly generalizes `_scale_to_box` to asymmetric bounds `[lo, hi]` and preserves the uniform-scaling rule by construction. Fits the existing null-space posture term (null is uniformly scaled into the remaining room inside `[lo, hi]`). Note that if `qdot_prev` approaches a limit fast, a 1-step bound without braking distance can conflict with the acceleration limiter on the last tick before the stop.
- **Implementation cost:** Very low (~25 lines of pure numpy, no new dependencies).
- **Source:** Linear configuration-to-velocity bound verified in `kevinzakka/mink` (`src/mink/limits/configuration_limit.py`, `gain = 0.95`); also used as the position-bound shaping step in Flacco, De Luca, Khatib (IROS 2012, Eq. 5-7).

### Option (c): Saturation in the Null Space (SNS)

- **What the arm visibly does:** When one joint (say `elbow_flex` or `wrist_flex`) hits its position, velocity, or acceleration bound, the arm does **not** freeze and does **not** veer off the straight line as long as redundancy remains. Visually, the blocked joint locks smoothly at its limit while the remaining joints (`shoulder_lift`, `wrist_flex`, `shoulder_pan`) immediately compensate to keep the gripper moving straight toward the target. Only if **too many** joints saturate simultaneously (so the remaining free joints lose the rank needed to produce the 3D task velocity) does SNS smoothly scale down the task speed by the largest feasible uniform scalar `s* in [0, 1]`, keeping the exact straight-line direction. If even `s* > 0` is impossible (e.g., two of the three planar joints pinned at hard stops while the straight line cuts through the shoulder's unreachable inner hole), SNS stops cleanly (`s* = 0`) instead of leaving the line.
- **Maths in brief (Flacco, De Luca, Khatib, ICRA 2012, IROS 2012, IEEE T-RO 2015):**
  1. **Shape the joint box `[Qdot_min, Qdot_max]`:** Intersect velocity limits `[-v_max, v_max]`, 1-step position limits `[(q_min - q)/dt, (q_max - q)/dt]`, 1-step acceleration limits `[qdot_prev - a_max*dt, qdot_prev + a_max*dt]`, and discrete braking bounds (so a fast-moving joint decelerates early enough to reach the stop without exceeding `a_max`).
  2. **Initialize** the diagonal joint-selection matrix `W = I` (all joints enabled), saturated-joint velocity vector `qd_N = 0`, task scale `s = 1`, and best feasible scale `s* = 0`.
  3. **Solve the enabled-joint task:** `qd = qd_N + (J W)+ (xdot - J qd_N)`. If every joint lies inside `[Qdot_min, Qdot_max]`, stop and return `qd` (full task achieved!).
  4. **Compute the optimal task scaling factor (Algorithm 2):** Split `qd = a + b` where `a = (J W)+ xdot` and `b = qd - a`. For each enabled joint `i`, find the interval `[S_min,i, S_max,i]` of task scales `s` keeping `Qdot_min,i <= s a_i + b_i <= Qdot_max,i`. The feasible task scale is `s_cand = min_i S_max,i` (if `max_i S_min,i <= min_i S_max,i` and `s_cand >= 0`, else `0`). If `s_cand > s*`, save `(s*, W*, qd_N*)`.
  5. **Saturate the most critical joint `j = argmin_i S_max,i`:** Disable it (`W_jj = 0`) and clamp `qd_N,j` to the violated bound (`Qdot_max,j` or `Qdot_min,j`).
  6. **Check remaining rank:** If `rank(J W) < m` (no redundancy left to achieve `m = 3` task dimensions), restore the best saved `(s*, W*, qd_N*)` and output `qd_task = qd_N* + (J W*)+ (s* xdot - J qd_N*)`; otherwise loop back to step 3 (at most `n = 5` iterations).
  7. **Posture secondary task:** Project `k0 (theta_pref - theta)` into the null space of the **unsaturated** joints `N_W = W (I - (J W)+ J)`, cap its 2-norm to `null_cap`, and scale it uniformly so `qd_task + s_null qd_null` stays inside `[Qdot_min, Qdot_max]`.
- **Fit with existing architecture:** Fits cleanly with the uniform-scaling rule (when scaling is needed, it is always a single scalar `s*` on `xdot`) and with the existing null-space posture term (which simply projects through `N_W` so it never pushes saturated joints into stops). Note one architectural difference: SNS combines velocity, position, and acceleration bounds into one shaped box `[Qdot_min, Qdot_max]` rather than running three separate post-hoc scalers, and it uses `(J W)+` (which can be built right alongside `dls_operator` without modifying `kinematics/`).
- **Implementation cost:** Moderate (~90 lines of pure numpy, zero external libraries, ~2.5 ms/tick in Python on 5 DOF, well inside the 33 ms budget).
- **Sources:**
  - Open-access primary PDF read directly: F. Flacco, A. De Luca, O. Khatib, *"Prioritized Multi-Task Motion Control of Redundant Robots under Hard Joint Constraints"*, IEEE/RSJ IROS 2012 (Algorithms 1 & 2, Eq. 5-8; `https://ai.stanford.edu/manips/publications/pdfs/Flacco_2012.pdf`), citing their velocity-level ICRA 2012 paper (pp. 285-292).
  - Journal extension: F. Flacco, A. De Luca, O. Khatib, *"Control of Redundant Robots Under Hard Joint Constraints: Saturation in the Null Space"*, IEEE Transactions on Robotics, Vol. 31, No. 3, June 2015, DOI `10.1109/TRO.2015.2418582` (Sapienza IRIS postprint URL returned HTTP 403 during this session; bibliographic metadata and core algorithm verified via IROS 2012 primary PDF and IEEE/Semantic Scholar summary).

### Option (d): Joint-limit avoidance as a null-space secondary task (Gradient Projection / Weighted Least-Norm)

- **What the arm visibly does:** Instead of waiting for a joint to hit its hard stop, the arm proactively bends away from limits whenever redundancy allows. Under **Gradient Projection (GPM)**, the null-space posture pull becomes stronger near any joint limit, nudging joints back toward mid-range while the gripper keeps tracking the target; however, if the primary task demands motion into a limit faster than the null-space term can push back (or the arm has no redundancy left), GPM **cannot guarantee** the limit is respected, so a hard fallback (clip, box-scale, or SNS) is still needed. Under **Weighted Least-Norm (WLN)**, joints approaching a limit are smoothly penalized inside the pseudoinverse itself, making the arm naturally prefer moving the *other* joints before the limit is reached, and when the joint turns back away from the limit, its penalty immediately drops to 1 so it can freely leave the boundary.
- **Maths in brief:**
  - **Gradient Projection (Liegeois 1977):** Replace or augment the null-space vector `k0 (theta_pref - theta)` with `-k_lim * grad H(q)`, where `H(q)` is a convex potential that grows near `q_min, q_max`, e.g., `H(q) = (1/4) sum_i (q_max,i - q_min,i)^2 / ((q_max,i - q_i)(q_i - q_min,i))`.
  - **Weighted Least-Norm (Chan and Dubey 1995):** Define a diagonal weight matrix `W_wln = diag(w_i)` with `w_i = 1 + |dH/dq_i|` when moving toward the limit (`Delta |dH/dq_i| >= 0`) and `w_i = 1` when moving away from the limit. Compute the weighted pseudoinverse `J_W+ = W_wln^-1 J^T (J W_wln^-1 J^T + lam^2 I)^-1`. As `q_i -> q_max,i`, `w_i -> infinity`, so `W_wln^-1_ii -> 0` and joint `i` smoothly stops before hitting the limit while the remaining joints take up the task!
- **Fit with existing architecture:**
  - GPM drops straight into the existing `N @ (...)` posture term (and still obeys uniform scaling), **but** it competes with `theta_pref` and is a *soft* avoidance heuristic, not a hard limit enforcer.
  - WLN modifies the pseudoinverse weighting (`W_wln^-1` inside `J+`, which is different from the fixed unweighted `dls_operator`), keeps exact EE direction when redundancy exists, and still needs a hard backstop (e.g., clip) for unreachable targets where all joints saturate.
- **Implementation cost:** Low (~15-30 lines of pure numpy), plus tuning of barrier gains/margins.
- **Sources:**
  - A. Liegeois, *"Automatic supervisory control of the configuration and behavior of multibody mechanisms"*, IEEE Transactions on Systems, Man, and Cybernetics, Vol. SMC-7, No. 12, pp. 868-871, Dec. 1977, DOI `10.1109/TSMC.1977.4309644` (paywalled; bibliographic details and null-space gradient projection formulation verified via IEEE/Scilit abstract and Flacco 2012 ref [4]).
  - T. F. Chan and R. V. Dubey, *"A weighted least-norm solution based scheme for avoiding joint limits for redundant joint manipulators"*, IEEE Transactions on Robotics and Automation, Vol. 11, No. 2, pp. 286-292, April 1995, DOI `10.1109/70.370506` (paywalled; bibliographic details and WLN mechanism verified via ResearchGate/NASA/Semantic Scholar summaries; exact potential formula `H(q)` is standard literature form, not read directly from the paywalled PDF).

### Option (e): QP differential IK with limits as inequality constraints (e.g., `mink`)

- **What the arm visibly does:** At every tick, a small convex quadratic program (QP) finds the joint velocity `qd` that gets the end-effector velocity `J qd` as close as possible to `v_des` (plus a lower-weighted pull toward `theta_pref`) subject to **hard linear inequality constraints** for position, velocity, and acceleration simultaneously. Visually, it behaves like SNS when redundancy exists (sliding smoothly along a joint limit while keeping the gripper on target), **and** when all redundancy is exhausted (such as the `+80 deg` inner-hole chord below), instead of freezing dead at `s = 0`, the QP finds the **minimum-error compromise direction** that slides along the boundary of the feasible set toward the goal!
- **Maths in brief (verified directly in `kevinzakka/mink` `src/mink/solve_ik.py` and `configuration_limit.py`):**
  Solve at each tick:
  `min_dq  0.5 * dq^T H dq + c^T dq`
  where `H = sum_k W_k^T W_k + (lam_global + sum_k mu_k) I` and `c = -sum_k e_k^T W_k` (combining weighted task residual `||J dq - v_des dt||^2` and posture residual `w_post ||dq - k0 (theta_pref - theta) dt||^2`), subject to linear inequalities `G dq <= h`:
  - `ConfigurationLimit`: `gain * (q_min - q) <= dq <= gain * (q_max - q)` (default `gain = 0.95`)
  - `VelocityLimit`: `-v_max * dt <= dq <= v_max * dt`
  - (Optional acceleration limit: `(qdot_prev - a_max * dt) * dt <= dq <= (qdot_prev + a_max * dt) * dt`)
  Solved via `qpsolvers` (e.g., OSQP, ProxQP, DAQP, QuadProg).
- **Fit with existing architecture:** **Poor fit with two explicit project goals/rules:**
  1. `mink` itself depends on `mujoco` and `qpsolvers`, and calling an external IK library conflicts with `CLAUDE.md`'s deliberate goal of keeping kinematics from scratch (though writing a tiny 5-variable QP wrapper calling `scipy`/`osqp` over Jaime's own `JacobianBody` is possible).
  2. A weighted QP trades off task direction vs speed automatically (does **not** enforce strict uniform scaling of `qd_task` when infeasible, which is why it avoids deadlocks, at the cost of bending the EE direction when bounds conflict with `v_des`). Also, a weighted posture task leaks slightly into the primary task unless solved as a hierarchical QP.
- **Implementation cost:** High if adopting `mink` (adds `mujoco` + `qpsolvers` + model conversion); medium if writing a 5-variable QP with `osqp`/`quadprog` directly on `JacobianBody` (~60 lines + new QP solver dependency).
- **Source:** `kevinzakka/mink` source read directly on `main`: `src/mink/limits/configuration_limit.py`, `src/mink/limits/velocity_limit.py`, `src/mink/solve_ik.py` (`https://github.com/kevinzakka/mink`).

## 3. Offline measured comparison on the SO-101 model (Part B)

Standalone prototypes of **(a) clip**, **(b) box_scale**, and **(c) sns** were implemented in `experiments/t3_joint_limits/compare_joint_limits.py` using `bridge.py`'s exact `VEL_*` constants (`Kp=10/s`, `k0=3/s`, `null_cap=12 deg/s`, `VEL_MAX_DPS=[30, 84.3, 43.4, 63.6, 30]`, `ramp=0.12 s`, `lam=0.01`) and importing `kinematics/` read-only.

### 3.1 20-target sweep from PARK (10 s each, `dt = 1/30 s`, same grid as `tests/test_velocity.py`)

| Metric | (a) clip | (b) box_scale | (c) sns |
|---|---:|---:|---:|
| Targets reaching `< 1 mm` within 10 s | **20 / 20** | 16 / 20 | 16 / 20 |
| Failed targets (final error) | none | 4 (`r=0.175..0.315 @ +80 deg`: 275-396 mm) | 4 (`r=0.175..0.315 @ +80 deg`: 237-361 mm) |
| Worst final error (all 20 targets) | **0.392 mm** | 396.4 mm | 361.0 mm |
| Mean tracking error RMS (over 10 s, all 20) | **81.1 mm** | 120.7 mm | 102.0 mm |
| Mean / worst straight-line path deviation (all 20)* | 21.1 / 118.2 mm | 1.6 / 4.7 mm* | 7.6 / 22.4 mm* |
| Mean / max time to `< 1 mm` (reached targets only) | 2.61 / 4.57 s | 3.36 / 8.07 s | **1.86 / 3.27 s** |
| Targets touching a limit / total limit ticks | 11 / 448 | 11 / 1,900 | 20 / 2,022 |
| EE direction cosine on limit ticks (mean / min) | 0.6004 / -0.8891 | **0.9615 / -0.3158** | 0.9553 / -0.8299 |
| Peak joint velocity (deg/s) | 78.5 | 76.6 | 84.3 |
| Peak joint acceleration (deg/s^2) | **702.5** | 758.5 | 790.3 |
| Max position / velocity limit violation | 0.0 deg / 0.0 deg/s | 0.0 deg / 0.0 deg/s | 0.0 deg / 0.0 deg/s |
| Max acceleration limit violation (deg/s^2) | **19.1** | 396.9 | 87.8 |
| Compute time per tick (Python, us) | **1,100 us** | 2,783 us | 2,568 us |

*\*Note on path deviation:* For `(b)` and `(c)`, the 4 deadlocked `+80 deg` targets stop early along the straight line, so their small deviation reflects stopping rather than reaching the goal. On the **16 targets all three options reach**, `(c) sns` cuts the worst straight-line detour from **118.2 mm (`(a) clip`, `r=0.315 @ -40 deg`) down to 22.4 mm** while reaching the target **faster** (`1.86 s` mean vs `2.61 s` for clip and `3.36 s` for box_scale).

**Why both `(b)` and `(c)` deadlocked on all four `+80 deg` targets (critical finding):**
Inspecting `PARK -> r=0.25 @ +80 deg` shows the geometric cause clearly:
- `PARK` sits at `-69 deg` below horizontal (`shoulder_lift = -97.1 deg`, `elbow_flex = +96.5 deg`, `wrist_flex = +67.7 deg`). The straight-line chord to `+80 deg` above horizontal cuts straight across the inner hole near the shoulder pivot (`r < WS_RMIN = 0.165 m`).
- In **`(b) box_scale`**, `wrist_flex` hits `+95.0 deg` at `t = 1.3 s` while `shoulder_lift = -78.8 deg` and `elbow_flex = +49.9 deg` still have plenty of room. Because uniform scaling cannot drop `wrist_flex`, `s` drops to `0` and **freezes the whole arm immediately** (`340.1 mm` from goal).
- In **`(c) sns`**, when `wrist_flex` hits `+95.0 deg`, SNS saturates `wrist_flex = 0` and **keeps driving straight up** using `shoulder_lift` and `elbow_flex` for another ~40 mm, until `shoulder_lift` ALSO hits `-100.0 deg`! With two of the three planar joints pinned at hard stops, only 1 planar joint (`elbow_flex`) remains free, so **no feasible velocity exists along the straight line** (`rank(J W) < 3`), and SNS provably returns `s* = 0` and stops (`303.8 mm` from goal).
- In **`(a) clip`**, chopping `wrist_flex` at `+95.0 deg` breaks the straight-line direction and lets `shoulder_lift` and `elbow_flex` swing the gripper outward around the inner hole (`24.7 mm` detour on `0.175 @ +80 deg`), clearing the stop and reaching `0.1 mm` error!

This proves a fundamental trade-off on the SO-101's non-convex annulus workspace: **any controller that strictly refuses to leave the straight line to `p_des` can deadlock on large chords across the inner hole**, whereas a controller that breaks straight-line direction (`clip` or a QP compromise) detours around the hole and reaches the target.

### 3.2 Simulated perception cadence (same 4 scenarios as `tests/test_velocity.py::check_e`)

Free-running jittered camera vs ~30 Hz jittered control, raised-cosine reach-and-raise out of PARK (`r: 0.206 -> 0.29 m`, `ang: -69 -> -15 deg`):

| Scenario | Option | Track RMS (mm) | Track max (mm) | Jerk RMS (deg/s^3) | Peak v (deg/s) | Peak a (deg/s^2) | Limit ticks | Pos viol (deg) | Acc viol (deg/s^2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **20 Hz cam, 0.25 Hz, 1.5 s hold** | (a) clip | **43.9** | **102.5** | 6,389 | 77.2 | 599 | 25 | 0.0 | 43.8 |
| *(moves during null settle; hits elbow limit)* | (b) box_scale | 80.4 | 187.8 | **5,218** | 76.4 | 702 | 72 | 0.0 | 25.4 |
| | (c) sns | 48.3 | 129.9 | 13,727 | 84.3 | 703 | 157 | 0.0 | **0.0** |
| **15 Hz cam, 0.25 Hz, 1.5 s hold** | (a) clip | **45.1** | **102.4** | 8,585 | 77.6 | 670 | 28 | 0.0 | **0.0** |
| | (b) box_scale | 82.2 | 189.4 | **6,712** | 76.8 | 830 | 78 | 0.0 | 300.5 |
| | (c) sns | 49.7 | 131.0 | 16,373 | 84.3 | 703 | 168 | 0.0 | 49.6 |
| **20 Hz cam, 0.125 Hz, 1.5 s hold** | (a) clip | 23.2 | 52.6 | **3,789** | 77.2 | 402 | 27 | 0.0 | **0.0** |
| *(slower reach during settle)* | (b) box_scale | 69.0 | 150.6 | 4,394 | 62.9 | 536 | 65 | 0.0 | 6.1 |
| | (c) sns | **18.0** | **44.4** | 9,073 | 84.3 | 702 | 63 | 0.0 | 1.8 |
| **20 Hz cam, 0.25 Hz, 12.0 s hold** | (a) clip | 26.9 | 40.2 | **8,438** | 34.9 | 451 | 0 | 0.0 | 0.0 |
| *(settle finished; no position limit hit)* | (b) box_scale | 26.9 | 40.2 | **8,438** | 34.9 | 451 | 0 | 0.0 | 0.0 |
| | (c) sns | **26.6** | **38.4** | 9,428 | 36.7 | 550 | 26* | 0.0 | 0.0 |

*\*In the 12.0 s hold scenario, no position limit is hit; `(c) sns`'s 26 limit ticks are purely acceleration-bound saturations (SNS integrates the accel box inside its loop rather than as a separate post-hoc uniform blend, which gives slightly higher jerk RMS when active-set switches occur).*

See figures:
- `docs/media/tests/g6_sweep_paths.png` (EE paths on 4 representative limit-touching sweep targets, showing `(a)` detouring around limits, `(b)` freezing early, and `(c)` tracking straight until losing redundancy on `+80 deg`).
- `docs/media/tests/g6_metrics_comparison.png` (bar chart of max straight-line deviation across all 11 limit-touching targets with `X` marking deadlocks, plus tracking error over time in the 1.5 s hold cadence test).

## 4. Comparison summary across all five options

| Option | Keeps EE direction at 1 limit? | Can deadlock on non-convex chords? | Hard position limits guaranteed? | Fits uniform-scaling rule & null posture? | Offline sweep reached / worst dev | Impl. effort & deps |
|---|---|---|---|---|---|---|
| **(a) Clip** | No (detours up to 118 mm) | No (20/20 reached) | Yes | Breaks direction rule on clip ticks; posture unchanged | **20/20** / 118.2 mm | Zero (in place) |
| **(b) Uniform box scale** | Yes (slows/stops whole arm) | **Yes (freezes on 1st limit)** (16/20; 188 mm lag in cadence) | Yes | Fits both, but severely stalls on elbow limit near PARK | 16/20 / 4.7 mm (deadlocks) | Very low (~25 lines, numpy) |
| **(c) SNS** | **Yes** (shifts load to free joints) | Yes (only if >=2 planar joints lock simultaneously; 16/20) | Yes | Fits both cleanly (uniform `s*`, posture in `N_W`); higher jerk on active-set switches | 16/20 / 22.4 mm (fastest on 16 reached) | Moderate (~90 lines, numpy) |
| **(d) GPM / WLN** | GPM: yes (soft); WLN: yes while redundant | Low risk (steers away early), but needs hard fallback | **No (soft only)** | GPM drops straight into `N`; WLN replaces unweighted `J+` | Not prototyped (per ticket) | Low (~20-30 lines, numpy) + tuning |
| **(e) QP (`mink` / custom)** | Yes while feasible; best-effort slide when infeasible | **No** (slides along feasible boundary) | Yes | Breaks strict uniform scaling when infeasible; `mink` adds `mujoco`+`qpsolvers` | Not prototyped (per ticket) | Medium (custom QP) to High (`mink`) |

## 5. Trade-offs and open questions for Jaime

1. **Direction fidelity vs guaranteed non-deadlock:** On the SO-101's annulus workspace, strict straight-line direction preservation (`(b)` and `(c)`) deadlocks on large chords across the inner hole (`+80 deg` from PARK), whereas `(a) clip` detours up to 118 mm around the hole and reaches 20/20 targets. In live teleop, the operator's hand moves continuously rather than jumping from `-69 deg` to `+80 deg` in one step; do you want strict direction preservation when redundancy exists (SNS) with a fallback when `s* == 0`, or is `(a) clip`'s simpler detour behavior preferable?
2. **Eliminating `(b)` vs keeping it?** Offline testing shows `(b) box_scale` freezes the entire arm as soon as a *single* joint (`wrist_flex` or `elbow_flex`) reaches a limit, nearly doubling cadence tracking error (`80.4 mm` RMS vs `43.9 mm` for clip and `48.3 mm` for SNS) and taking up to `8.07 s` on reachable targets. Is `(b)` still of interest, or is the real choice between `(a)`, `(c)`, `(d)+(a)`, and `(e)`?
3. **SNS smoothness vs tracking speed:** On reachable targets, `(c) sns` cuts straight-line deviation by ~5x (`118 -> 22 mm`) and reaches targets ~30% faster (`1.86 s` vs `2.61 s`), but active-set switching in discrete time roughly doubled jerk RMS in the 1.5 s hold cadence test (`13,727` vs `6,389 deg/s^3` for clip). Would you want to test SNS only on position limits (keeping the smooth post-hoc uniform accel limiter outside SNS), or keep SNS for all three bounds?
4. **Soft avoidance + hard stop hybrid (`(d) + (a)` or `(d) + (c)`):** Adding a mild joint-limit avoidance gradient or WLN weighting before hitting the stop could pull `elbow_flex` away from `96.83 deg` faster at arming and prevent routine hits altogether, paired with `(a)` or `(c)` as the hard guarantee. Would you like to explore a `(d)` hybrid before deciding, or choose directly among `(a)`, `(c)`, and `(e)`?
5. **External solver dependency (`(e)`):** Does `CLAUDE.md`'s "from-scratch kinematics, no IK library" goal rule out `mink` / `qpsolvers` for T3, or is a small QP solver acceptable if you want both limit-sliding and zero deadlocks?
