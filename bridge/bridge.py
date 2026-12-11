"""
Bridge layer: converts MediaPipe landmarks into IK targets for the SO-101.
"""
import math
import time

import numpy as np

from kinematics.ik import IKinBodyDLS, dls_operator
from kinematics.core import Adjoint, TransInv, FKinBody
from urdf.parser import findMnS

M, Slist, limits = findMnS()
Blist = np.array([Adjoint(TransInv(M)) @ Slist[:, i] for i in range(Slist.shape[1])]).T

# Joint poses in the URDF frame (radians). The URDF<->motor map is identity
# (JOINT_SIGN all +1, JOINT_OFFSET 0, verified with tests/joint_check.py), so
# these are also the motor commands. Never sign-flip these to fix motor
# behaviour -- a motor sign belongs only in JOINT_SIGN.
# NEUTRAL is the mapping reference: it sets the fixed gripper orientation
# R_fixed, the held y-coordinate, and the null-space posture bias. Chosen
# central (EE ~(0.30, 0.30)). PARK is the folded physical start pose (the
# measured torque-off limp reading): it seeds theta_prev / prev_dir and is the
# ramp target at both ends.
THETALIST_NEUTRAL = np.radians([0, -37.7, 11.4, 19.2, 0])
THETALIST_PARK = np.radians([0.57, -97.14, 96.53, 67.65, 1.63])    # folded start / seed / ramp target

# --- lerobot joint-frame calibration --------------------------------------
# lerobot accepts/reports each joint in TRUE degrees referenced to the motor's
# mechanical mid-range (motors_bus._normalize, DEGREES mode). Our IK angles are
# true degrees in the URDF frame. Both are 1:1 in real degrees, so the only
# corrections are a per-joint sign and a constant offset.
#   JOINT_OFFSET[i]: lerobot degrees read when the arm is physically at URDF
#                    home (theta=0). Measured ~0 for all joints because the URDF
#                    limits are symmetric, so lerobot's mid-range zero coincides
#                    with the URDF zero. Re-measure with tests/joint_check.py.
#   JOINT_SIGN[i]:   +1 if the motor's +deg direction matches the URDF +axis,
#                    else -1. Verify per joint with tests/joint_check.py.
# Verified identity (all +1, offset 0): isolated per-joint test matched FK to the
# physical gripper at home and through the startup ramps.
JOINT_SIGN   = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
JOINT_OFFSET = np.array([0.0, 0.0, 0.0, 0.0, 0.0])   # degrees, lerobot frame

# --- reachable workspace (x-z plane, pan=0) -------------------------------
# Shoulder-pivot centre and tightest reach radius, from an annulus fit (sweeping
# shoulder_lift & elbow over their limits; true reach is ~[0.165, 0.447] m). The
# radial mapping below builds targets within [WS_RMIN, MAP_RMAX], so every target
# is reachable by construction and needs no extra clamping.
WS_CENTER = np.array([0.07, 0.18])   # (x, z) metres, shoulder pivot
WS_RMIN = 0.165                      # tightest fold (physical min reach)

# --- radial (extension) mapping -------------------------------------------
# Map the operator's ARM EXTENSION (|shoulder->wrist|) to the robot's reach
# RADIUS, and the hand DIRECTION to the EE angle about WS_CENTER. Folding the arm
# (wrist toward shoulder) shrinks the radius and curls the robot; extending it
# reaches out. This replaces a hand-position->EE-position map, under which a
# folded robot required reaching the hand ~50 cm across the torso (anatomically
# impossible), so deep folds were never commandable.
# Extension fraction over [EXT_MIN_FRAC, 1] -> reach radius over [WS_RMIN, MAP_RMAX].
EXT_MIN_FRAC = 0.2   # arm this fraction extended -> fully folded robot (WS_RMIN)
MAP_RMAX = 0.32       # radius at full extension; inside the true max so edges stay reachable
EXT_BREAK_FRAC = 0.40      # input fraction (post-floor) where the gentle segment ends
RADIUS_BREAK_FRAC = 0.30   # output fraction reached at that breakpoint

# Null-space posture bias: how hard IK pulls the redundant joints toward the
# rest posture each iteration. Keeps the elbow from folding into awkward poses
# without disturbing position tracking. 0 disables it.
NULLSPACE_GAIN = 0.3

# --- velocity-level control (PLAN T3, V4) ----------------------------------
# The velocity path (RobotArm.velocity_step) takes one damped J+ step per control
# tick as a velocity command and integrates it against the MEASURED dt. Gains
# are rates in 1/s, not per-iteration fractions: NULLSPACE_GAIN above is 30% of
# the error per DLS iteration and means nothing per second (PLAN, "Gains become
# rates").
# Status: VEL_MAX_DPS and VEL_ACCEL_RAMP_S are decided (agent-tickets/decisions.md
# D2.1-D2.3); the gains (VEL_KP, VEL_K0, VEL_NULL_CAP_DPS) are still PROVISIONAL,
# each inside the range PLAN gives. None is tuned on hardware yet. Every one is
# overridable from MarkerlessTeleopConfig
# (so from the lerobot-record CLI, e.g. --teleop.vel_kp=12).
VEL_KP = 10.0               # 1/s, task-space tracking gain (PLAN: 8-15)
VEL_K0 = 3.0                # 1/s, null-space posture gain (PLAN: 2-5)
VEL_NULL_CAP_DPS = 12.0     # deg/s, 2-norm budget of the null term (PLAN: 10-15)
# Per-joint velocity caps, deg/s (pan, lift, elbow, wrist_flex, wrist_roll): set C
# from docs/research/velocity-caps-evidence.md, i.e. change_to_change p95 x 1.2 of
# the max across markerless_c6 and three external leader-follower datasets
# (lerobot/svla_so100_pickplace, lerobot/svla_so100_sorting,
# StrandsAgents/so101_arm1_fill_trim). pan and wrist_roll take set C's values too
# but stay untested until the hand source drives them. Not tuned on hardware.
# Each cap must exceed VEL_NULL_CAP_DPS (the task term gets the rest).
VEL_MAX_DPS = (79.1, 120.2, 126.6, 63.6, 44.3)
VEL_ACCEL_RAMP_S = 0.12     # s; a_max = v_max / ramp (PLAN: 0.1-0.15)
# Constraints to respect when retuning (G4 review). velocity_step integrates one
# explicit-Euler step per tick, and a tick may be as long as dt_max (dt_max_factor
# / nominal_fps, 2/30 s = 66.7 ms at the defaults) before it is skipped. So the
# worst single step is v_max * dt_max: elbow 126.6 x 0.0667 = 8.4 deg and lift
# 120.2 x 0.0667 = 8.0 deg, under the max_relative_target=10 backstop. That bound
# is NOT enforced (the teleop cannot see the robot's max_relative_target). The task
# loop needs kp * dt_max < 2 to stay stable (kp=10 -> 0.67 at the defaults); this
# one IS enforced by validate_velocity_params.
# There is no switch to disable acceleration limiting: accel_ramp_s = 1e-3 s
# effectively disables it (the allowed per-tick speed change is then about
# 33 x v_max at 30 Hz).
DLS_LAMBDA = 0.01           # damping for the velocity path; same as IKinBodyDLS's default,
                            # and the lambda the PLAN leakage numbers were computed at


def _scale_to_box(v: np.ndarray, bound: np.ndarray) -> float:
    """Largest s in [0, 1] with |s*v_i| <= bound_i for every joint. Applied as
    ONE scalar, so the direction of v is kept (PLAN limiter geometry: uniform
    scaling everywhere, never per-joint clipping)."""
    a = np.abs(v)
    over = a > bound
    if not np.any(over):
        return 1.0
    return float(np.min(bound[over] / a[over]))


def _scale_to_norm(v: np.ndarray, cap: float) -> float:
    """Largest s in [0, 1] with ||s*v||_2 <= cap. The 2-norm is the quantity the
    PLAN leakage bound is written in, (lambda/2)*||qdot_null||, and it also keeps
    every component <= cap, which the reserved-budget split relies on."""
    n = float(np.linalg.norm(v))
    return 1.0 if n <= cap else cap / n

def validate_velocity_params(*, kp, k0, v_max, null_cap, accel_ramp_s, dt_max,
                             lam=DLS_LAMBDA, n_joints=None) -> np.ndarray:
    """Raises ValueError on any velocity-law parameter that would make
    velocity_step silently misbehave, and returns v_max as a float array.
    A negative bound flips the sign of a limiter's scale (accel_ramp_s < 0 gave a
    -36x velocity in the G4 review), zero accel_ramp_s divides by zero, and NaN
    passes every comparison. Units as velocity_step: kp, k0 in 1/s; v_max,
    null_cap in rad/s; accel_ramp_s, dt_max in s. Gains and null_cap may be 0
    (kp=0 is the open-loop test); the time constants and lam must be > 0, and
    kp * dt_max must be < 2, the stability bound of the explicit-Euler task loop."""
    def num(name, val, strict):
        try:
            f = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, got {val!r}") from None
        if not math.isfinite(f) or f < 0.0 or (strict and f == 0.0):
            raise ValueError(f"{name} must be finite and {'> 0' if strict else '>= 0'}, got {val!r}")
    num("kp", kp, False)
    num("k0", k0, False)
    num("null_cap", null_cap, False)
    num("accel_ramp_s", accel_ramp_s, True)
    num("dt_max", dt_max, True)
    num("lam", lam, True)
    try:
        v = np.asarray(v_max, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"v_max must be a list of numbers, got {v_max!r}") from None
    if v.ndim != 1 or (n_joints is not None and v.shape[0] != n_joints):
        raise ValueError(f"v_max must have one entry per joint ({n_joints}), got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"v_max must be finite, got {v.tolist()}")
    if np.any(v - float(null_cap) <= 0.0):
        raise ValueError(f"every v_max must exceed null_cap ({float(null_cap):.3f} rad/s); "
                         f"got {np.round(v, 3).tolist()}")
    if float(kp) * float(dt_max) >= 2.0:
        raise ValueError(f"kp * dt_max must be < 2 (explicit-Euler stability bound), "
                         f"got {float(kp)} * {float(dt_max)} = {float(kp) * float(dt_max):.3f}")
    return v


class RobotArm:

    def __init__(self, M, Blist, limits, *, theta_park, theta_neutral, min_cutoff=1.0, beta=1.5, d_cutoff=1.0):
        self.M = M
        self.Blist = Blist
        self.limits = limits
        # Mapping reference (held orientation + y) comes from NEUTRAL, not the
        # PARK start pose -- keeps R_fixed / held-y decoupled from the seed.
        T_rest_full = FKinBody(self.M, self.Blist, theta_neutral)
        self.T_rest = T_rest_full[:3, 3]
        self.R_fixed = T_rest_full[:3, :3]
        self.theta_prev = theta_park.copy()      # IK warm-start / hold-last seed (physical start pose)
        self._theta_park = theta_park.copy()     # kept for reset_to_park() (reconnect)
        self.theta_pref = theta_neutral.copy()   # fixed preferred posture for null-space biasing
        # Velocity path state (velocity_step). theta_prev doubles as its
        # integrator state, so to_action(theta_prev) stays the one source of the
        # commanded pose on both paths. qdot_prev is last tick's joint velocity
        # (rad/s), the reference the acceleration limiter blends from.
        self.qdot_prev = np.zeros_like(theta_park, dtype=float)
        self.vel_diag = {}                    # last velocity_step's limiter scales etc. (telemetry/tests)
        self.arm_length = None                # set by calibrate(); gates teleop until then
        self._calib_buf = []                  # arm-length samples accumulated during calibration
        # Fallback EE direction when the hand is near the shoulder: unit vector
        # from WS_CENTER to PARK's end-effector, so the first live target (before
        # a hand direction is defined) lands on PARK.
        p = FKinBody(M, Blist, theta_park)[:3, 3]
        d = np.array([p[0], p[2]]) - WS_CENTER
        self.prev_dir = d / np.linalg.norm(d)
        self._prev_dir_park = self.prev_dir.copy()   # kept for reset_to_park()
        # PARK's (x, z) in task space -- the ready-pose gate's reference point
        # (C4): teleop arms only once the live mapped target is back near here.
        self.park_xz = np.array([p[0], p[2]])
        # One-euro filter state/params (see _smooth).
        self.min_cutoff = min_cutoff   # Hz: lower = more smoothing when the hand is still
        self.beta = beta               # responsiveness: higher = less lag when moving fast
        self.d_cutoff = d_cutoff       # Hz: cutoff for the speed estimate
        self.prev_filtered = None
        self.prev_raw = None
        self.dx_filtered = None
        self.prev_time = None

    def reset_to_park(self) -> None:
        """Back to the constructor's pose state: theta_prev and prev_dir at PARK,
        velocity state at rest, last velocity diagnostics cleared, and the one-euro
        filter state (prev_filtered, prev_raw, dx_filtered, prev_time) cleared so
        the first frame after a reconnect re-initialises it. Called by
        MarkerlessTeleop.configure() so a reconnect is a clean start, as its gate
        comment promises. Does not touch calibration or the filter parameters. On
        a fresh arm this changes nothing (the position path is bit-identical)."""
        self.theta_prev = self._theta_park.copy()
        self.prev_dir = self._prev_dir_park.copy()
        self.qdot_prev[:] = 0.0
        self.vel_diag = {}
        self.prev_filtered = None
        self.prev_raw = None
        self.dx_filtered = None
        self.prev_time = None

    @staticmethod
    def _ema_alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def _smooth(self, raw: np.ndarray) -> np.ndarray:
        """One-euro filter on the 2D relative vector: heavy smoothing when the
        hand is slow/still (kills jitter), light smoothing when moving fast (low
        lag). Replaces the fixed-alpha EMA, whose single alpha forced a static
        jitter-vs-lag tradeoff."""
        now = time.perf_counter()
        if self.prev_filtered is None:
            self.prev_filtered = raw.copy()
            self.prev_raw = raw.copy()
            self.dx_filtered = np.zeros_like(raw)
            self.prev_time = now
            return self.prev_filtered

        dt = now - self.prev_time
        if dt <= 0.0:
            dt = 1e-3
        self.prev_time = now

        # Low-pass the derivative, then set the cutoff from the smoothed speed.
        dx = (raw - self.prev_raw) / dt
        self.prev_raw = raw.copy()
        a_d = self._ema_alpha(self.d_cutoff, dt)
        self.dx_filtered = a_d * dx + (1.0 - a_d) * self.dx_filtered
        speed = np.linalg.norm(self.dx_filtered)

        cutoff = self.min_cutoff + self.beta * speed
        a = self._ema_alpha(cutoff, dt)
        self.prev_filtered = a * raw + (1.0 - a) * self.prev_filtered
        return self.prev_filtered

    def start_calibration(self) -> None:
        """Begins a fresh arm-length calibration (clears any prior samples)."""
        self._calib_buf = []

    def calibrate(self, shoulder: object, wrist: object, n_samples: int = 20) -> bool:
        """Accumulates one arm-extension sample (|shoulder->wrist| in the x-y plane).
        Once n_samples are collected, sets arm_length to their median (robust to the
        odd bad landmark frame) and returns True; otherwise returns False. The caller
        keeps feeding frames until it returns True (see MarkerlessTeleop.calibrate)."""
        self._calib_buf.append(np.linalg.norm([wrist.x - shoulder.x, wrist.y - shoulder.y]))
        if len(self._calib_buf) >= n_samples:
            self.arm_length = float(np.median(self._calib_buf))
            self._calib_buf = []
            return True
        return False

    @staticmethod
    def polar(xz) -> tuple[float, float]:
        """(reach m, angle deg) of a task-space (x, z) point about WS_CENTER --
        the two quantities the radial mapping is actually built from, and the
        useful way to report how far a target is from a reference pose."""
        d = np.asarray(xz, dtype=float) - WS_CENTER
        return float(np.linalg.norm(d)), float(np.degrees(np.arctan2(d[1], d[0])))

    def map_target(self, shoulder: object, wrist: object) -> tuple[float, float]:
        """Smooths the shoulder->wrist vector and maps arm extension->reach radius,
        hand direction->EE angle. Returns the task-space target (x, z). One call
        per frame -- the one-euro filter must see true camera cadence, not the
        (slower, gated) rate solve() gets called at."""

        # Smoothed relative vector (one-euro).
        rel = self._smooth(np.array([wrist.x - shoulder.x, wrist.y - shoulder.y]))

        # Extension -> reach radius. Fraction of full arm extension over
        # [EXT_MIN_FRAC, 1] maps linearly onto [WS_RMIN, MAP_RMAX].
        ext_frac = np.clip(
            (np.linalg.norm(rel) / self.arm_length - EXT_MIN_FRAC) / (1.0 - EXT_MIN_FRAC),
            0.0, 1.0,)

        ext_frac = np.interp(ext_frac, [0.0, EXT_BREAK_FRAC, 1.0], [0.0, RADIUS_BREAK_FRAC, 1.0])
        radius = WS_RMIN + ext_frac * (MAP_RMAX - WS_RMIN)

        # Hand direction -> EE direction in robot x-z (+x fwd, +z up). MediaPipe y
        # is down, so flip it. Near the shoulder the direction is undefined; hold
        # the last one to avoid snapping.
        direction = np.array([rel[0], -rel[1]])
        n = np.linalg.norm(direction)
        if n > 1e-6:
            self.prev_dir = direction / n
        robot_x, robot_z = WS_CENTER + radius * self.prev_dir
        return float(robot_x), float(robot_z)

    def solve(self, x: float, z: float):
        """Builds T_sd from the task-space target (x, z) plus the fixed
        orientation/held-y, solves IK, advances theta_prev on success. Returns
        (thetalist, success)."""

        T_sd = np.eye(4)
        T_sd[:3, :3] = self.R_fixed
        T_sd[:3, 3] = np.array([x, self.T_rest[1], z])

        # Calling IK function -> (thetalist, success)
        # position_only=True for now: locking orientation to a single R_fixed
        # shrinks the reachable set (~72%->55% IK success on a workspace sweep)
        # and would freeze the arm too often. Orientation tracking is Tier 2.
        # theta_pref/k0: bias the redundant joints (elbow especially) toward the
        # rest posture so the arm stays natural instead of folding up.
        IK_result = IKinBodyDLS(self.Blist, self.M, T_sd, self.theta_prev, self.limits, ev=1e-2,
                                position_only=True, theta_pref=self.theta_pref, k0=NULLSPACE_GAIN)
        if IK_result[1] is True:
            self.theta_prev = IK_result[0]     # advance ONLY on success — keeps the redundant joints pinned
        return IK_result

    def step(self, shoulder: object, wrist: object):
        """map_target + solve in one call. Kept only as the offline API for
        tests/test_bridge.py, which doesn't need C4's per-tick ready-pose gate."""
        x, z = self.map_target(shoulder, wrist)
        return self.solve(x, z)

    def velocity_step(self, x: float, z: float, dt, *, dt_max: float,
                      kp: float, k0: float, v_max, null_cap: float, accel_ramp_s: float,
                      lam: float = DLS_LAMBDA) -> np.ndarray:
        """One control tick of velocity-level IK toward the task target (x, z).

        Called EVERY tick, fresh frame or not: integrating toward the latest
        target is what turns hold, hold, step into a continuous command. Units:
        kp, k0 in 1/s; v_max (per joint) and null_cap in rad/s; dt, dt_max and
        accel_ramp_s in s. Returns the new commanded pose, also stored in
        theta_prev.

        Law (PLAN T3):
            task:  qdot_t = J+ . R^T . kp (p_des - p)      position-only rows
            null:  qdot_n = N . k0 (theta_pref - theta)
        J+ and N come from kinematics.ik.dls_operator at the current command.
        The body Jacobian's linear rows give EE velocity in the body frame, so
        the space-frame error is rotated by R^T before the J+ step.

        Limiters (PLAN limiter geometry, all uniform scales):
            (1) qdot_t scaled into the per-joint budget v_max - null_cap
            (2) qdot_n scaled to ||qdot_n||_2 <= null_cap
            (3) scaled separately, then summed: |sum_i| <= v_max_i by construction
            (4) acceleration: qdot = qdot_prev + s.(qdot_cmd - qdot_prev), one s
                with |s.dq_i| <= a_max_i.dt, a_max = v_max / accel_ramp_s. A
                convex blend of two vectors inside the v_max box stays inside it.

        dt is the measured control period. None (first tick), non-positive, or
        above dt_max (a stall) is a discontinuity, not a control interval: no
        integration this tick (PLAN T2 decision), see _on_dt_discontinuity.
        """
        v_max = validate_velocity_params(kp=kp, k0=k0, v_max=v_max, null_cap=null_cap,
                                         accel_ramp_s=accel_ramp_s, dt_max=dt_max, lam=lam,
                                         n_joints=len(self.theta_prev))
        budget_task = v_max - null_cap
        # A non-finite dt (NaN passes every ordering comparison) is a discontinuity
        # too: no integration, qdot_prev reset, and never a NaN into theta_prev.
        if dt is None or not math.isfinite(dt) or dt <= 0.0 or dt > dt_max:
            self._on_dt_discontinuity(dt)
            self.vel_diag = {"skipped": True, "dt": dt}
            return self.theta_prev

        theta = self.theta_prev
        T_sb = FKinBody(self.M, self.Blist, theta)
        p_des = np.array([x, self.T_rest[1], z])
        e_p = p_des - T_sb[:3, 3]                       # space-frame position error (m)
        J_pinv, N = dls_operator(self.Blist, theta, position_only=True, lam=lam)

        qd_task = J_pinv @ (T_sb[:3, :3].T @ (kp * e_p))
        qd_null = N @ (k0 * (self.theta_pref - theta))
        s_task = _scale_to_box(qd_task, budget_task)     # (1)
        s_null = _scale_to_norm(qd_null, null_cap)       # (2)
        qd_cmd = s_task * qd_task + s_null * qd_null     # (3)

        dq = qd_cmd - self.qdot_prev                     # (4)
        s_acc = _scale_to_box(dq, (v_max / accel_ramp_s) * dt)
        qd = self.qdot_prev + s_acc * dq

        if not np.all(np.isfinite(qd)):                 # NaN/Inf guard: hold, as IKinBodyDLS does
            self.qdot_prev = np.zeros_like(self.qdot_prev)
            self.vel_diag = {"skipped": True, "dt": dt, "nonfinite": True}
            return self.theta_prev

        qd_unclipped = qd
        theta_next, qd = self._apply_joint_limits(theta, theta + qd * dt, qd, dt)
        if not (np.all(np.isfinite(theta_next)) and np.all(np.isfinite(qd))):
            self.qdot_prev = np.zeros_like(self.qdot_prev)      # last line of defence, as above
            self.vel_diag = {"skipped": True, "dt": dt, "nonfinite": True}
            return self.theta_prev
        self.theta_prev = theta_next
        self.qdot_prev = qd
        self.vel_diag = {"skipped": False, "dt": dt, "s_task": s_task, "s_null": s_null,
                         "s_acc": s_acc, "err_m": float(np.linalg.norm(e_p)),
                         "clipped": qd is not qd_unclipped,
                         "qd_task": s_task * qd_task, "qd_null": s_null * qd_null}
        return theta_next

    def _on_dt_discontinuity(self, dt) -> None:
        """Seam: what a skipped tick (dt None / non-positive / > dt_max) does to
        the velocity state. The skip itself is decided (PLAN T2), and so is what
        happens to qdot_prev (decisions.md, open decision 4, 2026-12-06):
        zero it, so the first tick after a stall re-ramps from rest
        under the acceleration cap (the servo has stopped by then anyway). The
        alternative is to keep it and resume at the pre-stall velocity."""
        self.qdot_prev = np.zeros_like(self.qdot_prev)

    def _apply_joint_limits(self, theta, theta_next, qd, dt):
        """Seam: joint POSITION limits on the integrated command. PLAN T3 does not
        settle how the velocity path treats them; decisions.md D1 (2026-12-07)
        keeps clip as the baseline until the IK orientation work and the hardware
        A/B: the position path's rule, clip to the URDF
        limits (IKinBodyDLS clamps every iterate), with qdot_prev set to the
        velocity actually realised, so the accel limiter does not keep pushing
        into a stop. Note a clip is per-joint, i.e. exactly the non-uniform
        operation the limiter geometry rules out for velocities; it only acts at
        a limit. Returns (theta_next, qd)."""
        clipped = np.clip(theta_next, self.limits[:, 0], self.limits[:, 1])
        if np.array_equal(clipped, theta_next):
            return theta_next, qd
        return clipped, (clipped - theta) / dt

    @staticmethod
    def to_action(theta_urdf: np.ndarray) -> dict[str, float]:
        # URDF radians -> lerobot degrees: per-joint sign and offset (see the
        # JOINT_SIGN / JOINT_OFFSET notes above).
        deg = JOINT_SIGN * np.degrees(theta_urdf) + JOINT_OFFSET
        action = {
            "shoulder_pan.pos":  deg[0],
            "shoulder_lift.pos": deg[1],
            "elbow_flex.pos":    deg[2],
            "wrist_flex.pos":    deg[3],
            "wrist_roll.pos":    deg[4],
            "gripper.pos":       0,
        }
        return action
