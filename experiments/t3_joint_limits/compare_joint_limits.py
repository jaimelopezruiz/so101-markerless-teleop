"""Ticket G6 Part B: offline comparison of joint-limit strategies in velocity-level IK.

Prototypes options (a), (b), and (c) as standalone functions copying the control
law from bridge/bridge.py::RobotArm.velocity_step without modifying bridge.py,
kinematics/, urdf/, or tests/. Imports kinematics/ and constants read-only.

Options compared:
  (a) clip            Current provisional stand-in: uniform velocity/accel limiters,
                      then per-joint clip to URDF position limits.
  (b) box_scale       Convert position limits to per-joint velocity bounds
                      [(q_min - q)/dt, (q_max - q)/dt], intersect with velocity box,
                      and fold into the uniform box scaling of qd_task / qd_cmd.
  (c) sns             Saturation in the Null Space (Flacco, De Luca, Khatib 2012/2015)
                      at the velocity level with shaped pos/vel/accel bounds, uniform
                      task scaling when saturated, and posture null-space projection
                      over unsaturated joints.

Benchmarks (matching tests/test_velocity.py):
  1. 20-target sweep across the mapped annulus from PARK (10 s each, dt = 1/30 s).
  2. Simulated perception cadence (20 Hz / 15 Hz free-running camera vs ~30 Hz
     jittered control, 1.5 s and 12.0 s arming holds).

Run from repo root:
    python experiments/t3_joint_limits/compare_joint_limits.py
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bridge.bridge import (
    Blist,
    DLS_LAMBDA,
    EXT_BREAK_FRAC,
    EXT_MIN_FRAC,
    M,
    MAP_RMAX,
    RADIUS_BREAK_FRAC,
    THETALIST_NEUTRAL,
    THETALIST_PARK,
    VEL_ACCEL_RAMP_S,
    VEL_K0,
    VEL_KP,
    VEL_MAX_DPS,
    VEL_NULL_CAP_DPS,
    WS_CENTER,
    WS_RMIN,
    RobotArm,
    _scale_to_box,
    _scale_to_norm,
    limits,
)
from kinematics.core import FKinBody, JacobianBody
from kinematics.ik import LINEAR_ROWS, dls_operator

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
MEDIA_DIR = REPO_ROOT / "docs" / "media" / "tests"

NOMINAL_DT = 1.0 / 30.0
DT_MAX = 3.0 * NOMINAL_DT
SEED = 20261206
T_REST_Y = float(FKinBody(M, Blist, THETALIST_NEUTRAL)[1, 3])
Q_MIN = limits[:, 0].copy()
Q_MAX = limits[:, 1].copy()
V_MAX = np.radians(np.asarray(VEL_MAX_DPS, dtype=float))
NULL_CAP = float(np.radians(VEL_NULL_CAP_DPS))
A_MAX = V_MAX / VEL_ACCEL_RAMP_S


def ee(theta: np.ndarray) -> np.ndarray:
    return FKinBody(M, Blist, theta)[:3, 3]


def polar_xz(r: float, ang_deg: float) -> np.ndarray:
    a = np.radians(ang_deg)
    return WS_CENTER + r * np.array([np.cos(a), np.sin(a)])


def _scale_to_asym_box(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Largest s in [0, 1] such that lo_i <= s * v_i <= hi_i for all i.
    Assumes lo_i <= 0 <= hi_i (clipped at 0 if numerical drift occurs)."""
    lo_c = np.minimum(lo, 0.0)
    hi_c = np.maximum(hi, 0.0)
    s = 1.0
    for vi, li, ui in zip(v, lo_c, hi_c):
        if vi > ui:
            s = min(s, ui / vi if vi > 0.0 else 0.0)
        elif vi < li:
            s = min(s, li / vi if vi < 0.0 else 0.0)
    return float(max(0.0, s))


def _dls_weighted(J: np.ndarray, W_diag: np.ndarray, lam: float = DLS_LAMBDA):
    """Damped pseudoinverse of JW = J @ diag(W_diag) using the same formula as dls_operator."""
    JW = J * W_diag[None, :]
    m = JW.shape[0]
    JW_pinv = JW.T @ np.linalg.inv(JW @ JW.T + (lam ** 2) * np.eye(m))
    return JW, JW_pinv


def _sns_task_scaling(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray, enabled: np.ndarray):
    """Flacco, De Luca, Khatib (2012/2015) Algorithm 2: task scaling factor."""
    s_min_all = -np.inf
    s_max_all = np.inf
    crit_j = -1
    for i in range(len(a)):
        if not enabled[i]:
            continue
        ai = a[i]
        if abs(ai) < 1e-12:
            # Joint does not depend on task scaling s; check if b_i is feasible
            if b[i] < lo[i] - 1e-12 or b[i] > hi[i] + 1e-12:
                return 0.0, i
            continue
        s1 = (lo[i] - b[i]) / ai
        s2 = (hi[i] - b[i]) / ai
        s_lo, s_hi = (s1, s2) if s1 <= s2 else (s2, s1)
        if s_lo > s_min_all:
            s_min_all = s_lo
        if s_hi < s_max_all:
            s_max_all = s_hi
            crit_j = i
    if crit_j == -1:
        # Fallback: pick enabled joint with largest bound excess
        en_idx = np.flatnonzero(enabled)
        crit_j = int(en_idx[0]) if len(en_idx) else 0
    if s_min_all > s_max_all or s_max_all < 0.0 or s_min_all > 1.0:
        return 0.0, crit_j
    return float(min(1.0, max(0.0, s_max_all))), crit_j


# ---------------------------------------------------------------------------
# Option (a): per-joint clip (exact copy of bridge.py::RobotArm.velocity_step)
# ---------------------------------------------------------------------------
def step_a_clip(theta: np.ndarray, qdot_prev: np.ndarray, x: float, z: float, dt: float,
                kp=VEL_KP, k0=VEL_K0, v_max=V_MAX, null_cap=NULL_CAP,
                accel_ramp_s=VEL_ACCEL_RAMP_S, lam=DLS_LAMBDA):
    budget_task = v_max - null_cap
    T_sb = FKinBody(M, Blist, theta)
    p_des = np.array([x, T_REST_Y, z])
    e_p = p_des - T_sb[:3, 3]
    v_des = T_sb[:3, :3].T @ (kp * e_p)
    J = JacobianBody(Blist, theta)[LINEAR_ROWS, :]
    J_pinv, N = dls_operator(Blist, theta, position_only=True, lam=lam)

    qd_task = J_pinv @ v_des
    qd_null = N @ (k0 * (THETALIST_NEUTRAL - theta))
    s_task = _scale_to_box(qd_task, budget_task)
    s_null = _scale_to_norm(qd_null, null_cap)
    qd_cmd = s_task * qd_task + s_null * qd_null

    a_max = v_max / accel_ramp_s
    dq = qd_cmd - qdot_prev
    s_acc = _scale_to_box(dq, a_max * dt)
    qd = qdot_prev + s_acc * dq

    theta_raw = theta + qd * dt
    theta_next = np.clip(theta_raw, Q_MIN, Q_MAX)
    limit_active = not np.array_equal(theta_next, theta_raw)
    qd_real = (theta_next - theta) / dt if limit_active else qd

    return theta_next, qd_real, _diag(J, v_des, e_p, qd_real, qdot_prev, theta_next, dt, limit_active, s_task)


# ---------------------------------------------------------------------------
# Option (b): position limits as per-joint velocity bounds in uniform scaling
# ---------------------------------------------------------------------------
def step_b_box_scale(theta: np.ndarray, qdot_prev: np.ndarray, x: float, z: float, dt: float,
                     kp=VEL_KP, k0=VEL_K0, v_max=V_MAX, null_cap=NULL_CAP,
                     accel_ramp_s=VEL_ACCEL_RAMP_S, lam=DLS_LAMBDA):
    """Folds [(q_min - q)/dt, (q_max - q)/dt] into the velocity box and scales
    uniformly. Also checks whether the accel blend crosses the position bound
    and uniformly scales the combined step if needed so position limits hold."""
    budget_task = v_max - null_cap
    a_max = v_max / accel_ramp_s
    T_sb = FKinBody(M, Blist, theta)
    p_des = np.array([x, T_REST_Y, z])
    e_p = p_des - T_sb[:3, 3]
    v_des = T_sb[:3, :3].T @ (kp * e_p)
    J = JacobianBody(Blist, theta)[LINEAR_ROWS, :]
    J_pinv, N = dls_operator(Blist, theta, position_only=True, lam=lam)

    qd_task = J_pinv @ v_des
    qd_null = N @ (k0 * (THETALIST_NEUTRAL - theta))

    # Position-derived velocity bounds (1-step + braking consistency)
    pos_lo = (Q_MIN - theta) / dt
    pos_hi = (Q_MAX - theta) / dt
    # Intersect task box with position bounds
    task_lo = np.maximum(-budget_task, pos_lo)
    task_hi = np.minimum(budget_task, pos_hi)
    s_task_vel = _scale_to_box(qd_task, budget_task)
    s_task = _scale_to_asym_box(qd_task, task_lo, task_hi)
    limit_active = s_task < s_task_vel - 1e-12

    # Null term scaled to 2-norm cap and remaining room inside pos + v_max bounds
    s_null_norm = _scale_to_norm(qd_null, null_cap)
    qd_task_s = s_task * qd_task
    rem_lo = np.maximum(-v_max, pos_lo) - qd_task_s
    rem_hi = np.minimum(v_max, pos_hi) - qd_task_s
    s_null_box = _scale_to_asym_box(s_null_norm * qd_null, rem_lo, rem_hi)
    if s_null_box < 1.0 - 1e-12:
        limit_active = True
    qd_cmd = qd_task_s + (s_null_norm * s_null_box) * qd_null

    # Acceleration limiter (uniform scale on dq)
    dq = qd_cmd - qdot_prev
    s_acc = _scale_to_box(dq, a_max * dt)
    qd = qdot_prev + s_acc * dq

    # Guard against momentum overshoot from qdot_prev across pos_lo/pos_hi
    s_pos = _scale_to_asym_box(qd, pos_lo, pos_hi)
    if s_pos < 1.0 - 1e-12:
        limit_active = True
        qd = s_pos * qd

    theta_next = theta + qd * dt
    return theta_next, qd, _diag(J, v_des, e_p, qd, qdot_prev, theta_next, dt, limit_active, s_task)


# ---------------------------------------------------------------------------
# Option (c): Saturation in the Null Space (Flacco, De Luca, Khatib 2012/2015)
# ---------------------------------------------------------------------------
def step_c_sns(theta: np.ndarray, qdot_prev: np.ndarray, x: float, z: float, dt: float,
               kp=VEL_KP, k0=VEL_K0, v_max=V_MAX, null_cap=NULL_CAP,
               accel_ramp_s=VEL_ACCEL_RAMP_S, lam=DLS_LAMBDA):
    """Velocity-level SNS with shaped pos/vel/accel/braking bounds + null-space
    posture task projected onto the unsaturated joints."""
    a_max = v_max / accel_ramp_s
    T_sb = FKinBody(M, Blist, theta)
    p_des = np.array([x, T_REST_Y, z])
    e_p = p_des - T_sb[:3, 3]
    v_des = T_sb[:3, :3].T @ (kp * e_p)
    J = JacobianBody(Blist, theta)[LINEAR_ROWS, :]
    m, n = J.shape

    # Shaped joint velocity bounds (Flacco 2012/2015, exact discrete-time braking):
    # pos + vel + accel + recursive discrete braking 0.5*v^2/a + 0.5*v*dt <= d
    pos_lo = (Q_MIN - theta) / dt
    pos_hi = (Q_MAX - theta) / dt
    d_lo = np.maximum(0.0, theta - Q_MIN)
    d_hi = np.maximum(0.0, Q_MAX - theta)
    brk_lo = -0.5 * a_max * dt * (np.sqrt(1.0 + 8.0 * d_lo / (a_max * dt * dt)) - 1.0)
    brk_hi = 0.5 * a_max * dt * (np.sqrt(1.0 + 8.0 * d_hi / (a_max * dt * dt)) - 1.0)
    acc_lo = qdot_prev - a_max * dt
    acc_hi = qdot_prev + a_max * dt

    # Primary-task bounds reserve null_cap only on the v_max box? In SNS, primary
    # task uses the full shaped bounds [Qdot_min, Qdot_max] and secondary task
    # uses whatever headroom remains inside [Qdot_min, Qdot_max] (strict priority!).
    Qdot_min = np.maximum.reduce([-v_max, pos_lo, brk_lo, acc_lo])
    Qdot_max = np.minimum.reduce([v_max, pos_hi, brk_hi, acc_hi])
    # Ensure non-empty interval if numerical rounding makes lo > hi
    bad = Qdot_min > Qdot_max
    if np.any(bad):
        mid = np.clip(0.5 * (Qdot_min[bad] + Qdot_max[bad]), pos_lo[bad], pos_hi[bad])
        Qdot_min[bad] = mid
        Qdot_max[bad] = mid

    # SNS loop (Algorithm 1 + Algorithm 2, velocity level)
    W = np.ones(n, dtype=float)
    qd_N = np.zeros(n, dtype=float)
    s = 1.0
    s_star = 0.0
    W_star = W.copy()
    qd_N_star = qd_N.copy()
    saturated_any = False

    # Check if an unconstrained step would exceed position/braking bounds (for metric)
    _, J_pinv0 = _dls_weighted(J, W, lam)
    qd_uncon = J_pinv0 @ v_des
    pos_limit_active = bool(np.any(qd_uncon < np.maximum(pos_lo, brk_lo) - 1e-9) or
                            np.any(qd_uncon > np.minimum(pos_hi, brk_hi) + 1e-9))

    for _ in range(n + 1):
        JW, JW_pinv = _dls_weighted(J, W, lam)
        qd = qd_N + JW_pinv @ (v_des - J @ qd_N)
        viol = (qd < Qdot_min - 1e-9) | (qd > Qdot_max + 1e-9)
        if not np.any(viol):
            break
        saturated_any = True
        a = JW_pinv @ v_des
        b = qd - a
        s_cand, crit_j = _sns_task_scaling(a, b, Qdot_min, Qdot_max, W > 0.5)
        if s_cand > s_star:
            s_star = s_cand
            W_star = W.copy()
            qd_N_star = qd_N.copy()

        # Saturate the most critical violating enabled joint
        # (If crit_j wasn't violating, pick the enabled joint with largest relative violation)
        if W[crit_j] < 0.5 or not viol[crit_j]:
            en_viol = np.flatnonzero((W > 0.5) & viol)
            if len(en_viol) == 0:
                break
            excess = np.maximum(Qdot_min[en_viol] - qd[en_viol], qd[en_viol] - Qdot_max[en_viol])
            crit_j = int(en_viol[int(np.argmax(excess))])

        W[crit_j] = 0.0
        qd_N[crit_j] = Qdot_max[crit_j] if qd[crit_j] > Qdot_max[crit_j] else Qdot_min[crit_j]

        # Check remaining task rank using SVD of J @ diag(W)
        JW_next = J * W[None, :]
        sv = np.linalg.svd(JW_next, compute_uv=False)
        if len(sv) < m or sv[-1] < 1e-3:
            # Cannot satisfy full task with remaining joints -> use best scaled feasible
            s = s_star
            W = W_star
            qd_N = qd_N_star
            JW, JW_pinv = _dls_weighted(J, W, lam)
            qd = qd_N + JW_pinv @ (s * v_des - J @ qd_N)
            break

    # Final tiny numerical clamp into [Qdot_min, Qdot_max] for floating-point safety
    qd_task_sns = np.clip(qd, Qdot_min, Qdot_max)

    # Secondary posture task projected into the null space of the UNSATURATED joints
    JW, JW_pinv = _dls_weighted(J, W, lam)
    N_W = np.diag(W) @ (np.eye(n) - JW_pinv @ J)
    qd_null_raw = N_W @ (k0 * (THETALIST_NEUTRAL - theta))
    s_null_norm = _scale_to_norm(qd_null_raw, null_cap)
    qd_null = s_null_norm * qd_null_raw
    # Uniformly scale null term so it never pushes any joint outside [Qdot_min, Qdot_max]
    s_null_box = _scale_to_asym_box(qd_null, Qdot_min - qd_task_sns, Qdot_max - qd_task_sns)
    qd_final = qd_task_sns + s_null_box * qd_null

    theta_next = theta + qd_final * dt
    return theta_next, qd_final, _diag(J, v_des, e_p, qd_final, qdot_prev, theta_next, dt,
                                       pos_limit_active or saturated_any, s, qd_task_only=qd_task_sns)


def _diag(J, v_des, e_p, qd, qdot_prev, theta_next, dt, limit_active, s_task, qd_task_only=None):
    # Cosine similarity of achieved EE linear velocity vs desired EE velocity
    v_ach = J @ (qd if qd_task_only is None else qd_task_only)
    nv_d = float(np.linalg.norm(v_des))
    nv_a = float(np.linalg.norm(v_ach))
    cos_dir = float(np.dot(v_ach, v_des) / (nv_a * nv_d)) if (nv_d > 1e-9 and nv_a > 1e-9) else np.nan
    pos_viol = float(max(0.0, np.max(Q_MIN - theta_next), np.max(theta_next - Q_MAX)))
    vel_viol = float(max(0.0, np.max(np.abs(qd) - V_MAX)))
    acc = (qd - qdot_prev) / dt
    acc_viol = float(max(0.0, np.max(np.abs(acc) - A_MAX)))
    return {
        "err_m": float(np.linalg.norm(e_p)),
        "cos_dir": cos_dir,
        "limit_active": bool(limit_active),
        "s_task": float(s_task),
        "pos_viol_deg": float(np.degrees(pos_viol)),
        "vel_viol_dps": float(np.degrees(vel_viol)),
        "acc_viol_dps2": float(np.degrees(acc_viol)),
        "peak_vel_dps": float(np.degrees(np.max(np.abs(qd)))),
        "peak_acc_dps2": float(np.degrees(np.max(np.abs(acc)))),
    }


def straight_line_deviation(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray):
    """Perpendicular distance (m) of each 3D point in pts from segment p0 -> p1."""
    seg = p1 - p0
    L = float(np.linalg.norm(seg))
    if L < 1e-9:
        d = np.linalg.norm(pts - p0[None, :], axis=1)
        return float(np.sqrt(np.mean(d ** 2))), float(np.max(d))
    u = seg / L
    rel = pts - p0[None, :]
    proj = np.clip(rel @ u, 0.0, L)
    closest = p0[None, :] + proj[:, None] * u[None, :]
    d = np.linalg.norm(pts - closest, axis=1)
    return float(np.sqrt(np.mean(d ** 2))), float(np.max(d))


def run_20_target_sweep(step_fn, name: str):
    targets = [(r, ang)
               for r in (WS_RMIN + 0.01, 0.206, 0.25, MAP_RMAX - 0.005)
               for ang in (-80.0, -40.0, 0.0, 40.0, 80.0)]
    n_steps = int(10.0 / NOMINAL_DT)
    p_start = ee(THETALIST_PARK)
    per_target = []
    t_wall_start = time.perf_counter()

    for r, ang in targets:
        xz = polar_xz(r, ang)
        p_goal = np.array([xz[0], T_REST_Y, xz[1]])
        th = THETALIST_PARK.copy()
        qd = np.zeros_like(th)
        pts = [p_start.copy()]
        errs, cos_lim, cos_all = [], [], []
        max_pos_viol, max_vel_viol, max_acc_viol = 0.0, 0.0, 0.0
        peak_vel, peak_acc = 0.0, 0.0
        lim_ticks = 0
        t_1mm = None
        t_5mm = None

        for k in range(n_steps):
            th, qd, d = step_fn(th, qd, float(xz[0]), float(xz[1]), NOMINAL_DT)
            p_cur = ee(th)
            pts.append(p_cur)
            err_cur = float(np.linalg.norm(p_goal - p_cur))
            errs.append(err_cur)
            if t_5mm is None and err_cur < 5e-3:
                t_5mm = (k + 1) * NOMINAL_DT
            if t_1mm is None and err_cur < 1e-3:
                t_1mm = (k + 1) * NOMINAL_DT
            if d["limit_active"]:
                lim_ticks += 1
                if np.isfinite(d["cos_dir"]) and d["err_m"] > 2e-3:
                    cos_lim.append(d["cos_dir"])
            if np.isfinite(d["cos_dir"]) and d["err_m"] > 2e-3:
                cos_all.append(d["cos_dir"])
            max_pos_viol = max(max_pos_viol, d["pos_viol_deg"])
            max_vel_viol = max(max_vel_viol, d["vel_viol_dps"])
            max_acc_viol = max(max_acc_viol, d["acc_viol_dps2"])
            peak_vel = max(peak_vel, d["peak_vel_dps"])
            peak_acc = max(peak_acc, d["peak_acc_dps2"])

        pts = np.array(pts)
        dev_rms, dev_max = straight_line_deviation(pts, p_start, p_goal)
        per_target.append({
            "r": r,
            "ang": ang,
            "final_err_mm": errs[-1] * 1e3,
            "rms_err_mm": float(np.sqrt(np.mean(np.square(errs)))) * 1e3,
            "max_err_mm": float(np.max(errs)) * 1e3,
            "dev_rms_mm": dev_rms * 1e3,
            "dev_max_mm": dev_max * 1e3,
            "t_1mm_s": t_1mm,
            "t_5mm_s": t_5mm,
            "reached_1mm": errs[-1] < 1e-3,
            "lim_ticks": lim_ticks,
            "cos_lim_min": float(np.min(cos_lim)) if cos_lim else None,
            "cos_lim_mean": float(np.mean(cos_lim)) if cos_lim else None,
            "cos_all_min": float(np.min(cos_all)) if cos_all else None,
            "peak_vel_dps": peak_vel,
            "peak_acc_dps2": peak_acc,
            "max_pos_viol_deg": max_pos_viol,
            "max_vel_viol_dps": max_vel_viol,
            "max_acc_viol_dps2": max_acc_viol,
            "pts_xz": pts[:, [0, 2]],
        })

    wall_ms = (time.perf_counter() - t_wall_start) * 1e3
    us_per_tick = wall_ms * 1e3 / (len(targets) * n_steps)
    return per_target, us_per_tick


# ---------------------------------------------------------------------------
# Simulated cadence benchmark (matches tests/test_velocity.py check_e)
# ---------------------------------------------------------------------------
ARM_LEN = 0.7


def wrist_for(xz):
    d = np.asarray(xz) - WS_CENTER
    r = np.linalg.norm(d)
    u = d / r
    frac = (r - WS_RMIN) / (MAP_RMAX - WS_RMIN)
    ext = np.interp(frac, [0.0, RADIUS_BREAK_FRAC, 1.0], [0.0, EXT_BREAK_FRAC, 1.0])
    length = ARM_LEN * (EXT_MIN_FRAC + ext * (1.0 - EXT_MIN_FRAC))
    return length * u[0], -length * u[1]


def operator_path(park_xz, t0, hold_s=1.5, move_s=8.0, freq=0.25):
    r0 = float(np.linalg.norm(park_xz - WS_CENTER))
    a0 = float(np.degrees(np.arctan2(park_xz[1] - WS_CENTER[1], park_xz[0] - WS_CENTER[0])))

    def xz_at(t):
        s = t - t0 - hold_s
        if s <= 0:
            return park_xz
        w = 0.5 * (1.0 - np.cos(2.0 * np.pi * freq * min(s, move_s)))
        return polar_xz(r0 + w * (0.29 - r0), a0 + w * (-15.0 - a0))

    return xz_at, (lambda t: wrist_for(xz_at(t)))


def run_cadence_scenario(step_fn, cam_hz=20.0, freq=0.25, hold_s=1.5, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    t_now = 1000.0
    seconds = hold_s + 8.5
    arm = RobotArm(M, Blist, limits, theta_park=THETALIST_PARK, theta_neutral=THETALIST_NEUTRAL)
    arm.arm_length = ARM_LEN
    xz_at, wrist_fn = operator_path(arm.park_xz, t_now, hold_s=hold_s, freq=freq)

    # Free-running camera timestamps
    n_cam = int(seconds * cam_hz * 1.5) + 10
    cam_t = t_now + np.cumsum(rng.uniform(0.8, 1.2, size=n_cam) / cam_hz)

    # Patch time.perf_counter for one-euro filter inside arm.map_target
    orig_pc = time.perf_counter
    clock = [t_now]
    time.perf_counter = lambda: clock[0]
    try:
        last_id = -1
        armed = False
        ready_count = 0
        last_xz = arm.park_xz.copy()
        th = THETALIST_PARK.copy()
        qd = np.zeros_like(th)
        last_tick = None

        ts, qs, tgts, armed_list, cos_lim = [], [], [], [], []
        peak_vel, peak_acc, max_pos_viol, max_acc_viol, lim_ticks = 0.0, 0.0, 0.0, 0.0, 0

        while clock[0] - t_now < seconds:
            dt = None if last_tick is None else (clock[0] - last_tick)
            last_tick = clock[0]
            k = int(np.searchsorted(cam_t, clock[0], side="right")) - 1
            if k >= 0 and k != last_id:
                last_id = k
                wx, wy = wrist_fn(cam_t[k])
                sh = SimpleNamespace(x=0.0, y=0.0)
                wr = SimpleNamespace(x=wx, y=wy)
                x, z = arm.map_target(sh, wr)
                last_xz = np.array([x, z])
                if not armed:
                    if np.linalg.norm(last_xz - arm.park_xz) <= 0.035:
                        ready_count += 1
                        if ready_count >= 8:
                            armed = True
                    else:
                        ready_count = 0

            if armed and dt is not None and 0.0 < dt <= DT_MAX:
                th, qd, d = step_fn(th, qd, float(last_xz[0]), float(last_xz[1]), dt)
                if d["limit_active"]:
                    lim_ticks += 1
                    if np.isfinite(d["cos_dir"]) and d["err_m"] > 2e-3:
                        cos_lim.append(d["cos_dir"])
                peak_vel = max(peak_vel, d["peak_vel_dps"])
                peak_acc = max(peak_acc, d["peak_acc_dps2"])
                max_pos_viol = max(max_pos_viol, d["pos_viol_deg"])
                max_acc_viol = max(max_acc_viol, d["acc_viol_dps2"])

            ts.append(clock[0])
            qs.append(np.degrees(th.copy()))
            tgts.append(xz_at(clock[0]))
            armed_list.append(armed)
            clock[0] += NOMINAL_DT + rng.normal(0.0, 2.0e-3)
    finally:
        time.perf_counter = orig_pc

    ts = np.array(ts)
    qs = np.array(qs)
    tgts = np.array(tgts)
    mask = (ts - ts[0]) >= hold_s + 0.4
    q_m = qs[mask, 1:4]
    t_m = ts[mask]
    v = np.diff(q_m, axis=0) / np.diff(t_m)[:, None]
    tm = 0.5 * (t_m[1:] + t_m[:-1])
    a = np.diff(v, axis=0) / np.diff(tm)[:, None]
    tm2 = 0.5 * (tm[1:] + tm[:-1])
    j = np.diff(a, axis=0) / np.diff(tm2)[:, None]

    ee_xz = np.array([ee(np.radians(qq))[[0, 2]] for qq in qs[mask]])
    track_errs = np.linalg.norm(ee_xz - tgts[mask], axis=1) * 1e3
    return {
        "cam_hz": cam_hz,
        "freq": freq,
        "hold_s": hold_s,
        "track_rms_mm": float(np.sqrt(np.mean(track_errs ** 2))),
        "track_max_mm": float(np.max(track_errs)),
        "jerk_rms_dps3": float(np.sqrt(np.mean(j ** 2))),
        "peak_vel_dps": peak_vel,
        "peak_acc_dps2": peak_acc,
        "lim_ticks": lim_ticks,
        "cos_lim_min": float(np.min(cos_lim)) if cos_lim else None,
        "max_pos_viol_deg": max_pos_viol,
        "max_acc_viol_dps2": max_acc_viol,
        "t_rel": ts - ts[0],
        "track_err_series_mm": np.linalg.norm(np.array([ee(np.radians(qq))[[0, 2]] for qq in qs]) - tgts, axis=1) * 1e3,
    }


def make_plots(sweep_res: dict, cadence_res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    colours = {"(a) clip": "#1f77b4", "(b) box_scale": "#ff7f0e", "(c) sns": "#2ca02c"}

    # Plot 1: EE paths on 4 representative limit-hitting targets from PARK
    rep_targets = [(0.175, 80.0), (0.25, 0.0), (0.315, 0.0), (0.315, 80.0)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
    p_start = ee(THETALIST_PARK)[[0, 2]]
    for ax, (rt, at) in zip(axes, rep_targets):
        goal = polar_xz(rt, at)
        ax.plot([p_start[0], goal[0]], [p_start[1], goal[1]], "k--", linewidth=1.2, alpha=0.6, label="Straight line")
        for opt_name, col in colours.items():
            entry = next(e for e in sweep_res[opt_name]["targets"] if abs(e["r"] - rt) < 1e-4 and abs(e["ang"] - at) < 1e-4)
            pts = entry["pts_xz"]
            lbl = f"{opt_name} (dev {entry['dev_max_mm']:.1f} mm)"
            ax.plot(pts[:, 0], pts[:, 1], color=col, linewidth=1.8, label=lbl)
        ax.scatter([p_start[0]], [p_start[1]], color="black", marker="o", s=35, zorder=5)
        ax.scatter([goal[0]], [goal[1]], color="red", marker="*", s=70, zorder=5)
        ax.set_title(f"r={rt:.3f} m @ {at:+.0f} deg", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("x (m)", fontsize=8.5)
        if ax is axes[0]:
            ax.set_ylabel("z (m)", fontsize=8.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, color="#e5e5e5", linewidth=0.5)
        ax.legend(fontsize=7.2, frameon=False, loc="best")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("G6 Offline Sweep from PARK: End-Effector Paths on Limit-Touching Targets", fontsize=11)
    fig.tight_layout()
    p1 = MEDIA_DIR / "g6_sweep_paths.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Summary bars (max path deviation on the 11 limit-hitting targets + cadence tracking error)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    # Left: bar chart of max path deviation across the 11 clip-hitting targets
    clip_keys = [(e["r"], e["ang"]) for e in sweep_res["(a) clip"]["targets"] if e["lim_ticks"] > 0]
    x = np.arange(len(clip_keys))
    w = 0.26
    for idx, (opt_name, col) in enumerate(colours.items()):
        entries = [next(e for e in sweep_res[opt_name]["targets"]
                        if abs(e["r"] - r) < 1e-4 and abs(e["ang"] - a) < 1e-4)
                   for r, a in clip_keys]
        vals = [e["dev_max_mm"] for e in entries]
        bars = axes[0].bar(x + (idx - 1) * w, vals, width=w, color=col, label=opt_name)
        for bi, e in enumerate(entries):
            if not e["reached_1mm"]:
                axes[0].text(x[bi] + (idx - 1) * w, vals[bi] + 2.0, "X", ha="center", va="bottom",
                             fontsize=7.5, fontweight="bold", color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r:.2f}\n{a:+.0f}°" for r, a in clip_keys], fontsize=7.5)
    axes[0].set_ylabel("Max straight-line path deviation (mm)", fontsize=9)
    axes[0].set_title("11 targets that hit a limit in (a) clip (X = deadlocked <1 mm)", fontsize=9.5, fontweight="bold")
    axes[0].grid(axis="y", color="#e5e5e5", linewidth=0.6)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: Tracking error over time in the 1.5 s hold cadence test (moving during settle!)
    for opt_name, col in colours.items():
        sc = cadence_res[opt_name]["20Hz_0.25Hz_hold1.5s"]
        axes[1].plot(sc["t_rel"], sc["track_err_series_mm"], color=col, linewidth=1.6,
                     label=f"{opt_name} (RMS {sc['track_rms_mm']:.1f} mm, max {sc['track_max_mm']:.1f} mm)")
    axes[1].axvline(1.5, color="#666666", linestyle=":", linewidth=1.0, label="Motion starts (1.5 s)")
    axes[1].set_xlabel("Time (s)", fontsize=9)
    axes[1].set_ylabel("EE-to-target tracking error (mm)", fontsize=9)
    axes[1].set_title("Simulated cadence (20 Hz cam, 0.25 Hz reach, 1.5 s hold)", fontsize=10, fontweight="bold")
    axes[1].grid(True, color="#e5e5e5", linewidth=0.6)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    p2 = MEDIA_DIR / "g6_metrics_comparison.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p1, p2


def main():
    options = [
        ("(a) clip", step_a_clip),
        ("(b) box_scale", step_b_box_scale),
        ("(c) sns", step_c_sns),
    ]
    sweep_res = {}
    cadence_res = {}
    summary = {"sweep": {}, "cadence": {}}

    print("=== 1. 20-TARGET SWEEP FROM PARK (10 s EACH, dt = 1/30 s) ===")
    for name, fn in options:
        targets, us_tick = run_20_target_sweep(fn, name)
        sweep_res[name] = {"targets": targets, "us_per_tick": us_tick}
        reached = sum(1 for t in targets if t["reached_1mm"])
        failed = [f"r={t['r']:.3f}@{t['ang']:+.0f}({t['final_err_mm']:.1f}mm)" for t in targets if not t["reached_1mm"]]
        t1_vals = [t["t_1mm_s"] for t in targets if t["t_1mm_s"] is not None]
        cos_lim_mins = [t["cos_lim_min"] for t in targets if t["cos_lim_min"] is not None]
        cos_lim_means = [t["cos_lim_mean"] for t in targets if t["cos_lim_mean"] is not None]
        s = {
            "reached_1mm": f"{reached}/20",
            "failed_targets": failed,
            "final_err_max_mm": round(max(t["final_err_mm"] for t in targets), 3),
            "rms_err_mean_mm": round(float(np.mean([t["rms_err_mm"] for t in targets])), 2),
            "max_err_overall_mm": round(max(t["max_err_mm"] for t in targets), 2),
            "dev_rms_mean_mm": round(float(np.mean([t["dev_rms_mm"] for t in targets])), 2),
            "dev_max_mean_mm": round(float(np.mean([t["dev_max_mm"] for t in targets])), 2),
            "dev_max_worst_mm": round(max(t["dev_max_mm"] for t in targets), 2),
            "t_1mm_mean_s": round(float(np.mean(t1_vals)), 2) if t1_vals else None,
            "t_1mm_max_s": round(float(np.max(t1_vals)), 2) if t1_vals else None,
            "targets_touching_limit": sum(1 for t in targets if t["lim_ticks"] > 0),
            "total_limit_ticks": sum(t["lim_ticks"] for t in targets),
            "cos_on_limit_min": round(float(np.min(cos_lim_mins)), 4) if cos_lim_mins else None,
            "cos_on_limit_mean": round(float(np.mean(cos_lim_means)), 4) if cos_lim_means else None,
            "peak_vel_dps": round(max(t["peak_vel_dps"] for t in targets), 1),
            "peak_acc_dps2": round(max(t["peak_acc_dps2"] for t in targets), 1),
            "max_pos_viol_deg": round(max(t["max_pos_viol_deg"] for t in targets), 6),
            "max_vel_viol_dps": round(max(t["max_vel_viol_dps"] for t in targets), 6),
            "max_acc_viol_dps2": round(max(t["max_acc_viol_dps2"] for t in targets), 1),
            "us_per_tick": round(us_tick, 1),
        }
        summary["sweep"][name] = s
        print(f"\n{name}:")
        for k, v in s.items():
            print(f"  {k}: {v}")

    print("\n=== 2. SIMULATED CADENCE (matches tests/test_velocity.py check_e) ===")
    scenarios = [
        ("20Hz_0.25Hz_hold1.5s", 20.0, 0.25, 1.5),
        ("15Hz_0.25Hz_hold1.5s", 15.0, 0.25, 1.5),
        ("20Hz_0.125Hz_hold1.5s", 20.0, 0.125, 1.5),
        ("20Hz_0.25Hz_hold12.0s", 20.0, 0.25, 12.0),
    ]
    for name, fn in options:
        cadence_res[name] = {}
        summary["cadence"][name] = {}
        print(f"\n{name}:")
        for sc_key, cam_hz, freq, hold_s in scenarios:
            r = run_cadence_scenario(fn, cam_hz=cam_hz, freq=freq, hold_s=hold_s)
            cadence_res[name][sc_key] = r
            compact = {k: (round(v, 2) if isinstance(v, float) else v)
                       for k, v in r.items() if k not in ("t_rel", "track_err_series_mm")}
            summary["cadence"][name][sc_key] = compact
            print(f"  {sc_key:<22} | track RMS {r['track_rms_mm']:5.1f} mm (max {r['track_max_mm']:5.1f}) | "
                  f"jerk {r['jerk_rms_dps3']:7.0f} | peak v {r['peak_vel_dps']:5.1f} a {r['peak_acc_dps2']:6.0f} | "
                  f"lim_ticks {r['lim_ticks']:3d} | cos_min {str(round(r['cos_lim_min'], 4)) if r['cos_lim_min'] is not None else 'n/a':>7} | "
                  f"pos_viol {r['max_pos_viol_deg']:.4f} | acc_viol {r['max_acc_viol_dps2']:.1f}")

    p1, p2 = make_plots(sweep_res, cadence_res)
    out_json = OUT_DIR / "comparison_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_json}\nSaved plots: {p1}, {p2}")


if __name__ == "__main__":
    main()
