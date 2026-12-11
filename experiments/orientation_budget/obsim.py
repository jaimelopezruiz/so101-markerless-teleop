"""Orientation speed-budget simulator (decision D6.5 evidence, 2026-12-11).

Standalone experiment. Imports bridge/, kinematics/ and urdf/ read-only and
changes none of them.

What it is: a copy of bridge.RobotArm.velocity_step (the T3 law) with the
secondary term generalised:

    primary  : qd_task = J1+ . R^T . kp (p_des - p)       dls_operator(position_only=True)
    secondary: qd_ori  = N1 . J2+ . kp_ori e2              b2, Chiaverini simplified (D6.2)
               qd_post = Na . k0 (theta_pref - theta)      posture, null space of [J1; J2]
    qd_sec   = qd_ori + qd_post

e_w = log(R^T R_d) (body frame). Orientation modes (D6.4):
    none       : no orientation term; qd_post = N1 . k0 (theta_pref - theta), exactly as bridge.py
    pitch      : e2 = u_pitch^T e_w, J2 = u_pitch^T Jw  (1 row)     projection per D6.1
    roll       : e2 = u_roll^T  e_w, J2 = u_roll^T  Jw  (1 row)
    pitch_roll : e2 = e_w, J2 = Jw (3 rows, as Experiment 5's b_ch)
u_pitch = Jw[:,1]/|Jw[:,1]|, u_roll = -Jw[:,4]/|Jw[:,4]| (docs/research/ik-orientation-5dof.md, a1).
J2+ is a damped inverse with lam2 = 0.05 (Experiment 5). Na = I - Ja+ Ja with
Ja = [J1; J2] and the primary lam, so the posture term acts only on DOF left
after position and orientation (1 DOF for pitch or roll, about 0 for pitch_roll).

Budget rules (the only thing that differs between rules is how qd_task and
qd_sec are scaled before they are summed; the accel limiter, dt skip and clip
are bridge.py's, unchanged):
    baseline : task into v_max - null_cap (box), qd_sec to ||.||_2 <= null_cap  (bridge.py)
    A        : task into v_max (box); qd_sec to ||.||_2 <= ori_cap, then into the
               asymmetric headroom [-v_max - qd1, v_max - qd1] (box)
    B        : task into v_max - reserve (box); qd_sec into reserve (box)
    C        : task into v_max - reserve (box); qd_sec into the asymmetric headroom
               (which always contains the reserve)
Every scale is ONE scalar per term (uniform scaling, PLAN limiter geometry).
Optional post_cap: the posture part alone is first scaled to ||.||_2 <= post_cap.

Saturated-joint mask (D6.3 check, mask=True): a joint sitting at a URDF limit
(within SAT_TOL) whose unmasked secondary component pushes further into the
limit is removed from the secondary task: with W = diag(free joints),
qd_ori = W N1w (J2 W)+ kp_ori e2, N1w = I - (J1 W)+ (J1 W), and the posture
likewise with Ja W. The primary task is not masked (the clip still acts on it).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from bridge.bridge import (M, Blist, limits, RobotArm, THETALIST_PARK, THETALIST_NEUTRAL,
                           DLS_LAMBDA, VEL_KP, VEL_K0, VEL_MAX_DPS, VEL_NULL_CAP_DPS,
                           VEL_ACCEL_RAMP_S, WS_CENTER, WS_RMIN, MAP_RMAX,
                           _scale_to_box, _scale_to_norm, validate_velocity_params)
from kinematics.core import FKinBody, JacobianBody, MatrixLog3, so3ToVec
from kinematics.ik import dls_operator

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
NOMINAL_DT = 1.0 / 30.0
DT_MAX = 2.0 * NOMINAL_DT          # dt_max_factor 2.0 at 30 fps (D3.1), as tests/test_velocity.py
KP_ORI = 10.0                      # 1/s, orientation gain (Experiment 5 value)
LAM2 = 0.05                        # damping of J2+ (Experiment 5 value)
SAT_TOL = 1e-6                     # rad, "at a limit" for the mask
NORM_BIND = 5                      # bind code: a 2-norm cap set the scale
MODES = ("none", "pitch", "roll", "pitch_roll")
I5 = np.eye(5)


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str                           # baseline | A | B | C
    null_cap_dps: float = 0.0           # baseline: scalar 2-norm cap on qd_sec
    ori_cap_dps: float | None = None    # A: 2-norm cap on qd_sec
    reserve_dps: tuple | None = None    # B, C: per-joint reserve
    post_cap_dps: float | None = None   # optional separate 2-norm cap on the posture part

    def with_post_cap(self, cap_dps: float) -> "Rule":
        return replace(self, name=f"{self.name}+post{cap_dps:g}", post_cap_dps=cap_dps)


RULES = [
    Rule(f"base{VEL_NULL_CAP_DPS:g}", "baseline", null_cap_dps=VEL_NULL_CAP_DPS),
    Rule("base30", "baseline", null_cap_dps=30.0),
    Rule("A30", "A", ori_cap_dps=30.0),
    Rule("A45", "A", ori_cap_dps=45.0),
    Rule("B1", "B", reserve_dps=(0.0, 15.0, 15.0, 15.0, 30.0)),
    Rule("B2", "B", reserve_dps=(0.0, 20.0, 20.0, 20.0, 35.0)),
    Rule("B3", "B", reserve_dps=(5.0, 15.0, 15.0, 15.0, 30.0)),
    Rule("C10", "C", reserve_dps=(10.0, 10.0, 10.0, 10.0, 10.0)),
]
RULE_BY_NAME = {r.name: r for r in RULES}


def dls_pinv(J: np.ndarray, lam: float) -> np.ndarray:
    """Same arithmetic as kinematics.ik.dls_operator (Jt.T @ inv(...))."""
    return J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(J.shape[0]))


def box_ratios(v: np.ndarray, bound: np.ndarray) -> np.ndarray:
    a = np.abs(v)
    r = np.full(v.shape, np.inf)
    over = a > bound
    r[over] = bound[over] / a[over]
    return r


def asym_ratios(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Per-joint largest s with lo_i <= s v_i <= hi_i (lo <= 0 <= hi enforced)."""
    hi = np.maximum(hi, 0.0)
    lo = np.minimum(lo, 0.0)
    r = np.full(v.shape, np.inf)
    up = v > hi
    dn = v < lo
    r[up] = hi[up] / v[up]
    r[dn] = lo[dn] / v[dn]
    return r


def bind_of(r: np.ndarray) -> int:
    m = float(np.min(r))
    return int(np.argmin(r)) if m < 1.0 else -1


def fk(theta) -> np.ndarray:
    return FKinBody(M, Blist, np.asarray(theta, dtype=float))


def R_from_joints(theta_ref, d_pitch_deg=0.0, d_roll_deg=0.0, pitch_abs_deg=None) -> np.ndarray:
    """Target rotation built from joint space: R depends only on pan, the pitch sum
    th2+th3+th4 and wrist_roll, so shifting wrist_flex changes pitch only and
    shifting wrist_roll changes roll only. Exactly reachable in orientation."""
    th = np.array(theta_ref, dtype=float).copy()
    if pitch_abs_deg is not None:
        th[3] += math.radians(pitch_abs_deg) - (th[1] + th[2] + th[3])
    th[3] += math.radians(d_pitch_deg)
    th[4] += math.radians(d_roll_deg)
    return fk(th)[:3, :3]


def rot_angle_deg(R_a, R_b) -> float:
    return math.degrees(float(np.linalg.norm(so3ToVec(MatrixLog3(R_a.T @ R_b)))))


def pitch_roll_deg(theta):
    return math.degrees(theta[1] + theta[2] + theta[3]), math.degrees(-theta[4])


class Sim:
    """velocity_step with a configurable secondary term and budget rule."""

    def __init__(self, theta0, rule: Rule, mode: str = "none", *, mask: bool = False,
                 posture_policy: str = "default",
                 kp=VEL_KP, k0=VEL_K0, kp_ori=KP_ORI, lam=DLS_LAMBDA, lam2=LAM2,
                 v_max_dps=VEL_MAX_DPS, accel_ramp_s=VEL_ACCEL_RAMP_S, dt_max=DT_MAX,
                 track_drag: bool = False):
        assert mode in MODES, mode
        assert posture_policy in ("default", "off_in_pitch", "wrist_roll_in_pitch"), posture_policy
        self.ref = RobotArm(M, Blist, limits, theta_park=THETALIST_PARK, theta_neutral=THETALIST_NEUTRAL)
        self.limits = self.ref.limits
        self.theta_pref = self.ref.theta_pref
        self.theta = np.array(theta0, dtype=float).copy()
        self.qdot_prev = np.zeros(5)
        self.rule, self.mode, self.mask = rule, mode, mask
        self.posture_policy = posture_policy
        self.kp, self.k0, self.kp_ori, self.lam, self.lam2 = kp, k0, kp_ori, lam, lam2
        self.v_max = np.radians(np.asarray(v_max_dps, dtype=float))
        self.accel_ramp_s, self.dt_max = accel_ramp_s, dt_max
        self.null_cap = math.radians(rule.null_cap_dps)
        self.ori_cap = None if rule.ori_cap_dps is None else math.radians(rule.ori_cap_dps)
        self.reserve = None if rule.reserve_dps is None else np.radians(np.asarray(rule.reserve_dps, dtype=float))
        self.post_cap = None if rule.post_cap_dps is None else math.radians(rule.post_cap_dps)
        self.track_drag = track_drag
        self.diag = {}

    # ------------------------------------------------------------------ secondary
    def _secondary(self, theta, T_sb, N, R_d):
        y_post = self.k0 * (self.theta_pref - theta)
        if self.mode == "none" and not self.mask:
            return None, N @ y_post, None, np.zeros(5, dtype=bool)        # bridge.py's qd_null
        Jb = JacobianBody(Blist, theta)
        J1, Jw = Jb[3:6, :], Jb[0:3, :]
        J2 = e2 = None
        if self.mode != "none":
            e_w = so3ToVec(MatrixLog3(T_sb[:3, :3].T @ R_d))
            if self.mode == "pitch_roll":
                J2, e2 = Jw, e_w
            else:
                if self.mode == "pitch":
                    u = Jw[:, 1] / np.linalg.norm(Jw[:, 1])
                else:
                    u = -Jw[:, 4] / np.linalg.norm(Jw[:, 4])
                J2, e2 = u[None, :] @ Jw, np.array([u @ e_w])
        lam, lam2 = self.lam, self.lam2

        def build(w):
            if w is None:
                N1 = N
                if J2 is None:
                    return None, N1 @ y_post
                q_ori = N1 @ (dls_pinv(J2, lam2) @ (self.kp_ori * e2))
                if self.posture_policy != "default" and self.mode == "pitch_roll":
                    return q_ori, np.zeros(5)
                if self.posture_policy == "off_in_pitch" and self.mode == "pitch":
                    return q_ori, np.zeros(5)
                if self.posture_policy == "wrist_roll_in_pitch" and self.mode == "pitch":
                    y_wr = np.zeros(5)
                    y_wr[4] = y_post[4]
                    return q_ori, N1 @ y_wr
                Ja = np.vstack([J1, J2])
                Na = I5 - dls_pinv(Ja, lam) @ Ja
                return q_ori, Na @ y_post
            J1w = J1 * w
            N1 = I5 - dls_pinv(J1w, lam) @ J1w
            if J2 is None:
                return None, w * (N1 @ y_post)
            J2w = J2 * w
            q_ori = w * (N1 @ (dls_pinv(J2w, lam2) @ (self.kp_ori * e2)))
            if self.posture_policy != "default" and self.mode == "pitch_roll":
                return q_ori, np.zeros(5)
            if self.posture_policy == "off_in_pitch" and self.mode == "pitch":
                return q_ori, np.zeros(5)
            if self.posture_policy == "wrist_roll_in_pitch" and self.mode == "pitch":
                y_wr = np.zeros(5)
                y_wr[4] = y_post[4]
                return q_ori, w * (N1 @ y_wr)
            Jaw = np.vstack([J1, J2]) * w
            Na = I5 - dls_pinv(Jaw, lam) @ Jaw
            return q_ori, w * (Na @ y_post)

        q_ori, q_post = build(None)
        sat = np.zeros(5, dtype=bool)
        if self.mask:
            qs = q_post if q_ori is None else q_ori + q_post
            lo, hi = self.limits[:, 0], self.limits[:, 1]
            sat = ((theta <= lo + SAT_TOL) & (qs < 0.0)) | ((theta >= hi - SAT_TOL) & (qs > 0.0))
            if sat.any():
                q_ori, q_post = build((~sat).astype(float))
        return q_ori, q_post, e2, sat

    # ----------------------------------------------------------------------- step
    def step(self, x: float, z: float, dt, R_d=None) -> np.ndarray:
        rule = self.rule
        if rule.kind == "baseline":
            v_max = validate_velocity_params(kp=self.kp, k0=self.k0, v_max=self.v_max, null_cap=self.null_cap,
                                             accel_ramp_s=self.accel_ramp_s, dt_max=self.dt_max, lam=self.lam,
                                             n_joints=len(self.theta))
            budget_task = v_max - self.null_cap
        else:
            v_max = validate_velocity_params(kp=self.kp, k0=self.k0, v_max=self.v_max, null_cap=0.0,
                                             accel_ramp_s=self.accel_ramp_s, dt_max=self.dt_max, lam=self.lam,
                                             n_joints=len(self.theta))
            budget_task = v_max if rule.kind == "A" else v_max - self.reserve
            if np.any(budget_task <= 0.0):
                raise ValueError("reserve must be below v_max on every joint")
        if dt is None or not math.isfinite(dt) or dt <= 0.0 or dt > self.dt_max:
            self.qdot_prev = np.zeros_like(self.qdot_prev)
            self.diag = {"skipped": True, "dt": dt}
            return self.theta

        theta = self.theta
        T_sb = FKinBody(M, Blist, theta)
        p_des = np.array([x, self.ref.T_rest[1], z])
        e_p = p_des - T_sb[:3, 3]
        J_pinv, N = dls_operator(Blist, theta, position_only=True, lam=self.lam)
        qd_task = J_pinv @ (T_sb[:3, :3].T @ (self.kp * e_p))
        q_ori, q_post, e2, sat = self._secondary(theta, T_sb, N, R_d)
        if self.post_cap is not None:
            q_post = _scale_to_norm(q_post, self.post_cap) * q_post
        qd_sec = q_post if q_ori is None else q_ori + q_post

        if rule.kind == "baseline":
            s_task = _scale_to_box(qd_task, budget_task)
            s_null = _scale_to_norm(qd_sec, self.null_cap)
            qd_cmd = s_task * qd_task + s_null * qd_sec
            task_bind = bind_of(box_ratios(qd_task, budget_task))
            null_bind = NORM_BIND if s_null < 1.0 else -1
        elif rule.kind == "A":
            s_task = _scale_to_box(qd_task, v_max)
            qd1 = s_task * qd_task
            s_n = _scale_to_norm(qd_sec, self.ori_cap)
            r = asym_ratios(s_n * qd_sec, -v_max - qd1, v_max - qd1)
            s_b = min(1.0, float(np.min(r)))
            s_null = s_n * s_b
            qd_cmd = qd1 + s_null * qd_sec
            task_bind = bind_of(box_ratios(qd_task, v_max))
            null_bind = bind_of(r) if s_b < 1.0 else (NORM_BIND if s_n < 1.0 else -1)
        elif rule.kind == "B":
            s_task = _scale_to_box(qd_task, budget_task)
            s_null = _scale_to_box(qd_sec, self.reserve)
            qd_cmd = s_task * qd_task + s_null * qd_sec
            task_bind = bind_of(box_ratios(qd_task, budget_task))
            null_bind = bind_of(box_ratios(qd_sec, self.reserve))
        elif rule.kind == "C":
            s_task = _scale_to_box(qd_task, budget_task)
            qd1 = s_task * qd_task
            r = asym_ratios(qd_sec, -v_max - qd1, v_max - qd1)
            s_null = min(1.0, float(np.min(r)))
            qd_cmd = qd1 + s_null * qd_sec
            task_bind = bind_of(box_ratios(qd_task, budget_task))
            null_bind = bind_of(r)
        else:
            raise ValueError(rule.kind)

        dq = qd_cmd - self.qdot_prev
        acc_bound = (v_max / self.accel_ramp_s) * dt
        s_acc = _scale_to_box(dq, acc_bound)
        qd = self.qdot_prev + s_acc * dq

        if not np.all(np.isfinite(qd)):
            self.qdot_prev = np.zeros_like(self.qdot_prev)
            self.diag = {"skipped": True, "dt": dt, "nonfinite": True}
            return self.theta

        qd_unclipped = qd
        theta_unclipped = theta + qd * dt
        theta_next, qd = self.ref._apply_joint_limits(theta, theta_unclipped, qd, dt)
        if not (np.all(np.isfinite(theta_next)) and np.all(np.isfinite(qd))):
            self.qdot_prev = np.zeros_like(self.qdot_prev)
            self.diag = {"skipped": True, "dt": dt, "nonfinite": True}
            return self.theta
        clipped = qd is not qd_unclipped
        drag = 0.0
        if clipped and self.track_drag:
            drag = float(np.linalg.norm(fk(theta_next)[:3, 3] - fk(theta_unclipped)[:3, 3]))
        self.theta = theta_next
        self.qdot_prev = qd
        ori_err = None if e2 is None else float(np.linalg.norm(e2))
        self.diag = {"skipped": False, "dt": dt, "s_task": s_task, "s_null": s_null, "s_acc": s_acc,
                     "task_bind": task_bind, "null_bind": null_bind,
                     "acc_bind": bind_of(box_ratios(dq, acc_bound)),
                     "err_m": float(np.linalg.norm(e_p)), "ori_err": ori_err,
                     "clipped": clipped, "drag_m": drag, "sat": sat,
                     "qd_task": s_task * qd_task, "qd_sec": s_null * qd_sec,
                     "qd_ori": None if q_ori is None else s_null * q_ori, "qd_post": s_null * q_post}
        return theta_next
