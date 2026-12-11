"""Standalone numerical comparison of 5-DOF orientation IK options on the SO-101.

Imports ``kinematics/`` and ``urdf/`` read-only. Never modifies repo core files.
Evaluates:
  (a-naive)     Body-Jacobian row slicing [1, 2, 3, 4, 5] (drops body omega_x)
  (a-pr)        Arm-plane 5-DOF task rows [u_pitch, u_roll, v_b] projecting 3D e_omega_b
  (a-pr-angle)  Arm-plane 5-DOF task rows with explicit (phi_d, rho_d) angle errors
  (b-ns)        Task priority: position primary, 3D orientation in null space (Nakamura / Siciliano-Slotine)
  (b-ch)        Task priority: position primary, Chiaverini simplified damped null-space projection
  (c)           Full 6-D weighted DLS with soft orientation weights w_ori in {1.0, 0.3, 0.1, 0.03, 0.01}
  (d)           Closed-form analytic decoupling for SO-101 (p, pitch, roll)
Option (e) (QP differential IK) is not exercised here.

The iterative solver below is a benchmark solver, NOT kinematics.ik.IKinBodyDLS:
decoupled errors R^T (p_d - p) and log(R^T R_d) instead of MatrixLog6, a 0.5 rad
step-norm cap, an early exit when the step is below 1e-5 rad, maxiters 80 (not
200) and its own dls_pinv. Experiment 5 is a simplified velocity loop, NOT the
T3 law in bridge.RobotArm.velocity_step: no theta_pref posture term, no
null_cap budget split, no acceleration ramp, no dt_max handling; one uniform
box scale to VEL_MAX_DPS (set C, read from bridge/bridge.py) and a per-joint clip
at the URDF limits.

Run from the repo root:
    python -u -m experiments.ik_orientation.compare_orientation_ik
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kinematics.core import Adjoint, FKinBody, JacobianBody, MatrixLog3, TransInv, so3ToVec
from urdf.parser import findMnS

SEED = 20261207
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_JSON = Path(__file__).resolve().parent / "results.json"
OUT_PLOT = REPO_ROOT / "docs" / "media" / "tests" / "g8_ik_orientation_comparison.png"

# Velocity caps: set C (agent-tickets/decisions.md D2.1/D2.2). Read from the text of
# bridge/bridge.py (no import) and checked against the decided values, so a later
# change to the caps makes this script fail loudly instead of silently using stale caps.
VEL_MAX_DPS_SET_C = (79.1, 120.2, 126.6, 63.6, 44.3)
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def read_bridge_vel_max_dps() -> tuple[float, ...]:
    txt = (REPO_ROOT / "bridge" / "bridge.py").read_text(encoding="utf-8")
    m = re.search(r"^VEL_MAX_DPS\s*=\s*\(([^)]*)\)", txt, flags=re.MULTILINE)
    if m is None:
        raise RuntimeError("VEL_MAX_DPS not found in bridge/bridge.py")
    vals = tuple(float(v) for v in m.group(1).split(",") if v.strip())
    if vals != VEL_MAX_DPS_SET_C:
        raise RuntimeError(f"bridge.py VEL_MAX_DPS {vals} != set C {VEL_MAX_DPS_SET_C}; update this script")
    return vals

M, Slist, limits = findMnS()
Blist = np.array([Adjoint(TransInv(M)) @ Slist[:, i] for i in range(Slist.shape[1])]).T

# Exact URDF home joint positions (from forward chain of so101_new_calib.urdf)
Q1 = np.array([0.0388353, 0.0, 0.0624])
Q2 = np.array([0.0692345, -0.0182778, 0.1166])
Q3 = np.array([0.0972345, -0.0182778, 0.22917])
Q4 = np.array([0.2321345, -0.0182778, 0.23437])
Q5 = np.array([0.2932345, -0.0001778, 0.23437])
P_EE0 = M[:3, 3]
DX12, DZ12 = Q2[0] - Q1[0], Q2[2] - Q1[2]
_V1, _V2 = Q3 - Q2, Q4 - Q3
L1, L2 = float(np.hypot(_V1[0], _V1[2])), float(np.hypot(_V2[0], _V2[2]))
ALPHA1, ALPHA2 = float(np.arctan2(_V1[0], _V1[2])), float(np.arctan2(_V2[0], _V2[2]))
D45, D5E = Q5 - Q4, P_EE0 - Q5


def wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def pose_errors(T_cur: np.ndarray, T_des: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Decoupled body-frame errors (e_omega_b, e_v_b) and scalar norms (rad, m)."""
    R_c, p_c = T_cur[:3, :3], T_cur[:3, 3]
    R_d, p_d = T_des[:3, :3], T_des[:3, 3]
    e_v_b = R_c.T @ (p_d - p_c)
    e_omg_b = so3ToVec(MatrixLog3(R_c.T @ R_d))
    pos_err = float(np.linalg.norm(p_d - p_c))
    rot_err = float(np.linalg.norm(e_omg_b))
    return e_omg_b, e_v_b, rot_err, pos_err


def pitch_roll_from_theta(th: np.ndarray) -> tuple[float, float]:
    return float(th[1] + th[2] + th[3]), float(-th[4])


def dls_pinv(J: np.ndarray, lam: float) -> np.ndarray:
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(m))


@dataclass
class SolveResult:
    theta: np.ndarray
    pos_err_m: float
    rot_err_rad: float
    iters: int
    converged: bool


def solve_iterative(
    T_des: np.ndarray,
    theta0: np.ndarray,
    mode: str,
    *,
    phi_des: float | None = None,
    th5_des: float | None = None,
    w_ori: float = 0.2,
    lam: float = 0.01,
    lam2: float = 0.05,
    maxiters: int = 80,
    ev: float = 5e-3,
    eomg: float = 1e-2,
    step_tol: float = 1e-5,
) -> SolveResult:
    """Iterative Newton-Raphson DLS solver with in-loop joint clamping."""
    th = np.clip(np.asarray(theta0, dtype=float).copy(), limits[:, 0], limits[:, 1])
    iters = 0
    for it in range(maxiters):
        T_cur = FKinBody(M, Blist, th)
        e_omg, e_v, r_err, p_err = pose_errors(T_cur, T_des)
        if p_err < ev and r_err < eomg:
            return SolveResult(th, p_err, r_err, it, True)

        Jb = JacobianBody(Blist, th)
        if mode == "a_naive":
            J_t = np.vstack([w_ori * Jb[1:3, :], Jb[3:6, :]])
            e_t = np.concatenate([w_ori * e_omg[1:3], e_v])
            dth = dls_pinv(J_t, lam) @ e_t
        elif mode == "a_pr":
            u_pitch = Jb[0:3, 1] / np.linalg.norm(Jb[0:3, 1])
            u_roll = -Jb[0:3, 4] / np.linalg.norm(Jb[0:3, 4])
            P = np.vstack([u_pitch, u_roll])
            J_t = np.vstack([w_ori * (P @ Jb[0:3, :]), Jb[3:6, :]])
            e_t = np.concatenate([w_ori * (P @ e_omg), e_v])
            dth = dls_pinv(J_t, lam) @ e_t
        elif mode == "a_pr_angle":
            # Explicit 5-DOF coordinates (phi = th2+th3+th4, rho = -th5, p)
            assert phi_des is not None and th5_des is not None
            e_phi = wrap_angle(phi_des - (th[1] + th[2] + th[3]))
            e_rho = wrap_angle((-th5_des) - (-th[4]))
            if p_err < ev and abs(e_phi) < eomg and abs(e_rho) < eomg:
                return SolveResult(th, p_err, r_err, it, True)
            J_pr = np.array([
                [0.0, 1.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, -1.0],
            ])
            J_t = np.vstack([w_ori * J_pr, Jb[3:6, :]])
            e_t = np.concatenate([w_ori * np.array([e_phi, e_rho]), e_v])
            dth = dls_pinv(J_t, lam) @ e_t
        elif mode == "b_ns":
            J1, J2 = Jb[3:6, :], Jb[0:3, :]
            J1p = dls_pinv(J1, lam)
            N1 = np.eye(5) - J1p @ J1
            dq1 = J1p @ e_v
            J2_bar = J2 @ N1
            J2_bar_p = dls_pinv(J2_bar, lam2)
            dq2 = N1 @ (J2_bar_p @ (e_omg - J2 @ dq1))
            dth = dq1 + dq2
        elif mode == "b_ch":
            J1, J2 = Jb[3:6, :], Jb[0:3, :]
            J1p = dls_pinv(J1, lam)
            N1 = np.eye(5) - J1p @ J1
            dq1 = J1p @ e_v
            J2p = dls_pinv(J2, lam2)
            dq2 = N1 @ (J2p @ e_omg)
            dth = dq1 + dq2
        elif mode == "c_wdls":
            J_t = np.vstack([w_ori * Jb[0:3, :], Jb[3:6, :]])
            e_t = np.concatenate([w_ori * e_omg, e_v])
            dth = dls_pinv(J_t, lam) @ e_t
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if not np.all(np.isfinite(dth)):
            break

        nrm = float(np.linalg.norm(dth))
        if nrm > 0.5:
            dth = dth * (0.5 / nrm)

        th_next = np.clip(th + dth, limits[:, 0], limits[:, 1])
        iters = it + 1
        if np.linalg.norm(th_next - th) < step_tol:
            th = th_next
            break
        th = th_next

    T_cur = FKinBody(M, Blist, th)
    _, _, r_err, p_err = pose_errors(T_cur, T_des)
    return SolveResult(th, p_err, r_err, iters, (p_err < ev and r_err < eomg))


def solve_analytic_all(p_des: np.ndarray, phi_des: float, theta5_des: float) -> list[np.ndarray]:
    """Closed-form 5-DOF IK for SO-101 given (p_des, pitch phi=th2+th3+th4, wrist_roll th5)."""
    w_arm = rot_y(phi_des) @ (D45 + rot_x(-theta5_des) @ D5E)
    y_arm = Q4[1] + w_arm[1]
    dx, dy = p_des[0] - Q1[0], p_des[1] - Q1[1]
    r_xy = float(np.hypot(dx, dy))
    if r_xy < abs(y_arm) + 1e-12:
        return []
    phi_xy = float(np.arctan2(dy, dx))
    a_sin = float(np.arcsin(np.clip(y_arm / r_xy, -1.0, 1.0)))
    sols = []
    for th1_raw in (a_sin - phi_xy, math.pi - a_sin - phi_xy):
        th1 = wrap_angle(th1_raw)
        r_arm = dx * math.cos(th1) - dy * math.sin(th1)
        x24 = r_arm - DX12 - w_arm[0]
        z24 = (p_des[2] - Q1[2]) - DZ12 - w_arm[2]
        d2 = x24 * x24 + z24 * z24
        cos_beta = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
        if abs(cos_beta) > 1.0 + 1e-4:
            continue
        beta_abs = float(np.arccos(np.clip(cos_beta, -1.0, 1.0)))
        psi_target = float(np.arctan2(x24, z24))
        for sign in (+1.0, -1.0):
            delta = sign * beta_abs
            th3 = wrap_angle(delta - (ALPHA2 - ALPHA1))
            gamma = float(np.arctan2(L2 * math.sin(delta), L1 + L2 * math.cos(delta)))
            th2 = wrap_angle(psi_target - ALPHA1 - gamma)
            th4 = wrap_angle(phi_des - th2 - th3)
            th = np.array([th1, th2, th3, th4, theta5_des], dtype=float)
            if np.all(th >= limits[:, 0] - 1e-5) and np.all(th <= limits[:, 1] + 1e-5):
                sols.append(np.clip(th, limits[:, 0], limits[:, 1]))
    return sols


def solve_analytic_closest(T_des: np.ndarray, phi_des: float, th5_des: float, theta0: np.ndarray) -> SolveResult:
    sols = solve_analytic_all(T_des[:3, 3], phi_des, th5_des)
    if not sols:
        T_cur = FKinBody(M, Blist, theta0)
        _, _, r_err, p_err = pose_errors(T_cur, T_des)
        return SolveResult(theta0.copy(), p_err, r_err, 0, False)
    best = min(sols, key=lambda s: float(np.linalg.norm(s - theta0)))
    T_cur = FKinBody(M, Blist, best)
    _, _, r_err, p_err = pose_errors(T_cur, T_des)
    return SolveResult(best, p_err, r_err, 1, (p_err < 5e-3 and r_err < 1e-2))


def run_benchmark(
    key: str,
    title: str,
    targets: list[tuple[np.ndarray, np.ndarray, float, float, np.ndarray]],
    methods: list[tuple[str, str, dict]],
) -> dict:
    print(f"\n=== {title} ===", flush=True)
    hdr = (
        f"{'Method':24s} | {'Pos<5mm':>7s} | {'FullOK':>7s} | "
        f"{'Pos med/p95/max (mm)':>22s} | {'Ori med/p95 (deg)':>18s} | "
        f"{'Pitch/Roll p95 (deg)':>20s} | {'ms':>6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    out = {}
    for label, mode, kw in methods:
        res_list = []
        dp_list = []
        dr_list = []
        t0 = time.perf_counter()
        for T_des, th0, phi_d, th5_d, _ in targets:
            if mode == "d_analytic":
                r = solve_analytic_closest(T_des, phi_d, th5_d, th0)
            elif mode == "a_pr_angle":
                r = solve_iterative(T_des, th0, mode, phi_des=phi_d, th5_des=th5_d, **kw)
            else:
                r = solve_iterative(T_des, th0, mode, **kw)
            res_list.append(r)
            phi_s, rho_s = pitch_roll_from_theta(r.theta)
            dp_list.append(abs(math.degrees(wrap_angle(phi_d - phi_s))))
            dr_list.append(abs(math.degrees(wrap_angle((-th5_d) - rho_s))))
        dt_ms = (time.perf_counter() - t0) * 1e3 / max(len(targets), 1)
        pos_mm = np.array([r.pos_err_m * 1e3 for r in res_list])
        ori_deg = np.array([math.degrees(r.rot_err_rad) for r in res_list])
        dp = np.array(dp_list)
        dr = np.array(dr_list)
        rec = {
            "pos_ok_pct": round(float(100.0 * np.mean(pos_mm < 5.0)), 2),
            "full_ok_pct": round(float(100.0 * np.mean([r.converged for r in res_list])), 2),
            "pos_med_mm": round(float(np.median(pos_mm)), 3),
            "pos_p95_mm": round(float(np.percentile(pos_mm, 95)), 3),
            "pos_max_mm": round(float(np.max(pos_mm)), 3),
            "ori_med_deg": round(float(np.median(ori_deg)), 3),
            "ori_p95_deg": round(float(np.percentile(ori_deg, 95)), 3),
            "pitch_p95_deg": round(float(np.percentile(dp, 95)), 3),
            "roll_p95_deg": round(float(np.percentile(dr, 95)), 3),
            "ms_per_solve": round(float(dt_ms), 3),
            "mean_iters": round(float(np.mean([r.iters for r in res_list])), 2),
        }
        out[label] = rec
        print(
            f"{label:24s} | {rec['pos_ok_pct']:6.1f}% | {rec['full_ok_pct']:6.1f}% | "
            f"{rec['pos_med_mm']:6.2f}/{rec['pos_p95_mm']:6.2f}/{rec['pos_max_mm']:7.2f} | "
            f"{rec['ori_med_deg']:7.2f}/{rec['ori_p95_deg']:8.2f} | "
            f"{rec['pitch_p95_deg']:8.2f} / {rec['roll_p95_deg']:8.2f} | "
            f"{rec['ms_per_solve']:6.2f}",
            flush=True,
        )
    return out


def velocity_rollout_test() -> dict:
    """Simplified velocity loop (dt=1/30 s) on three stress cases. Not the T3 law:
    no posture term, no null_cap split, no accel ramp, no dt_max handling."""
    v_max_dps = read_bridge_vel_max_dps()
    print("\n=== Experiment 5: simplified velocity loop (dt=1/30 s, Kp=10/s, 3 s, set C caps) ===", flush=True)
    print(f"  VEL_MAX_DPS (set C, from bridge/bridge.py) = {v_max_dps}", flush=True)
    dt = 1.0 / 30.0
    n_steps = 90
    kp_p, kp_o = 10.0, 10.0
    lam, lam2 = 0.01, 0.05
    v_max = np.radians(np.array(v_max_dps))
    bind_log: list[int] = []

    def step_vel(th: np.ndarray, T_des: np.ndarray, mode: str, w_ori: float = 0.2) -> np.ndarray:
        T_cur = FKinBody(M, Blist, th)
        e_omg, e_v, _, _ = pose_errors(T_cur, T_des)
        Jb = JacobianBody(Blist, th)
        v_des = kp_p * e_v
        w_des = kp_o * e_omg
        if mode == "a_pr":
            u_p = Jb[0:3, 1] / np.linalg.norm(Jb[0:3, 1])
            u_r = -Jb[0:3, 4] / np.linalg.norm(Jb[0:3, 4])
            P = np.vstack([u_p, u_r])
            J_t = np.vstack([w_ori * (P @ Jb[0:3, :]), Jb[3:6, :]])
            e_t = np.concatenate([w_ori * (P @ w_des), v_des])
            qd = dls_pinv(J_t, lam) @ e_t
        elif mode == "b_ns":
            J1, J2 = Jb[3:6, :], Jb[0:3, :]
            J1p = dls_pinv(J1, lam)
            N1 = np.eye(5) - J1p @ J1
            qd1 = J1p @ v_des
            J2b = J2 @ N1
            qd2 = N1 @ (dls_pinv(J2b, lam2) @ (w_des - J2 @ qd1))
            qd = qd1 + qd2
        elif mode == "b_ch":
            J1, J2 = Jb[3:6, :], Jb[0:3, :]
            J1p = dls_pinv(J1, lam)
            N1 = np.eye(5) - J1p @ J1
            qd = J1p @ v_des + N1 @ (dls_pinv(J2, lam2) @ w_des)
        elif mode == "c_wdls":
            J_t = np.vstack([w_ori * Jb[0:3, :], Jb[3:6, :]])
            e_t = np.concatenate([w_ori * w_des, v_des])
            qd = dls_pinv(J_t, lam) @ e_t
        else:
            raise ValueError(mode)
        over = np.abs(qd) > v_max
        if np.any(over):
            ratios = np.full(qd.shape, np.inf)
            ratios[over] = v_max[over] / np.abs(qd[over])
            bind_log.append(int(np.argmin(ratios)))   # joint that set the uniform scale
            qd = qd * float(np.min(ratios))
        return qd

    th_neutral = np.radians([0.0, -37.7, 11.4, 19.2, 0.0])
    T_neutral = FKinBody(M, Blist, th_neutral)

    T_yaw = T_neutral.copy()
    T_yaw[:3, :3] = rot_z(math.radians(30.0)) @ T_neutral[:3, :3]

    th_vert = np.radians([10.0, 10.0, 20.0, 60.0, 45.0])  # phi = 90 deg
    T_vert = FKinBody(M, Blist, th_vert)

    th_stretch = np.radians([0.0, -10.0, -73.82, 10.0, 20.0])  # true elbow-stretched singularity (delta = 0)
    th_stretch_init = np.radians([0.0, -25.0, -55.0, 20.0, 0.0])
    T_stretch = FKinBody(M, Blist, th_stretch)

    cases = [
        ("yaw_30_neutral", "Case 1: +30 deg unreachable yaw at NEUTRAL", th_neutral, T_yaw),
        ("vertical_gripper", "Case 2: Vertical-down gripper (phi=90 deg, roll=45 deg)", th_neutral, T_vert),
        ("elbow_singularity", "Case 3: Elbow-stretched singularity (delta=0 deg)", th_stretch_init, T_stretch),
    ]
    vel_methods = [
        ("a_pr (w=0.2)", "a_pr", 0.2),
        ("b_ns (lam2=0.05)", "b_ns", 0.0),
        ("b_ch (lam2=0.05)", "b_ch", 0.0),
        ("c_wdls (w=0.1)", "c_wdls", 0.1),
        ("c_wdls (w=0.01)", "c_wdls", 0.01),
    ]
    out = {}
    for ckey, cname, th0, T_des in cases:
        print(f"\n  {cname}", flush=True)
        print(f"  {'Method':20s} | {'Final pos (mm)':>14s} | {'Max pos (mm)':>12s} | {'Final ori (deg)':>15s} | {'Peak |qd| (deg/s)':>17s} | scaled ticks, binding joint", flush=True)
        print("  " + "-" * 120, flush=True)
        out[ckey] = {}
        for label, mode, w in vel_methods:
            th = th0.copy()
            max_p = 0.0
            peak_qd = 0.0
            peak_joint = np.zeros(5)
            bind_log.clear()
            for _ in range(n_steps):
                qd = step_vel(th, T_des, mode, w_ori=w)
                peak_qd = max(peak_qd, float(np.max(np.abs(np.degrees(qd)))))
                peak_joint = np.maximum(peak_joint, np.abs(np.degrees(qd)))
                th = np.clip(th + qd * dt, limits[:, 0], limits[:, 1])
                _, _, r_e, p_e = pose_errors(FKinBody(M, Blist, th), T_des)
                max_p = max(max_p, p_e * 1e3)
            _, _, r_e, p_e = pose_errors(FKinBody(M, Blist, th), T_des)
            bind_counts = {JOINT_NAMES[j]: bind_log.count(j) for j in sorted(set(bind_log))}
            out[ckey][label] = {
                "final_pos_mm": round(p_e * 1e3, 3),
                "max_pos_mm": round(max_p, 3),
                "final_ori_deg": round(math.degrees(r_e), 3),
                "peak_qd_dps": round(peak_qd, 2),
                "peak_qd_per_joint_dps": [round(float(v), 2) for v in peak_joint],
                "scaled_ticks": len(bind_log),
                "binding_joint_counts": bind_counts,
            }
            print(f"  {label:20s} | {p_e*1e3:14.2f} | {max_p:12.2f} | {math.degrees(r_e):15.2f} | {peak_qd:17.1f} | {len(bind_log)} {bind_counts}", flush=True)
    return out


def make_plot(results: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot (matplotlib unavailable: {exc})", flush=True)
        return

    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Reachable success rate (Exp 1A vs Exp 2 high-roll)
    ax = axes[0]
    m1 = ["a_naive (w=0.2)", "a_pr (w=0.2)", "a_pr_angle (w=0.2)", "b_ns (lam2=0.05)", "b_ch (lam2=0.05)", "c_wdls (w=0.1)", "d_analytic"]
    short = ["a_naive\n(body)", "a_pr\n[p,r,v]", "a_angle\n(phi,rho)", "b_ns\n(Nakamura)", "b_ch\n(Chiaverini)", "c_wdls\n(w=0.1)", "d_analytic"]
    x = np.arange(len(m1))
    w_bar = 0.36
    y1a = [results["exp1a_reachable_02"][k]["full_ok_pct"] for k in m1]
    y2 = [results["exp2_high_roll"][k]["full_ok_pct"] for k in m1]
    ax.bar(x - w_bar / 2, y1a, w_bar, label="All reachable (noise 0.2 rad)", color="#2b6cb0")
    ax.bar(x + w_bar / 2, y2, w_bar, label="Near |roll|=90 deg", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.5, rotation=18, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Full-pose convergence (%)")
    ax.set_title("Reachable Targets & Roll Singularity Trap")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Unreachable +30 deg world yaw -> position drift (median & p95 mm)
    ax = axes[1]
    m3 = ["a_pr (w=0.2)", "a_pr_angle (w=0.2)", "b_ns (lam2=0.05)", "b_ch (lam2=0.05)", "c_wdls (w=1.0)", "c_wdls (w=0.3)", "c_wdls (w=0.1)", "c_wdls (w=0.03)", "c_wdls (w=0.01)"]
    s3 = ["a_pr", "a_angle", "b_ns", "b_ch", "c w=1", "c w=.3", "c w=.1", "c w=.03", "c w=.01"]
    x3 = np.arange(len(m3))
    med3 = [results["exp3_unreachable_yaw"][k]["pos_med_mm"] for k in m3]
    p953 = [results["exp3_unreachable_yaw"][k]["pos_p95_mm"] for k in m3]
    ax.bar(x3 - 0.18, med3, 0.36, label="Median pos drift (mm)", color="#319795")
    ax.bar(x3 + 0.18, p953, 0.36, label="p95 pos drift (mm)", color="#e53e3e")
    ax.set_xticks(x3)
    ax.set_xticklabels(s3, fontsize=7.5, rotation=20)
    ax.set_ylabel("End-effector position drift (mm)")
    ax.set_title("Unreachable +30 deg Yaw: Position Drift")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Infeasible pitch (+60 deg) -> position drift vs pitch error
    ax = axes[2]
    m4 = ["a_pr (w=0.2)", "a_pr_angle (w=0.2)", "b_ns (lam2=0.05)", "b_ch (lam2=0.05)", "c_wdls (w=0.3)", "c_wdls (w=0.1)", "c_wdls (w=0.01)"]
    s4 = ["a_pr\nw=0.2", "a_angle\nw=0.2", "b_ns", "b_ch", "c_wdls\nw=0.3", "c_wdls\nw=0.1", "c_wdls\nw=0.01"]
    x4 = np.arange(len(m4))
    pos4 = [results["exp4_infeasible_pitch"][k]["pos_med_mm"] for k in m4]
    p954 = [results["exp4_infeasible_pitch"][k]["pos_p95_mm"] for k in m4]
    ax.bar(x4 - 0.18, pos4, 0.36, label="Median pos drift (mm)", color="#319795")
    ax.bar(x4 + 0.18, p954, 0.36, label="p95 pos drift (mm)", color="#e53e3e")
    ax.set_xticks(x4)
    ax.set_xticklabels(s4, fontsize=7.5)
    ax.set_ylabel("End-effector position drift (mm)")
    ax.set_title("Infeasible Pitch (+60 deg): Position Drift")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PLOT, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot to {OUT_PLOT}", flush=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    methods_all = [
        ("a_naive (w=0.2)", "a_naive", {"w_ori": 0.2, "lam": 0.01}),
        ("a_pr (w=0.2)", "a_pr", {"w_ori": 0.2, "lam": 0.01}),
        ("a_pr_angle (w=0.2)", "a_pr_angle", {"w_ori": 0.2, "lam": 0.01}),
        ("b_ns (lam2=0.05)", "b_ns", {"lam": 0.01, "lam2": 0.05}),
        ("b_ch (lam2=0.05)", "b_ch", {"lam": 0.01, "lam2": 0.05}),
        ("c_wdls (w=1.0)", "c_wdls", {"w_ori": 1.0, "lam": 0.01}),
        ("c_wdls (w=0.3)", "c_wdls", {"w_ori": 0.3, "lam": 0.01}),
        ("c_wdls (w=0.1)", "c_wdls", {"w_ori": 0.1, "lam": 0.01}),
        ("c_wdls (w=0.03)", "c_wdls", {"w_ori": 0.03, "lam": 0.01}),
        ("c_wdls (w=0.01)", "c_wdls", {"w_ori": 0.01, "lam": 0.01}),
        ("d_analytic", "d_analytic", {}),
    ]

    margin = np.radians([10.0, 10.0, 10.0, 10.0, 10.0])
    lo, hi = limits[:, 0] + margin, limits[:, 1] - margin

    targets_1a = []
    for _ in range(150):
        th_t = rng.uniform(lo, hi)
        th0 = np.clip(th_t + rng.uniform(-0.2, 0.2, size=5), limits[:, 0], limits[:, 1])
        T_d = FKinBody(M, Blist, th_t)
        targets_1a.append((T_d, th0, float(th_t[1] + th_t[2] + th_t[3]), float(th_t[4]), th_t))

    targets_1b = []
    for _ in range(150):
        th_t = rng.uniform(lo, hi)
        th0 = np.clip(th_t + rng.uniform(-0.6, 0.6, size=5), limits[:, 0], limits[:, 1])
        T_d = FKinBody(M, Blist, th_t)
        targets_1b.append((T_d, th0, float(th_t[1] + th_t[2] + th_t[3]), float(th_t[4]), th_t))

    targets_2 = []
    for _ in range(100):
        th_t = rng.uniform(lo, hi)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        th_t[4] = sign * math.radians(rng.uniform(75.0, 105.0))
        th0 = np.clip(th_t + rng.uniform(-0.2, 0.2, size=5), limits[:, 0], limits[:, 1])
        T_d = FKinBody(M, Blist, th_t)
        targets_2.append((T_d, th0, float(th_t[1] + th_t[2] + th_t[3]), float(th_t[4]), th_t))

    targets_3 = []
    for _ in range(100):
        th_t = rng.uniform(lo, hi)
        phi_t = th_t[1] + th_t[2] + th_t[3]
        while abs(math.degrees(phi_t)) > 60.0:
            th_t = rng.uniform(lo, hi)
            phi_t = th_t[1] + th_t[2] + th_t[3]
        T_true = FKinBody(M, Blist, th_t)
        T_unreach = T_true.copy()
        T_unreach[:3, :3] = rot_z(math.radians(30.0)) @ T_true[:3, :3]
        targets_3.append((T_unreach, th_t.copy(), float(phi_t), float(th_t[4]), th_t))

    targets_4 = []
    while len(targets_4) < 100:
        th_t = rng.uniform(lo, hi)
        T_true = FKinBody(M, Blist, th_t)
        phi_bad = float(th_t[1] + th_t[2] + th_t[3]) + math.radians(60.0)
        if solve_analytic_all(T_true[:3, 3], phi_bad, float(th_t[4])):
            continue
        T_bad = T_true.copy()
        R_pan = rot_z(-th_t[0])
        T_bad[:3, :3] = R_pan @ rot_y(math.radians(60.0)) @ R_pan.T @ T_true[:3, :3]
        targets_4.append((T_bad, th_t.copy(), phi_bad, float(th_t[4]), th_t))

    results = {}
    results["exp1a_reachable_02"] = run_benchmark(
        "exp1a", "Experiment 1A: 150 reachable targets, teleop warm-start (noise=0.2 rad)", targets_1a, methods_all
    )
    results["exp1b_reachable_06"] = run_benchmark(
        "exp1b", "Experiment 1B: 150 reachable targets, larger jump (noise=0.6 rad)", targets_1b, methods_all
    )
    methods_exp2 = [m for m in methods_all if m[0] in {
        "a_naive (w=0.2)", "a_pr (w=0.2)", "a_pr_angle (w=0.2)",
        "b_ns (lam2=0.05)", "b_ch (lam2=0.05)", "c_wdls (w=0.1)", "d_analytic"
    }]
    results["exp2_high_roll"] = run_benchmark(
        "exp2", "Experiment 2: 100 reachable targets near |wrist_roll|=90 deg (noise=0.2 rad)", targets_2, methods_exp2
    )
    results["exp3_unreachable_yaw"] = run_benchmark(
        "exp3", "Experiment 3: 100 poses with unreachable +30 deg world yaw (started at true pose)", targets_3, methods_all
    )
    results["exp4_infeasible_pitch"] = run_benchmark(
        "exp4", "Experiment 4: 100 poses with infeasible pitch (+60 deg, confirmed unreachable)", targets_4, methods_all
    )
    results["exp5_velocity_rollouts"] = velocity_rollout_test()

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON to {OUT_JSON}", flush=True)
    make_plot(results)


if __name__ == "__main__":
    main()
