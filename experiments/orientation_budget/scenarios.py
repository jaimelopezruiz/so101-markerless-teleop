"""Scenarios 1-5 for the orientation speed-budget study (D6.5, D6.3).

Run from the repo root, one scenario per call; each call stops dispatching at
--budget seconds and caches every finished configuration as JSON under
results/<scenario>/, so re-running the same command resumes where it stopped:
    python3 -m experiments.orientation_budget.scenarios --scenario s1 --budget 150
    ... s2, s3, s4 (needs several calls), s5
    python3 -m experiments.orientation_budget.scenarios --scenario s4 --status

s1 orientation steps at a fixed position        s2 combined reach + orientation
s3 perception cadence (as tests/test_velocity.py check (e))
s4 joint-stop sweep: 20-target annulus from PARK, clip vs clip+mask
s5 arming transient from PARK
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.orientation_budget.obsim import (
    Sim, RULES, RULE_BY_NAME, JOINTS, NOMINAL_DT, DT_MAX, NORM_BIND, SAT_TOL, WS_CENTER, WS_RMIN, MAP_RMAX,
    THETALIST_PARK, THETALIST_NEUTRAL, fk, R_from_joints, rot_angle_deg, pitch_roll_deg)
from bridge.bridge import EXT_MIN_FRAC, EXT_BREAK_FRAC, RADIUS_BREAK_FRAC, RobotArm, M, Blist, limits

RES = Path(__file__).resolve().parent / "results"
SEED = 20261211
DS = 3                      # time-series downsampling (ticks)
BIND_NAMES = list(JOINTS) + ["norm"]


# ----------------------------------------------------------------- helpers
def polar_xz(r, ang_deg):
    a = math.radians(ang_deg)
    return WS_CENTER + r * np.array([math.cos(a), math.sin(a)])


def ee(theta):
    return fk(theta)[:3, 3]


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float):
        if not math.isfinite(o):
            return None
        return round(o, 6)
    return o


def settle_time(t, err, thr):
    """First time after which err stays below thr (None if never)."""
    err = np.asarray(err)
    above = np.nonzero(err >= thr)[0]
    if len(above) == 0:
        return float(t[0])
    k = above[-1] + 1
    return float(t[k]) if k < len(t) else None


def bind_hist(codes):
    out = {}
    for c in codes:
        if c >= 0:
            out[BIND_NAMES[c]] = out.get(BIND_NAMES[c], 0) + 1
    return out


def make_sim(theta0, rule_name, mode, mask=False, track_drag=False):
    return Sim(theta0, RULE_BY_NAME[rule_name] if "+post" not in rule_name
               else RULE_BY_NAME[rule_name.split("+post")[0]].with_post_cap(float(rule_name.split("+post")[1])),
               mode, mask=mask, track_drag=track_drag)


def rollout(sim, n_ticks, xz_fn, R_fn=None, dt=NOMINAL_DT):
    """Uniform-dt rollout. Returns per-tick arrays."""
    log = {k: [] for k in ("t", "theta", "qd", "err_m", "ori_err", "s_task", "s_null", "s_acc",
                           "task_bind", "null_bind", "acc_bind", "sec_norm", "ori_norm", "post_norm",
                           "clipped", "drag_m", "sat", "xz")}
    for k in range(n_ticks):
        t = k * dt
        xz = xz_fn(t)
        R_d = None if R_fn is None else R_fn(t)
        sim.step(float(xz[0]), float(xz[1]), dt, R_d=R_d)
        d = sim.diag
        log["t"].append(t + dt)
        log["theta"].append(sim.theta.copy())
        log["qd"].append(sim.qdot_prev.copy())
        log["err_m"].append(d["err_m"])          # error at the start of the tick
        log["ori_err"].append(np.nan if d["ori_err"] is None else d["ori_err"])
        for key in ("s_task", "s_null", "s_acc", "task_bind", "null_bind", "acc_bind", "clipped", "drag_m"):
            log[key].append(d[key])
        log["sec_norm"].append(float(np.linalg.norm(d["qd_sec"])))
        log["ori_norm"].append(0.0 if d["qd_ori"] is None else float(np.linalg.norm(d["qd_ori"])))
        log["post_norm"].append(float(np.linalg.norm(d["qd_post"])))
        log["sat"].append(bool(np.any(d["sat"])))
        log["xz"].append(np.asarray(xz, dtype=float))
    return {k: np.array(v) for k, v in log.items()}


def final_ori_err(sim, R_d):
    """Mode-projected orientation error at the final theta (deg), and full SO(3) angle."""
    s2 = Sim(sim.theta, sim.rule, sim.mode)
    T = fk(sim.theta)
    p = T[:3, 3]
    s2.step(p[0], p[2], NOMINAL_DT, R_d=R_d)
    proj = math.degrees(s2.diag["ori_err"]) if s2.diag["ori_err"] is not None else None
    return proj, rot_angle_deg(T[:3, :3], R_d)


MODE_OF_CASE = {"roll90": "roll", "pitch45": "pitch", "both": "pitch_roll", "none": "none"}


# ----------------------------------------------------------------- s1
# Pitch steps are -45 deg (gripper raised) at both starts: checked reachable with the
# closed-form solver of experiments/ik_orientation (NEUTRAL -> -52 deg, forward -> 0 deg).
# "pitch45unreach" is +45 deg at NEUTRAL (-7 -> +38 deg), which that solver finds
# unreachable at NEUTRAL's position within the URDF limits.
S1_STARTS = {"neutral": (THETALIST_NEUTRAL, -45.0), "forward": (np.radians([0.0, 10.0, 0.0, 35.0, 0.0]), -45.0)}
MODE_OF_CASE_S1 = {"roll90": "roll", "pitch45": "pitch", "both": "pitch_roll", "pitch45unreach": "pitch"}


def s1_tasks():
    keys = [f"{start}|{case}|{rule.name}" for start in S1_STARTS for case in ("roll90", "pitch45", "both")
            for rule in RULES]
    return keys + [f"neutral|pitch45unreach|{rule.name}" for rule in RULES]


def s1_run(key):
    start, case, rule = key.split("|")
    th0, dpitch = S1_STARTS[start]
    if case == "pitch45unreach":
        dpitch = +45.0
    dpitch_c = dpitch if case in ("pitch45", "both", "pitch45unreach") else 0.0
    droll = 90.0 if case in ("roll90", "both") else 0.0
    R_d = R_from_joints(th0, d_pitch_deg=dpitch_c, d_roll_deg=droll)
    p0 = ee(th0)
    sim = make_sim(th0, rule, MODE_OF_CASE_S1[case])
    n = int(12.0 / NOMINAL_DT)
    lg = rollout(sim, n, lambda t: (p0[0], p0[2]), lambda t: R_d)
    pos = np.array([ee(th) for th in lg["theta"]])
    exc = np.linalg.norm(pos - p0, axis=1) * 1e3
    # orientation error after each tick: recompute cheaply from the next tick's start-of-tick error
    ori = np.degrees(np.append(lg["ori_err"][1:], np.nan))
    proj_f, full_f = final_ori_err(sim, R_d)
    ori[-1] = proj_f
    t = lg["t"]
    return {
        "key": key, "start": start, "case": case, "rule": rule, "mode": MODE_OF_CASE_S1[case],
        "d_pitch_deg": dpitch_c, "d_roll_deg": droll,
        "initial_err_deg": float(math.degrees(lg["ori_err"][0])),
        "t_5deg_s": settle_time(t, ori, 5.0), "t_1deg_s": settle_time(t, ori, 1.0),
        "final_err_deg": proj_f, "final_full_so3_err_deg": full_f,
        "pos_exc_max_mm": float(exc.max()), "pos_exc_final_mm": float(exc[-1]),
        "peak_qd_dps": np.degrees(np.abs(lg["qd"]).max(axis=0)),
        "peak_ori_norm_dps": float(np.degrees(lg["ori_norm"].max())),
        "peak_post_norm_dps": float(np.degrees(lg["post_norm"].max())),
        "mean_post_norm_first2s_dps": float(np.degrees(lg["post_norm"][:60].mean())),
        "task_scaled_ticks": int(np.sum(lg["s_task"] < 1)), "null_scaled_ticks": int(np.sum(lg["s_null"] < 1)),
        "acc_scaled_ticks": int(np.sum(lg["s_acc"] < 1)),
        "task_bind": bind_hist(lg["task_bind"]), "null_bind": bind_hist(lg["null_bind"]),
        "acc_bind": bind_hist(lg["acc_bind"]), "clipped_ticks": int(lg["clipped"].sum()),
        "final_pitch_roll_deg": pitch_roll_deg(sim.theta),
        "ts": {"t": t[::DS], "ori_err_deg": ori[::DS], "exc_mm": exc[::DS],
               "s_null": lg["s_null"][::DS], "qd_dps": np.degrees(lg["qd"][::DS])},
    }


# ----------------------------------------------------------------- s2
S2_TARGET = polar_xz(MAP_RMAX - 0.005, -40.0)
S2_RAMP_S = 1.5


def s2_tasks():
    return [f"{case}|{prof}|{rule.name}" for case in ("none", "roll90", "pitch45", "both")
            for prof in ("step", "ramp") for rule in RULES]


def s2_run(key):
    case, prof, rule = key.split("|")
    th0 = THETALIST_NEUTRAL
    p0 = ee(th0)
    xz0 = np.array([p0[0], p0[2]])
    dpitch = 45.0 if case in ("pitch45", "both") else 0.0
    droll = 90.0 if case in ("roll90", "both") else 0.0

    def w(t):
        if prof == "step":
            return 1.0
        return 0.5 * (1.0 - math.cos(math.pi * min(t, S2_RAMP_S) / S2_RAMP_S))

    def xz_fn(t):
        return xz0 + w(t) * (S2_TARGET - xz0)

    R_cache = {}

    def R_fn(t):
        ww = round(w(t), 9)
        if ww not in R_cache:
            R_cache[ww] = R_from_joints(th0, d_pitch_deg=ww * dpitch, d_roll_deg=ww * droll)
        return R_cache[ww]

    mode = MODE_OF_CASE[case]
    sim = make_sim(th0, rule, mode)
    n = int(10.0 / NOMINAL_DT)
    lg = rollout(sim, n, xz_fn, None if mode == "none" else R_fn)
    t = lg["t"]
    pos = np.array([ee(th)[[0, 2]] for th in lg["theta"]])
    trk = np.linalg.norm(pos - lg["xz"], axis=1) * 1e3            # vs the target commanded this tick
    fin = np.linalg.norm(pos - S2_TARGET, axis=1) * 1e3
    out = {"key": key, "case": case, "profile": prof, "rule": rule, "mode": mode,
           "track_rms_mm": float(np.sqrt(np.mean(trk ** 2))), "track_max_mm": float(trk.max()),
           "t_pos_1mm_s": settle_time(t, fin, 1.0), "final_pos_err_mm": float(fin[-1]),
           "task_scaled_ticks": int(np.sum(lg["s_task"] < 1)),
           "task_bind": bind_hist(lg["task_bind"]), "null_bind": bind_hist(lg["null_bind"]),
           "peak_qd_dps": np.degrees(np.abs(lg["qd"]).max(axis=0)),
           "y_dev_max_mm": float(np.max(np.abs([ee(th)[1] for th in lg["theta"]] - sim.ref.T_rest[1])) * 1e3),
           "clipped_ticks": int(lg["clipped"].sum())}
    if mode != "none":
        R_final = R_fn(1e9)
        ori = np.degrees(np.append(lg["ori_err"][1:], np.nan))
        proj_f, full_f = final_ori_err(sim, R_final)
        ori[-1] = proj_f
        sat = lg["s_task"] < 1.0
        rate = np.zeros_like(ori)
        rate[1:] = -(np.diff(ori)) / NOMINAL_DT
        # ori error vs the final target (for the step profile this is the same as the tracked error)
        out.update({
            "t_ori_5deg_s": settle_time(t, ori, 5.0), "t_ori_1deg_s": settle_time(t, ori, 1.0),
            "final_ori_err_deg": proj_f, "final_full_so3_err_deg": full_f,
            "ori_err_at_1s_deg": float(ori[int(1.0 / NOMINAL_DT) - 1]),
            "ori_err_at_2s_deg": float(ori[int(2.0 / NOMINAL_DT) - 1]),
            "sat_ticks": int(sat.sum()),
            "mean_s_null_on_sat": float(lg["s_null"][sat].mean()) if sat.any() else None,
            "frac_sat_ticks_s_null_below_0p05": float(np.mean(lg["s_null"][sat] < 0.05)) if sat.any() else None,
            "mean_ori_rate_on_sat_dps": float(np.nanmean(rate[sat][1:])) if sat.sum() > 1 else None,
            "mean_ori_norm_on_sat_dps": float(np.degrees(lg["ori_norm"][sat].mean())) if sat.any() else None,
        })
        out["ts"] = {"t": t[::DS], "track_mm": trk[::DS], "ori_err_deg": ori[::DS], "s_task": lg["s_task"][::DS],
                     "s_null": lg["s_null"][::DS]}
    else:
        out["ts"] = {"t": t[::DS], "track_mm": trk[::DS], "s_task": lg["s_task"][::DS]}
    return out


# ----------------------------------------------------------------- s3 (cadence)
ARM_LEN = 0.7
S3_SETUPS = {"cam20_f0.25_h12": (20.0, 0.25, 12.0), "cam15_f0.25_h12": (15.0, 0.25, 12.0),
             "cam20_f0.125_h12": (20.0, 0.125, 12.0), "cam20_f0.25_h1.5": (20.0, 0.25, 1.5)}
S3_DROLL, S3_DPITCH = 90.0, -30.0


def s3_tasks():
    return [f"{setup}|{mode}|{rule.name}" for setup in S3_SETUPS for mode in ("none", "roll", "pitch", "pitch_roll")
            for rule in RULES]


def wrist_for(xz):
    """Copied from tests/test_velocity.py: inverse of RobotArm.map_target."""
    d = np.asarray(xz) - WS_CENTER
    r = np.linalg.norm(d)
    u = d / r
    frac = (r - WS_RMIN) / (MAP_RMAX - WS_RMIN)
    ext = np.interp(frac, [0.0, RADIUS_BREAK_FRAC, 1.0], [0.0, EXT_BREAK_FRAC, 1.0])
    length = ARM_LEN * (EXT_MIN_FRAC + ext * (1.0 - EXT_MIN_FRAC))
    return length * u[0], -length * u[1]


def jerk_metrics(t, q, mask):
    """Copied from tests/test_velocity.py."""
    t, q = t[mask], q[mask]
    v = np.diff(q, axis=0) / np.diff(t)[:, None]
    tm = 0.5 * (t[1:] + t[:-1])
    a = np.diff(v, axis=0) / np.diff(tm)[:, None]
    tm2 = 0.5 * (tm[1:] + tm[:-1])
    j = np.diff(a, axis=0) / np.diff(tm2)[:, None]
    moving = np.any(np.abs(np.diff(q, axis=0)) > 0, axis=1)
    return {"jerk_rms": float(np.sqrt(np.mean(j ** 2))), "accel_rms": float(np.sqrt(np.mean(a ** 2))),
            "vel_peak": float(np.abs(v).max()), "hold_frac": float(1.0 - moving.mean())}


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def s3_run(key):
    setup, mode, rule = key.split("|")
    cam_hz, freq, hold = S3_SETUPS[setup]
    clock = _Clock()
    real_pc = time.perf_counter
    time.perf_counter = clock                      # one-euro filter reads time.perf_counter (as test_velocity)
    try:
        rng = np.random.default_rng(SEED + 1)
        seconds = hold + 8.5
        mapper = RobotArm(M, Blist, limits, theta_park=THETALIST_PARK, theta_neutral=THETALIST_NEUTRAL)
        mapper.arm_length = ARM_LEN
        park_xz = mapper.park_xz.copy()
        t0 = clock.t
        r0 = np.linalg.norm(park_xz - WS_CENTER)
        a0 = math.degrees(math.atan2(*(park_xz - WS_CENTER)[::-1]))

        def wgt(t):
            s = t - t0 - hold
            if s <= 0:
                return 0.0
            return 0.5 * (1 - math.cos(2 * math.pi * freq * min(s, 8.0)))

        def xz_at(t):
            w = wgt(t)
            if w == 0.0:
                return park_xz
            return polar_xz(r0 + w * (0.29 - r0), a0 + w * (-15.0 - a0))

        def R_at(t):
            w = wgt(t)
            return R_from_joints(THETALIST_PARK, d_pitch_deg=w * S3_DPITCH, d_roll_deg=w * S3_DROLL)

        n = int(seconds * cam_hz * 1.5) + 10
        frame_t = t0 + np.cumsum(rng.uniform(0.8, 1.2, size=n) / cam_hz)
        sim = make_sim(THETALIST_PARK, rule, mode)
        R_park = fk(THETALIST_PARK)[:3, :3]
        last_id, last_tick = -1, None
        xz, R_d = park_xz, R_park
        ts, qs, tgt, Rt, ori_proj = [], [], [], [], []
        while clock.t - t0 < seconds:
            now = clock.t
            dt = None if last_tick is None else now - last_tick
            last_tick = now
            k = int(np.searchsorted(frame_t, now, side="right")) - 1
            if k >= 0 and k != last_id:
                last_id = k
                wx, wy = wrist_for(xz_at(frame_t[k]))
                xz = mapper.map_target(SimpleNamespace(x=0.0, y=0.0), SimpleNamespace(x=wx, y=wy))
                R_d = R_at(frame_t[k])
            sim.step(float(xz[0]), float(xz[1]), dt, R_d=None if mode == "none" else R_d)
            ts.append(now)
            qs.append(np.degrees(sim.theta))
            tgt.append(xz_at(now))
            if mode != "none":
                # mode-projected error of the commanded pose vs the TRUE operator orientation at this time
                e = sim_proj_err(sim.theta, R_at(now), mode)
                ori_proj.append(e)
            clock.t += NOMINAL_DT + rng.normal(0.0, 2.0e-3)
    finally:
        time.perf_counter = real_pc
    t, q, tgt = np.array(ts), np.array(qs), np.array(tgt)
    mask = (t - t[0]) >= hold + 0.4
    m3 = jerk_metrics(t, q[:, 1:4], mask)
    m5 = jerk_metrics(t, q, mask)
    ee_xz = np.array([ee(np.radians(qq))[[0, 2]] for qq in q[mask]])
    out = {"key": key, "setup": setup, "mode": mode, "rule": rule,
           "jerk_rms_lift_elbow_flex": m3["jerk_rms"], "jerk_rms_all5": m5["jerk_rms"],
           "accel_rms_lift_elbow_flex": m3["accel_rms"], "vel_peak_all5": m5["vel_peak"],
           "hold_frac": m5["hold_frac"],
           "track_rms_mm": float(np.sqrt(np.mean(np.sum((ee_xz - tgt[mask]) ** 2, axis=1))) * 1e3),
           "peak_qd_dps": np.abs(np.diff(q[mask], axis=0) / np.diff(t[mask])[:, None]).max(axis=0)}
    if mode != "none":
        e = np.array(ori_proj)[mask]
        out["ori_rms_deg"] = float(np.sqrt(np.mean(e ** 2)))
        out["ori_max_deg"] = float(e.max())
    return out


def sim_proj_err(theta, R_d, mode):
    from kinematics.core import JacobianBody, MatrixLog3, so3ToVec
    T = fk(theta)
    e_w = so3ToVec(MatrixLog3(T[:3, :3].T @ R_d))
    if mode == "pitch_roll":
        return math.degrees(float(np.linalg.norm(e_w)))
    Jw = JacobianBody(Blist, theta)[0:3, :]
    u = Jw[:, 1] / np.linalg.norm(Jw[:, 1]) if mode == "pitch" else -Jw[:, 4] / np.linalg.norm(Jw[:, 4])
    return math.degrees(abs(float(u @ e_w)))


# ----------------------------------------------------------------- s4 (joint stops)
S4_SETS = {
    "none": ("none", None),
    "roll90": ("roll", dict(d_roll_deg=90.0)),
    "pitch_down90": ("pitch", dict(pitch_abs_deg=90.0)),
    "pitch_up45": ("pitch", dict(pitch_abs_deg=-45.0)),
    "pr_down90_roll90": ("pitch_roll", dict(pitch_abs_deg=90.0, d_roll_deg=90.0)),
}
S4_TARGETS = [(r, a) for r in (WS_RMIN + 0.01, 0.206, 0.25, MAP_RMAX - 0.005) for a in (-80.0, -40.0, 0.0, 40.0, 80.0)]


def s4_tasks():
    return [f"{oset}|{rule.name}|{'mask' if m else 'clip'}" for oset in S4_SETS for rule in RULES for m in (False, True)]


def s4_run(key):
    oset, rule, lim = key.split("|")
    mode, rkw = S4_SETS[oset]
    R_d = None if rkw is None else R_from_joints(THETALIST_PARK, **rkw)
    n = int(10.0 / NOMINAL_DT)
    per = []
    pooled_stop_err, pooled_drag = [], []
    for (r, a) in S4_TARGETS:
        xz = polar_xz(r, a)
        sim = make_sim(THETALIST_PARK, rule, mode, mask=(lim == "mask"), track_drag=True)
        lg = rollout(sim, n, lambda t: xz, None if R_d is None else (lambda t: R_d))
        th_f = sim.theta
        p_f = ee(th_f)
        err_f = float(np.linalg.norm(np.array([p_f[0], p_f[2]]) - xz) ** 2 + (p_f[1] - sim.ref.T_rest[1]) ** 2) ** 0.5 * 1e3
        tail = slice(n - int(2.0 / NOMINAL_DT), n)
        at_lim = np.array([np.any((th <= limits[:, 0] + SAT_TOL) | (th >= limits[:, 1] - SAT_TOL)) for th in lg["theta"][tail]])
        tail_err = np.array([np.linalg.norm(ee(th) - np.array([xz[0], sim.ref.T_rest[1], xz[1]])) for th in lg["theta"][tail]]) * 1e3
        pooled_stop_err += list(tail_err[at_lim])
        pooled_drag += list(lg["drag_m"][lg["clipped"]] * 1e3)
        last1 = np.degrees(np.abs(lg["qd"][-int(1.0 / NOMINAL_DT):])).max()
        ori_f = None
        if R_d is not None:
            ori_f, _ = final_ori_err(sim, R_d)
        joints_at_lim = [JOINTS[j] for j in range(5) if th_f[j] <= limits[j, 0] + SAT_TOL or th_f[j] >= limits[j, 1] - SAT_TOL]
        per.append({"r": r, "ang": a, "final_err_mm": err_f, "final_ori_err_deg": ori_f,
                    "max_qd_last1s_dps": float(last1), "clipped_ticks": int(lg["clipped"].sum()),
                    "mask_ticks": int(lg["sat"].sum()), "joints_at_limit_final": joints_at_lim,
                    "tail_ticks_at_limit": int(at_lim.sum())})
    fe = np.array([p["final_err_mm"] for p in per])
    conv = fe < 1.0
    stuck = np.array([(p["final_err_mm"] >= 1.0) and (p["max_qd_last1s_dps"] < 0.5) for p in per])
    out = {"key": key, "oset": oset, "mode": mode, "rule": rule, "limits": lim,
           "final_err_med_mm": float(np.median(fe)), "final_err_p95_mm": float(np.percentile(fe, 95)),
           "final_err_max_mm": float(fe.max()), "n_converged_1mm": int(conv.sum()), "n_deadlock": int(stuck.sum()),
           "n_unconverged_moving": int((~conv & ~stuck).sum()),
           "n_targets_clipped": int(sum(p["clipped_ticks"] > 0 for p in per)),
           "clipped_ticks_total": int(sum(p["clipped_ticks"] for p in per)),
           "mask_ticks_total": int(sum(p["mask_ticks"] for p in per)),
           "n_targets_at_limit_final": int(sum(len(p["joints_at_limit_final"]) > 0 for p in per)),
           "stop_tail_ticks": len(pooled_stop_err),
           "stop_err_med_mm": float(np.median(pooled_stop_err)) if pooled_stop_err else None,
           "stop_err_p95_mm": float(np.percentile(pooled_stop_err, 95)) if pooled_stop_err else None,
           "stop_err_max_mm": float(np.max(pooled_stop_err)) if pooled_stop_err else None,
           "drag_med_mm": float(np.median(pooled_drag)) if pooled_drag else None,
           "drag_p95_mm": float(np.percentile(pooled_drag, 95)) if pooled_drag else None,
           "drag_max_mm": float(np.max(pooled_drag)) if pooled_drag else None,
           "per_target": per}
    if R_d is not None:
        oe = np.array([p["final_ori_err_deg"] for p in per])
        out.update({"final_ori_med_deg": float(np.median(oe)), "final_ori_p95_deg": float(np.percentile(oe, 95)),
                    "final_ori_max_deg": float(oe.max())})
    return out


# ----------------------------------------------------------------- s5 (arming)
def park_on_target():
    """Copied from tests/test_velocity.py: PARK with pan nudged so the EE sits on the held y."""
    arm = RobotArm(M, Blist, limits, theta_park=THETALIST_PARK, theta_neutral=THETALIST_NEUTRAL)
    th = THETALIST_PARK.copy()
    for _ in range(50):
        y = ee(th)[1] - arm.T_rest[1]
        h = 1e-7
        th2 = th.copy()
        th2[0] += h
        th[0] -= y / ((ee(th2)[1] - ee(th)[1]) / h)
        if abs(y) < 1e-12:
            break
    return th


S5_RULES = [r.name for r in RULES] + [r.with_post_cap(12.0).name for r in RULES if r.kind != "baseline"]


def s5_tasks():
    return [f"{start}|{mode}|{rule}" for start in ("park", "park_on_target") for mode in ("none", "roll", "pitch", "pitch_roll")
            for rule in S5_RULES]


def s5_run(key):
    start, mode, rule = key.split("|")
    th0 = THETALIST_PARK.copy() if start == "park" else park_on_target()
    p0 = ee(th0)
    R0 = fk(th0)[:3, :3]
    arm0 = RobotArm(M, Blist, limits, theta_park=THETALIST_PARK, theta_neutral=THETALIST_NEUTRAL)
    xz = arm0.park_xz if start == "park" else np.array([p0[0], p0[2]])
    sim = make_sim(th0, rule, mode)
    n = int(20.0 / NOMINAL_DT)
    lg = rollout(sim, n, lambda t: xz, None if mode == "none" else (lambda t: R0))
    t = lg["t"]
    pos = np.array([ee(th) for th in lg["theta"]])
    exc = np.linalg.norm(pos - p0, axis=1) * 1e3
    ori_exc = np.array([rot_angle_deg(R0, fk(th)[:3, :3]) for th in lg["theta"][::DS]])
    sec = np.degrees(lg["sec_norm"])
    return {"key": key, "start": start, "mode": mode, "rule": rule,
            "peak_qd_dps": np.degrees(np.abs(lg["qd"]).max(axis=0)),
            "peak_sec_norm_dps": float(sec.max()), "peak_post_norm_dps": float(np.degrees(lg["post_norm"].max())),
            "settle_s": settle_time(t, sec, 0.5),
            "ee_exc_max_mm": float(exc.max()), "ee_exc_final_mm": float(exc[-1]),
            "ori_exc_max_deg": float(ori_exc.max()),
            "posture_dist_final_deg": float(np.degrees(np.linalg.norm(sim.theta - sim.theta_pref))),
            "posture_dist_start_deg": float(np.degrees(np.linalg.norm(th0 - sim.theta_pref))),
            "null_scaled_ticks": int(np.sum(lg["s_null"] < 1)), "null_bind": bind_hist(lg["null_bind"]),
            "clipped_ticks": int(lg["clipped"].sum()),
            "ts": {"t": t[::DS], "sec_dps": sec[::DS], "exc_mm": exc[::DS], "qd_dps": np.degrees(lg["qd"][::DS])}}


# ----------------------------------------------------------------- runner
SCEN = {"s1": (s1_tasks, s1_run), "s2": (s2_tasks, s2_run), "s3": (s3_tasks, s3_run),
        "s4": (s4_tasks, s4_run), "s5": (s5_tasks, s5_run)}


def fname(key):
    return key.replace("|", "__").replace("+", "_") + ".json"


def _work(args):
    scen, key = args
    t0 = time.perf_counter()
    out = SCEN[scen][1](key)
    out["wall_s"] = time.perf_counter() - t0
    (RES / scen / fname(key)).write_text(json.dumps(jsonable(out)), encoding="utf-8")
    return key, out["wall_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=sorted(SCEN))
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignore the cache and rerun every key")
    ap.add_argument("--only", default=None, help="run a single key (debug)")
    a = ap.parse_args()
    (RES / a.scenario).mkdir(parents=True, exist_ok=True)
    tasks = SCEN[a.scenario][0]()
    pending = [k for k in tasks if a.force or not (RES / a.scenario / fname(k)).exists()]
    print(f"{a.scenario}: {len(tasks) - len(pending)}/{len(tasks)} done, {len(pending)} pending", flush=True)
    if a.status:
        return
    if a.only:
        print(_work((a.scenario, a.only)))
        return
    t0 = time.perf_counter()
    done = 0
    with mp.Pool(a.procs) as pool:
        it = pool.imap_unordered(_work, [(a.scenario, k) for k in pending])
        try:
            for key, w in it:
                done += 1
                if time.perf_counter() - t0 > a.budget:
                    print("budget reached; stopping", flush=True)
                    pool.terminate()
                    break
        except Exception:
            pool.terminate()
            raise
    left = len([k for k in tasks if not (RES / a.scenario / fname(k)).exists()])
    print(f"finished {done} in {time.perf_counter() - t0:.1f} s; {left} still pending", flush=True)


if __name__ == "__main__":
    main()
