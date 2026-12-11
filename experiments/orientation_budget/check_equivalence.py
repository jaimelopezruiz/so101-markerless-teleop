"""Equivalence checks for obsim.Sim (run from the repo root):
    python3 -m experiments.orientation_budget.check_equivalence

1. Sim(rule=base12, mode=none, mask=False) vs bridge.RobotArm.velocity_step over a
   seeded trajectory: irregular dt (None, U[20, 50] ms, a 250 ms stall, exact
   dt_max, 1/30 s), targets jumping across the mapped annulus including ones that
   drive joints into the clip. Compares theta_prev and qdot_prev every tick
   (bit-identical expected) and the diag scales.
2. The b2 secondary step (mode pitch_roll, k0 = 0, no limiter binding) against
   Experiment 5's b_ch formula in experiments/ik_orientation/compare_orientation_ik.py,
   qd = J1+ v_des + N1 (J2+ w_des), re-typed here, at 200 random configurations.
"""
import json
import math
from pathlib import Path

import numpy as np

from bridge.bridge import RobotArm, M, Blist, limits, THETALIST_PARK, THETALIST_NEUTRAL, DLS_LAMBDA
from kinematics.core import FKinBody, JacobianBody, MatrixLog3, so3ToVec
from experiments.orientation_budget.obsim import (Sim, RULES, NOMINAL_DT, DT_MAX, WS_CENTER, WS_RMIN,
                                                  MAP_RMAX, dls_pinv, KP_ORI, LAM2)

OUT = Path(__file__).resolve().parent / "results" / "equivalence.json"
SEED = 20261211


def polar_xz(r, ang_deg):
    a = math.radians(ang_deg)
    return WS_CENTER + r * np.array([math.cos(a), math.sin(a)])


def check_bridge():
    rng = np.random.default_rng(SEED)
    rule = RULES[0]
    assert rule.kind == "baseline"
    arm = RobotArm(M, Blist, limits, theta_park=THETALIST_PARK, theta_neutral=THETALIST_NEUTRAL)
    sim = Sim(THETALIST_PARK, rule, "none")
    kw = dict(dt_max=DT_MAX, kp=sim.kp, k0=sim.k0, v_max=sim.v_max, null_cap=sim.null_cap,
              accel_ramp_s=sim.accel_ramp_s, lam=DLS_LAMBDA)
    dts = ([None] + list(rng.uniform(0.020, 0.050, 60)) + [0.250] + list(rng.uniform(0.020, 0.050, 200))
           + [DT_MAX, DT_MAX * 1.0001] + [NOMINAL_DT] * 600)
    targets_pool = [polar_xz(r, a) for r in (WS_RMIN + 0.01, 0.206, 0.25, MAP_RMAX - 0.005)
                    for a in (-80.0, -40.0, 0.0, 40.0, 80.0)]
    xz = arm.park_xz.copy()
    n_ticks, n_clipped, n_skipped = 0, 0, 0
    max_dth, max_dqd = 0.0, 0.0
    identical = True
    scale_mismatch = 0
    for k, dt in enumerate(dts):
        if k % 45 == 0 and k > 0:
            xz = targets_pool[int(rng.integers(len(targets_pool)))]
        arm.velocity_step(float(xz[0]), float(xz[1]), dt, **kw)
        sim.step(float(xz[0]), float(xz[1]), dt)
        n_ticks += 1
        identical &= bool(np.array_equal(arm.theta_prev, sim.theta) and np.array_equal(arm.qdot_prev, sim.qdot_prev))
        max_dth = max(max_dth, float(np.max(np.abs(arm.theta_prev - sim.theta))))
        max_dqd = max(max_dqd, float(np.max(np.abs(arm.qdot_prev - sim.qdot_prev))))
        if arm.vel_diag.get("skipped"):
            n_skipped += 1
            assert sim.diag.get("skipped")
            continue
        n_clipped += int(arm.vel_diag["clipped"])
        for key_a, key_s in (("s_task", "s_task"), ("s_null", "s_null"), ("s_acc", "s_acc")):
            if arm.vel_diag[key_a] != sim.diag[key_s]:
                scale_mismatch += 1
        assert arm.vel_diag["clipped"] == sim.diag["clipped"]
    res = {"ticks": n_ticks, "skipped_ticks": n_skipped, "clipped_ticks": n_clipped,
           "bit_identical_every_tick": identical, "max_abs_theta_diff_rad": max_dth,
           "max_abs_qdot_diff_rad_s": max_dqd, "scale_mismatches": scale_mismatch}
    print("1. Sim(base12, none) vs RobotArm.velocity_step:", json.dumps(res))
    assert identical and max_dth <= 1e-12 and scale_mismatch == 0
    return res


def check_b2_formula():
    rng = np.random.default_rng(SEED + 1)
    margin = np.radians(10.0)
    lo, hi = limits[:, 0] + margin, limits[:, 1] - margin
    worst = 0.0
    for _ in range(200):
        th = rng.uniform(lo, hi)
        th_t = rng.uniform(lo, hi)
        T_d = FKinBody(M, Blist, th_t)
        T = FKinBody(M, Blist, th)
        # reference: Experiment 5 b_ch, re-typed
        Jb = JacobianBody(Blist, th)
        J1, J2 = Jb[3:6, :], Jb[0:3, :]
        J1p = dls_pinv(J1, DLS_LAMBDA)
        N1 = np.eye(5) - J1p @ J1
        e_v = T[:3, :3].T @ (T_d[:3, 3] - T[:3, 3])
        e_w = so3ToVec(MatrixLog3(T[:3, :3].T @ T_d[:3, :3]))
        qd_ref = J1p @ (10.0 * e_v) + N1 @ (dls_pinv(J2, LAM2) @ (KP_ORI * e_w))
        # Sim: k0 = 0, limiters out of the way (huge caps, accel ramp tiny), no clip pressure
        sim = Sim(th, RULES[2], "pitch_roll", k0=0.0, v_max_dps=(1e9,) * 5, accel_ramp_s=1e-9)
        sim.ref.T_rest = sim.ref.T_rest.copy()
        sim.ref.T_rest[1] = T_d[1, 3]          # Sim holds y at T_rest[1]; match the target's y
        sim.ori_cap = 1e12
        sim.step(T_d[0, 3], T_d[2, 3], NOMINAL_DT, R_d=T_d[:3, :3])
        qd_sim = sim.diag["qd_task"] + sim.diag["qd_sec"]
        worst = max(worst, float(np.max(np.abs(qd_sim - qd_ref))))
    res = {"configs": 200, "max_abs_qd_diff_rad_s": worst}
    print("2. b2 secondary vs Experiment 5 b_ch formula:", json.dumps(res))
    assert worst < 1e-9
    return res


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = {"bridge_equivalence": check_bridge(), "b2_vs_exp5_bch": check_b2_formula()}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved {OUT}")
