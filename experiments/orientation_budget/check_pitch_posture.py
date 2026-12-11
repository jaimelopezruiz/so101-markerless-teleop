"""Offline verification of D6.5 pitch-mode posture variants in obsim.py:
  - default:              Na @ k0*(theta_pref - theta) (baseline sim, leaks into pitch)
  - off_in_pitch:         qd_post = 0 in pitch and pitch_roll modes
  - wrist_roll_in_pitch:  qd_post = N1 @ [0, 0, 0, 0, k0*(theta_pref[4] - theta[4])] in pitch;
                          qd_post = 0 in pitch_roll

Checks C10+post12 (with clip+mask) across:
  1. Scenario 1 pitch -45 deg steps (neutral & forward; also with wrist_roll starting at +45 deg).
  2. Scenario 4 joint-stop 20-target sweep (pitch_down90, pitch_up45, pr_down90_roll90).
  3. Scenario 5 arming transient from PARK (pitch & pitch_roll modes).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from experiments.orientation_budget.obsim import (
    RULE_BY_NAME, THETALIST_NEUTRAL, THETALIST_PARK, Sim, fk, R_from_joints, rot_angle_deg,
)
from experiments.orientation_budget.scenarios import S1_STARTS, S4_TARGETS, polar_xz, rollout

OUT = Path(__file__).resolve().parent / "results" / "pitch_posture_check.json"
POLICIES = ("default", "off_in_pitch", "wrist_roll_in_pitch")


def main() -> None:
    rule = RULE_BY_NAME["C10"].with_post_cap(12.0)
    out: dict = {"rule": rule.name, "s1_pitch_steps": [], "s4_jointstops": [], "s5_arming": []}

    print("=== 1. Pitch -45 deg steps (12 s, C10+post12, mask=True) ===")
    for start_name, wr0_deg in (("neutral", 0.0), ("neutral", 45.0), ("forward", 0.0), ("forward", 45.0)):
        th0 = S1_STARTS[start_name][0].copy()
        th0[4] = math.radians(wr0_deg)
        p0 = fk(th0)[:3, 3]
        R_d = R_from_joints(th0, d_pitch_deg=-45.0)
        for pol in POLICIES:
            s = Sim(th0, rule, "pitch", mask=True, posture_policy=pol)
            lg = rollout(s, 360, lambda t: (p0[0], p0[2]), lambda t: R_d)
            e_deg = np.degrees(lg["ori_err"])
            rec = {
                "start": f"{start_name}_wr{wr0_deg:g}",
                "policy": pol,
                "err_12s_deg": round(float(e_deg[-1]), 4),
                "pos_exc_max_mm": round(float(np.max(lg["err_m"]) * 1e3), 3),
                "final_wr_deg": round(float(math.degrees(s.theta[4])), 3),
            }
            out["s1_pitch_steps"].append(rec)
            print(f"  {rec['start']:14s} {pol:20s} | pitch_err@12s={rec['err_12s_deg']:6.3f} deg | "
                  f"pos_exc={rec['pos_exc_max_mm']:5.3f} mm | wr_end={rec['final_wr_deg']:+6.2f} deg")

    print("\n=== 2. Joint stops 20-target sweep (10 s, C10+post12, mask=True) ===")
    s4_sets = (
        ("pitch_down90", "pitch", 90.0, 0.0),
        ("pitch_up45", "pitch", -45.0, 0.0),
        ("pr_down90_roll90", "pitch_roll", 90.0, 90.0),
    )
    for sname, mode, p_abs, dr in s4_sets:
        R_d = R_from_joints(THETALIST_NEUTRAL, pitch_abs_deg=p_abs, d_roll_deg=dr)
        for pol in POLICIES:
            errs = []
            deadlocks = 0
            for (r_m, ang_deg) in S4_TARGETS:
                xz = polar_xz(r_m, ang_deg)
                x, z = float(xz[0]), float(xz[1])
                s = Sim(THETALIST_PARK, rule, mode, mask=True, posture_policy=pol)
                lg = rollout(s, 300, lambda t, x=x, z=z: (x, z), lambda t: R_d)
                e_mm = float(lg["err_m"][-1] * 1e3)
                errs.append(e_mm)
                tail_speed = float(np.max(np.abs(np.degrees(lg["qd"][-30:]))))
                if e_mm >= 1.0 and tail_speed < 0.5:
                    deadlocks += 1
            a = np.array(errs)
            rec = {
                "set": sname,
                "mode": mode,
                "policy": pol,
                "med_mm": round(float(np.median(a)), 3),
                "p95_mm": round(float(np.percentile(a, 95)), 3),
                "max_mm": round(float(np.max(a)), 3),
                "conv_lt_1mm": int(np.sum(a < 1.0)),
                "deadlocks": deadlocks,
            }
            out["s4_jointstops"].append(rec)
            print(f"  {sname:17s} {pol:20s} | med/p95/max={rec['med_mm']:5.2f}/{rec['p95_mm']:5.2f}/{rec['max_mm']:5.2f} mm | "
                  f"conv={rec['conv_lt_1mm']:2d}/20 | deadlocks={deadlocks}")

    print("\n=== 3. Arming transient from PARK (20 s, C10+post12, mask=True) ===")
    p_park = fk(THETALIST_PARK)[:3, 3]
    R_park = fk(THETALIST_PARK)[:3, :3]
    for mode in ("pitch", "pitch_roll"):
        for pol in POLICIES:
            s = Sim(THETALIST_PARK, rule, mode, mask=True, posture_policy=pol)
            lg = rollout(s, 600, lambda t: (p_park[0], p_park[2]), lambda t: R_park)
            ori_exc = max(rot_angle_deg(R_park, fk(th)[:3, :3]) for th in lg["theta"])
            sec_speed = np.degrees(lg["sec_norm"])
            settled_idx = np.where(sec_speed < 0.5)[0]
            # First tick after which speed stays < 0.5
            settle_s = None
            for idx in range(len(sec_speed)):
                if np.all(sec_speed[idx:] < 0.5):
                    settle_s = round(float(idx / 30.0), 2)
                    break
            rec = {
                "mode": mode,
                "policy": pol,
                "peak_sec_dps": round(float(np.max(sec_speed)), 2),
                "end_sec_dps": round(float(sec_speed[-1]), 3),
                "settle_s": settle_s,
                "ee_exc_mm": round(float(np.max(lg["err_m"]) * 1e3), 3),
                "ori_exc_deg": round(float(ori_exc), 3),
                "final_wr_deg": round(float(math.degrees(s.theta[4])), 3),
            }
            out["s5_arming"].append(rec)
            print(f"  {mode:10s} {pol:20s} | peak_sec={rec['peak_sec_dps']:5.2f} end={rec['end_sec_dps']:5.3f} deg/s | "
                  f"settle={str(rec['settle_s']):>5s}s | ee={rec['ee_exc_mm']:5.3f}mm | ori_exc={rec['ori_exc_deg']:5.3f}deg | wr={rec['final_wr_deg']:+5.2f}deg")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
