"""Side checks quoted in docs/research/orientation-budget-sim.md sections 3.1 and 3.5
(run from the repo root): python3 -m experiments.orientation_budget.check_residuals
1. Scenario 1 pitch / pitch_roll steps under A45 with k0 = 3 (bridge default) and k0 = 0,
   30 s: orientation error at 12 s and 30 s.
2. pitch45unreach (+45 deg at NEUTRAL) under A30 with k0 = 3 and 0: final error, elbow
   angle, smallest singular value of [J1; u_pitch^T Jw].
3. Smallest singular value of [J1; u_pitch^T Jw] at PARK."""
import json
import math
from pathlib import Path

import numpy as np

from kinematics.core import JacobianBody
from experiments.orientation_budget.obsim import (Sim, RULE_BY_NAME, VEL_K0, Blist, THETALIST_NEUTRAL,
                                                  THETALIST_PARK, fk, R_from_joints)
from experiments.orientation_budget.scenarios import rollout, S1_STARTS

OUT = Path(__file__).resolve().parent / "results" / "residual_checks.json"


def sv_pitch_task(th):
    Jb = JacobianBody(Blist, th)
    u = Jb[0:3, 1] / np.linalg.norm(Jb[0:3, 1])
    return np.linalg.svd(np.vstack([Jb[3:6], u @ Jb[0:3]]), compute_uv=False)


out = {"k0_residuals": [], "pitch45unreach": [], "sv_pitch_task_at_park": sv_pitch_task(THETALIST_PARK).tolist()}
for start in ("neutral", "forward"):
    th0 = S1_STARTS[start][0]
    p0 = fk(th0)[:3, 3]
    for mode, dp, dr in (("pitch", -45.0, 0.0), ("pitch_roll", -45.0, 90.0)):
        R_d = R_from_joints(th0, d_pitch_deg=dp, d_roll_deg=dr)
        for k0 in (VEL_K0, 0.0):
            s = Sim(th0, RULE_BY_NAME["A45"], mode, k0=k0)
            lg = rollout(s, 900, lambda t: (p0[0], p0[2]), lambda t: R_d)
            e = np.degrees(lg["ori_err"])
            out["k0_residuals"].append({"start": start, "mode": mode, "k0": k0, "err_12s_deg": float(e[360]),
                                        "err_30s_deg": float(e[-1])})
p0 = fk(THETALIST_NEUTRAL)[:3, 3]
R_d = R_from_joints(THETALIST_NEUTRAL, d_pitch_deg=45.0)
for k0 in (VEL_K0, 0.0):
    s = Sim(THETALIST_NEUTRAL, RULE_BY_NAME["A30"], "pitch", k0=k0)
    lg = rollout(s, 360, lambda t: (p0[0], p0[2]), lambda t: R_d)
    out["pitch45unreach"].append({"k0": k0, "final_err_deg": float(math.degrees(lg["ori_err"][-1])),
                                  "theta_deg": np.degrees(s.theta).tolist(),
                                  "sv_pitch_task": sv_pitch_task(s.theta).tolist()})
for r in out["k0_residuals"]:
    print(r)
for r in out["pitch45unreach"]:
    print(r)
print("sv at PARK", out["sv_pitch_task_at_park"])
OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
