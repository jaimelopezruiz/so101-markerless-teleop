"""Illustrative single-joint simulation: velocity-law command vs a P-loop servo, with and
without lerobot's max_relative_target clamp and the candidate fixes. Offline, numpy only.

ILLUSTRATIVE, NOT A VALIDATED MODEL. The servo is modelled as the measured static law
plus a first-order DC-motor speed law:
    duty  = clip(k * (goal - pos), -max_duty, max_duty)    0.1 % units
    speed = v_nl * (|duty| - duty_g) / 1000 * sign(duty)    deg/s, zero while |duty| <= duty_g
so that, unsaturated, speed = (goal - pos - e_g) / tau with tau = 1000 / (k * v_nl) and
e_g = duty_g / k.
  k = 3.05 * P per deg is MEASURED on Jaime's arm (rai_following_error.py, section A,
    R2 >= 0.99); BAM's oscilloscope constant gives 2.90 * P per deg (Rhoban/bam,
    bam/feetech/actuator.py, error_gain 0.166 per rad per unit kp).
  max_duty = 970 (BAM: max_pwm 0.97, "determined with oscilloscope").
  v_nl is an EFFECTIVE no-load speed at the 5.2-5.3 V supply. It is NOT pinned by the
    data: estimators on the slow RAI moves give about 110 to 150 deg/s (speed vs duty,
    wrist_flex, section D) up to several hundred deg/s (1/P scaling of the apparent lag,
    section C); the datasheet line scaled to 5.25 V gives about 220 (UNVERIFIED). The
    grid brackets it with 120, 180 and 250 deg/s.
  duty_g is a load duty the motor must overcome before it moves. It is applied in BOTH
    directions (friction-like dead band), which is right for lifting against gravity and
    pessimistic for lowering (gravity assists). The RAI logs show 100 to 300 (0.1 %) on
    shoulder_lift and 25 to 225 on elbow_flex in the test pose (pose dependent).
Not modelled: inertia, backlash, Stribeck friction, the D term (lerobot writes D=32), the
firmware's internal target rate limit (BAM: about 299 deg/s) and its acceleration limit
(Acceleration=254, about 2200 deg/s^2 per the Waveshare unit), bus latency.

Command: one joint, an operator step of `move_deg` at t=0 (optionally back to 0 at t_rev),
followed by a joint-space stand-in for the T3 law (kp=10 1/s as VEL_KP, speed cap v_cmd,
acceleration ramp 0.12 s as VEL_ACCEL_RAMP_S), ticked at 30 Hz. The servo is integrated at
900 Hz with the goal held between ticks. Present position is read once per tick, just
before the goal is sent (as SOFollower.send_action does when max_relative_target is set);
'lead' is the RECORDED action (q_int) minus that present reading, the same quantity
lerobot's clamp warning reports as original goal minus present.

Analytic checks printed with every case:
  e_ramp   = e_g + v_cmd * tau                   steady lead on a long ramp, no clamp
  v_clamp  = v_nl * (min(k*M, max_duty) - duty_g) / 1000
             the fastest the joint can move while lerobot's clamp is active: the clamp
             caps goal - present at M, so it caps the duty at k*M
  v_sat    = v_nl * (max_duty - duty_g) / 1000    the motor's own ceiling
If v_cmd > v_clamp the lead grows for as long as the command keeps ramping.

    python3 experiments/servo_lag/clamp_sim.py --json experiments/servo_lag/clamp_sim.json \
        --fig docs/media/tests/servo_lag_clamp_sim.png

Fix log 2026-12-08: (1) 'lead' was q_int minus the position at the END of the tick, which
understated the lead by about v*dt (2 deg at 60 deg/s); it now uses the present reading
taken before the send, as lerobot does. (2) the docstring claimed v_nl 180-280 deg/s from
the lag estimates; that ignored the transport delay in the lag, see above. (3) max duty
1000 -> 970 (BAM). (4) added M, the reversal test and the analytic ceilings.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

K_PER_P = 3.05          # measured: Present_Load (0.1 %) per deg of error, per unit P
MAX_DUTY = 970.0        # BAM max_pwm 0.97


def analytic(P, v_nl, duty_g, v_cmd, M):
    k = K_PER_P * P
    tau = 1000.0 / (k * v_nl)
    return {"tau_s": tau, "e_g_deg": duty_g / k, "e_ramp_deg": duty_g / k + v_cmd * tau,
            "v_clamp_dps": v_nl * max(0.0, min(k * M, MAX_DUTY) - duty_g) / 1000.0,
            "v_sat_dps": v_nl * max(0.0, MAX_DUTY - duty_g) / 1000.0}


def simulate(strategy, *, P=16, v_nl=180.0, duty_g=250.0, v_cmd=60.0, move_deg=60.0, M=10.0, L=None,
             fps=30.0, t_end=4.0, kp=10.0, ramp_s=0.12, t_rev=None):
    """Strategies:
      'none'        goal = q_int (no clamp at all; lerobot's default max_relative_target=None)
      'clamp'       lerobot max_relative_target M against the present position (today, M=10)
      'lead_limit'  q_int itself held within L (default M) of the present reading, velocity state
                    set to the realised rate (as the joint-limit clip does); then the same clamp.
                    Recorded == sent whenever L <= M.
      'feedforward' goal = q_int + tau_hat * qdot (tau_hat = the model's exact tau), then the clamp
      'gravity_ff'  goal = q_int + e_g (static load offset known exactly), then the clamp
    t_rev: if set, the operator target returns to 0 at t_rev (reversal test)."""
    L = M if L is None else L
    k = K_PER_P * P
    dt = 1.0 / fps
    t = np.arange(0.0, t_end, dt)
    sub = 30
    h = dt / sub
    tau = 1000.0 / (k * v_nl)
    eg = duty_g / k
    a_max = v_cmd / ramp_s
    pos = q_int = qd = 0.0
    rows, n_clamped = [], 0
    for ti in t:
        target = 0.0 if (t_rev is not None and ti >= t_rev) else move_deg
        present = pos
        qd_cmd = float(np.clip(kp * (target - q_int), -v_cmd, v_cmd))
        qd = float(np.clip(qd_cmd, qd - a_max * dt, qd + a_max * dt))
        q_new = q_int + qd * dt
        if strategy == "lead_limit":
            q_cl = float(np.clip(q_new, present - L, present + L))
            if q_cl != q_new:
                qd = (q_cl - q_int) / dt
            q_new = q_cl
        q_int = q_new
        goal = q_int
        if strategy == "feedforward":
            goal = q_int + tau * qd
        elif strategy == "gravity_ff":
            goal = q_int + eg
        if strategy != "none":
            g2 = float(np.clip(goal, present - M, present + M))
            n_clamped += abs(g2 - goal) > 1e-6
            goal = g2
        for _ in range(sub):
            duty = float(np.clip(k * (goal - pos), -MAX_DUTY, MAX_DUTY))
            drive = duty - duty_g if duty > duty_g else (duty + duty_g if duty < -duty_g else 0.0)
            pos += v_nl * drive / 1000.0 * h
        rows.append((ti, q_int, goal, present, pos))
    r = np.array(rows)
    lead = r[:, 1] - r[:, 3]
    out = {"strategy": strategy, "P": P, "v_nl": v_nl, "duty_g": duty_g, "v_cmd": v_cmd, "M": M, "L": L,
           "max_lead_deg": float(np.abs(lead).max()),
           "max_sent_minus_recorded_deg": float(np.abs(r[:, 2] - r[:, 1]).max()),
           "ticks_clamped": int(n_clamped), "final_pos_deg": float(r[-1, 4])}
    out.update(analytic(P, v_nl, duty_g, v_cmd, M))
    if t_rev is None:
        settle = r[-1, 4]
        within = np.where(np.abs(settle - r[:, 4]) <= 1.0)[0]
        reach_cmd = np.where(np.abs(move_deg - r[:, 1]) <= 1.0)[0]
        out["t_cmd_within_1deg_s"] = float(t[reach_cmd[0]]) if len(reach_cmd) else float("nan")
        out["t_pos_within_1deg_of_final_s"] = float(t[within[0]]) if len(within) else float("nan")
    else:
        i_rev = int(np.searchsorted(t, t_rev))
        i_peak = i_rev + int(np.argmax(r[i_rev:, 4]))
        out["pos_at_reversal_deg"] = float(r[i_rev, 4])
        out["peak_pos_deg"] = float(r[i_peak, 4])
        out["coast_after_reversal_deg"] = float(r[i_peak, 4] - r[i_rev, 4])
        out["t_to_turn_s"] = float(t[i_peak] - t_rev)
    return out, r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="experiments/servo_lag/clamp_sim.json")
    ap.add_argument("--fig", default=None)
    a = ap.parse_args(argv)
    out = {"step": [], "reversal": []}
    grid = list(itertools.product((16, 24, 32), (120.0, 180.0, 250.0), (0.0, 150.0, 250.0), (50.0, 70.0),
                                  (10.0, 20.0)))
    strategies = ("none", "clamp", "lead_limit", "feedforward", "gravity_ff")
    for P, v_nl, dg, vc, M in grid:
        for s in strategies:
            if s == "none" and M != 10.0:
                continue
            res, _ = simulate(s, P=P, v_nl=v_nl, duty_g=dg, v_cmd=vc, M=M)
            out["step"].append(res)
            res2, _ = simulate(s, P=P, v_nl=v_nl, duty_g=dg, v_cmd=vc, M=M, t_rev=0.8)
            out["reversal"].append(res2)
    # condensed print: the cases the brief discusses
    print("60 deg step, cap v_cmd. lead = recorded action - present (deg); t_pos = time to within 1 deg of final")
    hdr = (f"{'strategy':11s} {'P':>3} {'v_nl':>4} {'dg':>4} {'vcmd':>4} {'M':>3} {'tau':>5} {'e_ramp':>6} "
           f"{'v_clamp':>7} {'maxlead':>7} {'sent-rec':>8} {'clamped':>7} {'t_pos':>5} | {'coast':>5} {'t_turn':>6}")
    print(hdr)
    idx = {(d["strategy"], d["P"], d["v_nl"], d["duty_g"], d["v_cmd"], d["M"]): (d, rv)
           for d, rv in zip(out["step"], out["reversal"])}
    for P, v_nl, dg, vc, M, s in itertools.product((16, 32), (120.0, 180.0, 250.0), (150.0, 250.0), (70.0,),
                                                   (10.0, 20.0), strategies):
        key = (s, P, v_nl, dg, vc, M)
        if key not in idx:
            continue
        d, rv = idx[key]
        print(f"{s:11s} {P:>3} {v_nl:4.0f} {dg:4.0f} {vc:4.0f} {M:3.0f} {d['tau_s']:5.3f} {d['e_ramp_deg']:6.2f} "
              f"{d['v_clamp_dps']:7.1f} {d['max_lead_deg']:7.2f} {d['max_sent_minus_recorded_deg']:8.2f} "
              f"{d['ticks_clamped']:7d} {d['t_pos_within_1deg_of_final_s']:5.2f} | "
              f"{rv['coast_after_reversal_deg']:5.1f} {rv['t_to_turn_s']:6.3f}")
    with open(a.json, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {a.json} ({len(out['step'])} step cases, {len(out['reversal'])} reversal cases)")
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"none": "#257de0", "clamp": "#f47230", "lead_limit": "#00b894", "feedforward": "#6a4ce2"}
        labels = {"none": "no clamp (lerobot default None)", "clamp": "max_relative_target=10 (today)",
                  "lead_limit": "lead limit 10 + clamp", "feedforward": "velocity feedforward + clamp"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for ax, P in zip(axes, (16, 32)):
            _, r = simulate("none", P=P, v_nl=180.0, duty_g=250.0, v_cmd=70.0)
            ax.plot(r[:, 0], r[:, 1], color="#666666", linewidth=2, linestyle="--",
                    label="integrated command, no clamp")
            for s in ("none", "clamp", "lead_limit", "feedforward"):
                _, r = simulate(s, P=P, v_nl=180.0, duty_g=250.0, v_cmd=70.0, M=10.0)
                ax.plot(r[:, 0], r[:, 4], color=colors[s], linewidth=2, label="servo, " + labels[s])
            ax.set_title(f"P={P}, v_nl=180 deg/s, duty_g=250, cap 70 deg/s", fontsize=10, color="#191919")
            ax.set_xlabel("time (s)", color="#666666")
            ax.set_xlim(0, 2.5)
            ax.grid(color="#e6e6e6", linewidth=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("joint position (deg)", color="#666666")
        axes[0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.suptitle("Simulated 60 deg step lifting against gravity. ILLUSTRATIVE MODEL, not measured data",
                     fontsize=10, color="#191919")
        fig.tight_layout()
        fig.savefig(a.fig, dpi=140)
        print(f"wrote {a.fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
