"""Servo following error from the RAI offset-compliance logs (offline, numpy only).

Reads the per-trial CSV/JSON written by experiments/rai_offset_compliance/run_trial.py
(gitignored, local: outputs/rai_offset/session1 and outputs/rai_offset/smoke) and
estimates, per position-loop gain P (8, 16, 32 on the three pitch joints):

  A. static loop gain: Present_Load (0.1 % duty) against the position error
     cmd - pos in windows where the command is constant (pre_hold, hold, post).
     One point per trial-window (window means), OLS per (P, joint).
  B. hysteresis at the start pose (d00 trials): error in the pre_hold (arrived by
     the timed ramp) vs the post window (arrived by the retreat, moving the other way).
  C. free-air moving windows (approach and retreat with s_cmd <= approach_dist -
     clear_m, |v_cmd| >= vmin): mean error by direction, and two fits per
     trial-joint:
        C1  e = a + tau1 * v                            (apparent lag, s)
        C2  e = a + b * s_cmd + c * sign(v) + tau2 * v  (lag after a pose trend
                                                          and a Coulomb term)
     plus C3, a pure delay d that minimises var(pos(t) - cmd(t - d)).
  D. free-air moving windows, split by direction: measured joint speed against
     Present_Load (duty). The slope is an effective no-load speed (deg/s per 100 %
     duty). Speeds here are under about 12 deg/s, so friction and gravity dominate
     and the fit is poorly conditioned; read it as a rough bound, not a model value.

Only the logged plan phase is used. The timed synchronised ramps that move the arm
to the start pose are NOT logged by run_trial.py (rows are appended only inside the
plan loop), so they cannot be analysed here.

Timing caveat: run_trial.py computes the command at time t, sends it, then reads
position, current, load and temperature, and logs the row at t_log > t (a few ms
later, loop mean about 217 Hz). The logged command is therefore stamped a few ms late,
which biases the lag and delay estimates in C low by that amount.

Three runs are used in docs/research/servo-tracking-lag.md (2026-12-08):
  session1 only (P=8 and P=32, 40 trials, one fixed protocol):
    --dirs outputs/rai_offset/session1 --json experiments/servo_lag/rai_following_error_session1.json
  matched smoke triplet (P=8, 16, 32, one 0 mm trial each, same plan, 11:29-11:38 UTC):
    --dirs outputs/rai_offset/smoke --glob "g-*_d00_t00.json"
    --json experiments/servo_lag/rai_following_error_smoke_d00.json
  pooled (all 54 ok trials; use for the static gain A only, the moving stats mix protocols):
    --dirs outputs/rai_offset/session1 outputs/rai_offset/smoke
    --json experiments/servo_lag/rai_following_error.json --fig docs/media/tests/servo_lag_static_gain.png

    python3 experiments/servo_lag/rai_following_error.py \
        --dirs outputs/rai_offset/session1 outputs/rai_offset/smoke \
        --json experiments/servo_lag/rai_following_error.json \
        --fig docs/media/tests/servo_lag_static_gain.png
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

PITCH = ["shoulder_lift", "elbow_flex", "wrist_flex"]


def load(csv_path):
    with open(csv_path) as fh:
        r = csv.DictReader(fh)
        cols = {k: [] for k in r.fieldnames}
        for row in r:
            for k, v in row.items():
                cols[k].append(v)
    return {k: (np.array(v) if k == "phase" else np.array(v, float)) for k, v in cols.items()}


def deriv(t, y, h):
    """Central difference over +-h seconds on the irregular log grid."""
    return (np.interp(t + h, t, y) - np.interp(t - h, t, y)) / (2 * h)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum(res ** 2)) / ss if ss > 0 else float("nan")
    return beta, r2


def trials(dirs, pattern="g-*.json"):
    out = []
    for d in dirs:
        for j in sorted(glob.glob(os.path.join(d, pattern))):
            m = json.load(open(j))
            if m.get("status") != "ok":
                continue
            out.append((os.path.relpath(j[:-5]), m, load(j[:-5] + ".csv")))
    return out


def summarise(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["outputs/rai_offset/session1"])
    ap.add_argument("--glob", default="g-*.json", help="trial metadata pattern inside each dir")
    ap.add_argument("--clear-m", type=float, default=0.015, help="free-air margin before nominal contact")
    ap.add_argument("--vmin", type=float, default=1.0, help="deg/s, min |v_cmd| for moving samples")
    ap.add_argument("--h", type=float, default=0.02, help="s, half-width of the derivative stencil")
    ap.add_argument("--json", default="experiments/servo_lag/rai_following_error.json")
    ap.add_argument("--fig", default=None)
    a = ap.parse_args(argv)

    T = trials(a.dirs, a.glob)
    print(f"{len(T)} trials with status ok")
    static_pts = {}          # (P, joint) -> list of (err, load, window, stem)
    hyst = {}                # (P, joint) -> list of (e_pre, e_post, stem)
    moving = {}              # (P, joint) -> list of dicts
    duty = {}                # (P, joint, sign) -> list of (v_meas, load) arrays
    for stem, m, c in T:
        P = int(m["gain"]["P"])
        ph = m["plan"]["phases"]
        t = c["t"]
        s = c["s_cmd_m"]
        L = float(m["plan"]["approach_dist_m"])
        frac = m["config"].get("analysis_window_frac", 0.5)
        wins = {"pre_hold": (ph["pre_hold"][1] - frac * (ph["pre_hold"][1] - ph["pre_hold"][0]), ph["pre_hold"][1]),
                "hold": (ph["hold"][1] - frac * (ph["hold"][1] - ph["hold"][0]), ph["hold"][1]),
                "post": (ph["post"][0] + 0.1, t[-1] + 1e-9)}
        for j in PITCH:
            e = c[f"cmd_{j}"] - c[f"pos_{j}"]
            load_j = c[f"load_{j}"]
            for wn, (w0, w1) in wins.items():
                k = (t >= w0) & (t < w1)
                if k.sum() >= 3:
                    static_pts.setdefault((P, j), []).append((float(e[k].mean()), float(load_j[k].mean()), wn, stem))
            if m["delta_mm"] == 0:
                kp = (t >= wins["pre_hold"][0]) & (t < wins["pre_hold"][1])
                kq = (t >= wins["post"][0])
                if kp.sum() >= 3 and kq.sum() >= 3:
                    hyst.setdefault((P, j), []).append((float(e[kp].mean()), float(e[kq].mean()), stem))
            v = deriv(t, c[f"cmd_{j}"], a.h)
            vm = deriv(t, c[f"pos_{j}"], a.h)
            free = np.isin(c["phase"], ["approach", "retreat"]) & (s <= L - a.clear_m) & (np.abs(v) >= a.vmin)
            if free.sum() < 30:
                continue
            ee, vv, ss = e[free], v[free], s[free]
            b1, r1 = ols(np.column_stack([np.ones_like(vv), vv]), ee)
            b2, r2 = ols(np.column_stack([np.ones_like(vv), ss, np.sign(vv), vv]), ee)
            # C3 pure delay over the free windows, offset free (variance criterion)
            cmd = c[f"cmd_{j}"]
            pos = c[f"pos_{j}"]
            ds = np.arange(0.0, 0.5001, 0.005)
            cost = [np.var(pos[free] - np.interp(t[free] - d, t, cmd)) for d in ds]
            d_best = float(ds[int(np.argmin(cost))])
            for sg in (1, -1):
                kk = np.sign(vv) == sg
                duty.setdefault((P, j, sg), []).append((vm[free][kk], load_j[free][kk]))
            up = vv > 0
            moving.setdefault((P, j), []).append({
                "stem": stem, "n": int(free.sum()), "vmax": float(np.abs(vv).max()),
                "v_mean_pos": float(vv[up].mean()) if up.any() else None,
                "v_mean_neg": float(vv[~up].mean()) if (~up).any() else None,
                "e_mean_vpos": float(ee[up].mean()) if up.any() else None,
                "e_mean_vneg": float(ee[~up].mean()) if (~up).any() else None,
                "e_absmax": float(np.abs(ee).max()),
                "vm_over_v": float(np.sum(vm[free] * vv) / np.sum(vv * vv)),
                "tau1_s": float(b1[1]), "r2_1": r1, "tau2_s": float(b2[3]), "coulomb_deg": float(b2[2]),
                "r2_2": r2, "delay_s": d_best})

    res = {"inputs": a.dirs, "params": vars(a), "n_trials": len(T), "stems": [x[0] for x in T],
           "static_gain": {}, "hysteresis": {}, "moving": {}, "speed_vs_duty": {}}
    print("\nA. static loop gain: Present_Load (0.1 % duty) = k * (pos - cmd) + b, per trial-window means")
    print(f"{'P':>3} {'joint':14s} {'n':>3} {'k (0.1%/deg)':>12} {'k/P':>6} {'b':>7} {'R2':>5}  err range (deg)")
    for (P, j), pts in sorted(static_pts.items()):
        e = np.array([p[0] for p in pts])
        ld = np.array([p[1] for p in pts])
        beta, r2 = ols(np.column_stack([-e, np.ones_like(e)]), ld)
        res["static_gain"][f"P{P}_{j}"] = {"n": len(pts), "k_per_deg": float(beta[0]), "k_over_P": float(beta[0] / P),
                                          "intercept": float(beta[1]), "r2": r2,
                                          "err_min": float(e.min()), "err_max": float(e.max())}
        print(f"{P:>3} {j:14s} {len(pts):>3} {beta[0]:12.2f} {beta[0] / P:6.3f} {beta[1]:7.1f} {r2:5.2f}  {e.min():6.2f} .. {e.max():6.2f}")

    print("\nB. start-pose error (cmd - pos, deg), d00 trials: pre_hold (after ramp) vs post (after retreat)")
    for (P, j), hs in sorted(hyst.items()):
        pre = np.array([h[0] for h in hs]); post = np.array([h[1] for h in hs])
        res["hysteresis"][f"P{P}_{j}"] = {"n": len(hs), "pre_mean": float(pre.mean()), "post_mean": float(post.mean()),
                                         "post_minus_pre_mean": float((post - pre).mean()),
                                         "stems": [h[2] for h in hs]}
        print(f"P={P:>2} {j:14s} n={len(hs)} pre {pre.mean():6.2f}  post {post.mean():6.2f}  post-pre {(post - pre).mean():6.2f}")

    print("\nC. free-air moving windows (|v_cmd| >= vmin, >= clear_m before contact). Medians over trials.")
    print(f"{'P':>3} {'joint':14s} {'n':>3} {'|v|max':>6} {'e|v+':>6} {'e|v-':>6} {'|e|max':>6} {'vm/v':>5} "
          f"{'tau1':>6} {'tau2':>6} {'coul':>6} {'R2_2':>5} {'delay':>6}")
    for (P, j), rows in sorted(moving.items()):
        agg = {k: summarise([r[k] for r in rows if r[k] is not None])
               for k in ("vmax", "e_mean_vpos", "e_mean_vneg", "e_absmax", "vm_over_v", "tau1_s", "tau2_s",
                         "coulomb_deg", "r2_2", "delay_s")}
        res["moving"][f"P{P}_{j}"] = {"per_trial": rows, "summary": agg}
        g = lambda k: agg[k].get("median", float("nan"))
        print(f"{P:>3} {j:14s} {len(rows):>3} {g('vmax'):6.1f} {g('e_mean_vpos'):6.2f} {g('e_mean_vneg'):6.2f} "
              f"{g('e_absmax'):6.2f} {g('vm_over_v'):5.2f} {g('tau1_s'):6.3f} {g('tau2_s'):6.3f} {g('coulomb_deg'):6.2f} "
              f"{g('r2_2'):5.2f} {g('delay_s'):6.3f}")

    print("\nD. measured speed vs Present_Load in the free moving windows, by command direction")
    print("   (Present_Load sign is opposite to the drive direction, so a negative slope is physical)")
    print(f"{'P':>3} {'joint':14s} {'dir':>3} {'n':>5} {'slope*1000 (deg/s)':>18} {'icpt':>6} {'R2':>5} {'|v| mean':>8}")
    for (P, j, sg), lst in sorted(duty.items()):
        vm_ = np.concatenate([x[0] for x in lst]); ld_ = np.concatenate([x[1] for x in lst])
        if len(vm_) < 20:
            continue
        beta, r2 = ols(np.column_stack([ld_, np.ones_like(ld_)]), vm_)
        res["speed_vs_duty"][f"P{P}_{j}_{'pos' if sg > 0 else 'neg'}"] = {
            "n": int(len(vm_)), "slope_deg_s_per_full_duty": float(beta[0] * 1000), "intercept": float(beta[1]),
            "r2": r2, "v_mean_abs": float(np.abs(vm_).mean()), "load_min": float(ld_.min()), "load_max": float(ld_.max())}
        print(f"{P:>3} {j:14s} {'+' if sg > 0 else '-':>3} {len(vm_):5d} {beta[0] * 1000:18.0f} {beta[1]:6.2f} {r2:5.2f} "
              f"{np.abs(vm_).mean():8.2f}")

    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    with open(a.json, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nwrote {a.json}")

    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {8: "#257de0", 16: "#f47230", 32: "#00b894"}
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
        for ax, j in zip(axes, PITCH):
            for P in (8, 16, 32):
                pts = static_pts.get((P, j), [])
                if not pts:
                    continue
                e = np.array([p[0] for p in pts]); ld = np.array([p[1] for p in pts])
                ax.scatter(-e, ld, s=22, color=colors[P], edgecolor="white", linewidth=0.8,
                           label=f"P={P} (n={len(pts)})", zorder=3)
                k = res["static_gain"][f"P{P}_{j}"]
                xx = np.linspace(min(-e.min(), -e.max(), 0), max(-e.max(), -e.min(), 0), 10)
                ax.plot(xx, k["k_per_deg"] * xx + k["intercept"], color=colors[P], linewidth=2, zorder=2)
            ax.set_title(j, fontsize=10, color="#191919")
            ax.set_xlabel("pos - cmd (deg)", color="#666666")
            ax.grid(color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("Present_Load (0.1 % duty)", color="#666666")
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle("Static loop gain from the RAI logs: duty vs position error, window means "
                     "(pre_hold, hold, post)", fontsize=10, color="#191919")
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.fig) or ".", exist_ok=True)
        fig.savefig(a.fig, dpi=140)
        print(f"wrote {a.fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
