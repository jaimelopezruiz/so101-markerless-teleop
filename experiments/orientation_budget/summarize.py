"""Markdown tables from the cached scenario JSON (run from the repo root):
    python3 -m experiments.orientation_budget.summarize [s1 s2 s3 s4 s5]
Prints to stdout; the research doc embeds these tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.orientation_budget.obsim import RULES, JOINTS

RES = Path(__file__).resolve().parent / "results"
RN = [r.name for r in RULES]
SHORT = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow", "wrist_flex": "wflex",
         "wrist_roll": "wroll", "norm": "norm"}


def load(scen):
    return {d["key"]: d for d in (json.loads(p.read_text()) for p in sorted((RES / scen).glob("*.json")))}


def f(v, nd=1):
    if v is None:
        return "never" if nd == "t" else "n/a"
    if nd == "t":
        return f"{v:.2f}"
    return f"{v:.{nd}f}"


def hist(h):
    if not h:
        return "-"
    return ", ".join(f"{SHORT[k]} {v}" for k, v in sorted(h.items(), key=lambda kv: -kv[1]))


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def s1():
    D = load("s1")
    parts = []
    for start in ("neutral", "forward"):
        for case in ("roll90", "pitch45", "both") + (("pitch45unreach",) if start == "neutral" else ()):
            rows = []
            for r in RN:
                d = D[f"{start}|{case}|{r}"]
                pk = d["peak_qd_dps"]
                rows.append([r, f(d["t_5deg_s"], "t"), f(d["t_1deg_s"], "t"), f(d["final_err_deg"], 2),
                             f(d["pos_exc_max_mm"], 2), " / ".join(f"{v:.0f}" for v in pk),
                             f(d["peak_post_norm_dps"], 1), hist(d["null_bind"]), hist(d["task_bind"]), hist(d["acc_bind"])])
            d0 = D[f"{start}|{case}|{RN[0]}"]
            parts.append(f"**{start}, {case}** (mode {d0['mode']}, d_pitch {d0['d_pitch_deg']:+.0f} deg, "
                         f"d_roll {d0['d_roll_deg']:+.0f} deg, initial error {d0['initial_err_deg']:.1f} deg)\n\n" +
                         table(["rule", "t 5 deg (s)", "t 1 deg (s)", "err at 12 s (deg)", "pos exc max (mm)",
                                "peak qd pan/lift/elbow/wflex/wroll (deg/s)", "peak posture (deg/s)",
                                "secondary scale set by (ticks)", "task scale set by", "accel scale set by"], rows))
    return "\n\n".join(parts)


def s2():
    D = load("s2")
    parts = []
    for prof in ("step", "ramp"):
        for case in ("none", "roll90", "pitch45", "both"):
            rows = []
            for r in RN:
                d = D[f"{case}|{prof}|{r}"]
                row = [r, f(d["track_rms_mm"], 1), f(d["track_max_mm"], 1), f(d["t_pos_1mm_s"], "t"),
                       f(d["final_pos_err_mm"], 2), d["task_scaled_ticks"], hist(d["task_bind"])]
                if case != "none":
                    row += [f(d["t_ori_5deg_s"], "t"), f(d["t_ori_1deg_s"], "t"), f(d["ori_err_at_1s_deg"], 1),
                            f(d["final_ori_err_deg"], 2), d["sat_ticks"],
                            f(d["mean_s_null_on_sat"], 2), f(d["frac_sat_ticks_s_null_below_0p05"], 2),
                            f(d["mean_ori_norm_on_sat_dps"], 1), hist(d["null_bind"])]
                rows.append(row)
            hdr = ["rule", "pos track RMS (mm)", "pos track max (mm)", "t pos 1 mm (s)", "pos err 10 s (mm)",
                   "task-scaled ticks", "task scale set by"]
            if case != "none":
                hdr += ["t ori 5 deg (s)", "t ori 1 deg (s)", "ori err at 1 s (deg)", "ori err 10 s (deg)",
                        "task-saturated ticks", "mean s_sec on those", "share s_sec < 0.05", "mean orientation-term speed on those (deg/s)",
                        "secondary scale set by"]
            parts.append(f"**{prof}, {case}**\n\n" + table(hdr, rows))
    return "\n\n".join(parts)


def s3():
    D = load("s3")
    parts = []
    for setup in ("cam20_f0.25_h12", "cam15_f0.25_h12", "cam20_f0.125_h12", "cam20_f0.25_h1.5"):
        rows = []
        for mode in ("none", "roll", "pitch", "pitch_roll"):
            for r in RN:
                d = D[f"{setup}|{mode}|{r}"]
                rows.append([mode, r, f(d["jerk_rms_lift_elbow_flex"], 0), f(d["jerk_rms_all5"], 0),
                             f(100 * d["hold_frac"], 1), f(d["track_rms_mm"], 1),
                             f(d.get("ori_rms_deg"), 1) if mode != "none" else "-",
                             f(d.get("ori_max_deg"), 1) if mode != "none" else "-",
                             " / ".join(f"{v:.0f}" for v in d["peak_qd_dps"])])
        parts.append(f"**{setup}**\n\n" + table(["mode", "rule", "jerk RMS lift/elbow/wflex (deg/s^3)",
                                                 "jerk RMS all 5", "hold ticks (%)", "EE-to-target RMS (mm)",
                                                 "ori RMS (deg)", "ori max (deg)", "peak qd per joint (deg/s)"], rows))
    return "\n\n".join(parts)


def s4():
    D = load("s4")
    parts = []
    for oset in ("none", "roll90", "pitch_down90", "pitch_up45", "pr_down90_roll90"):
        rows = []
        for r in RN:
            for lim in ("clip", "mask"):
                d = D[f"{oset}|{r}|{lim}"]
                row = [r, lim, f"{f(d['final_err_med_mm'], 2)} / {f(d['final_err_p95_mm'], 2)} / {f(d['final_err_max_mm'], 2)}",
                       d["n_converged_1mm"], d["n_deadlock"], d["n_unconverged_moving"],
                       f"{f(d['stop_err_med_mm'], 2)} / {f(d['stop_err_p95_mm'], 2)} / {f(d['stop_err_max_mm'], 2)}",
                       d["stop_tail_ticks"],
                       f"{f(d['drag_med_mm'], 2)} / {f(d['drag_p95_mm'], 2)} / {f(d['drag_max_mm'], 2)}",
                       d["n_targets_clipped"], d["mask_ticks_total"]]
                if oset != "none":
                    row.append(f"{f(d['final_ori_med_deg'], 1)} / {f(d['final_ori_p95_deg'], 1)} / {f(d['final_ori_max_deg'], 1)}")
                rows.append(row)
        hdr = ["rule", "limits", "final pos err med/p95/max (mm)", "conv < 1 mm", "deadlock", "moving, unconverged",
               "pos err on at-limit ticks, last 2 s, med/p95/max (mm)", "at-limit ticks (last 2 s)",
               "per-tick clip drag med/p95/max (mm)", "targets clipped", "mask ticks"]
        if oset != "none":
            hdr.append("final ori err med/p95/max (deg)")
        parts.append(f"**{oset}**\n\n" + table(hdr, rows))
    return "\n\n".join(parts)


def s5():
    D = load("s5")
    from experiments.orientation_budget.scenarios import S5_RULES
    parts = []
    for start in ("park", "park_on_target"):
        rows = []
        for mode in ("none", "roll", "pitch", "pitch_roll"):
            for r in S5_RULES:
                d = D[f"{start}|{mode}|{r}"]
                rows.append([mode, r, " / ".join(f"{v:.0f}" for v in d["peak_qd_dps"]), f(d["peak_sec_norm_dps"], 1),
                             f(d["settle_s"], "t"), f(d["ee_exc_max_mm"], 3), f(d["ori_exc_max_deg"], 2),
                             f(d["posture_dist_final_deg"], 1), hist(d["null_bind"])])
        d0 = D[f"{start}|none|{S5_RULES[0]}"]
        parts.append(f"**{start}** (posture distance at start {d0['posture_dist_start_deg']:.1f} deg)\n\n" +
                     table(["mode", "rule", "peak qd pan/lift/elbow/wflex/wroll (deg/s)", "peak secondary (deg/s)",
                            "settle, secondary < 0.5 deg/s (s)", "EE excursion max (mm)", "ori excursion max (deg)",
                            "posture dist at 20 s (deg)", "secondary scale set by (ticks)"], rows))
    return "\n\n".join(parts)


FUN = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(FUN)):
        print(f"\n## {s}\n")
        print(FUN[s]())
