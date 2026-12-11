"""Analyse logged_run.py outputs: per-run metrics and a comparison table across runs. numpy only.

    python -m experiments.servo_lag.analyse_logged_run                       # every run in outputs/servo_lag
    python -m experiments.servo_lag.analyse_logged_run outputs/servo_lag/20261212-101500_scripted_P16_M10.json
    python -m experiments.servo_lag.analyse_logged_run outputs/servo_lag --out outputs/servo_lag/analysis

Window analysed: scripted runs, every law segment except "settle" (ramps excluded); teleop runs,
ticks with the gate armed. Joints: the five arm joints (gripper ignored).

Metrics, per run and joint:
  lead       cmd - pos (computed action minus the Present_Position lerobot read for the clamp):
             max |lead| and p95 |lead|.
  clamp      ticks where sent != computed on any joint (|diff| > 1e-4 deg, lerobot's own warning
             threshold), as a count and a % of window ticks; per joint the max |computed - sent|
             (how far the recorded action would differ from the executed one, D7.1).
  lag        pure delay d minimising var(pos(t_pos) - cmd(t - d)) over the ticks where the
             commanded speed is >= LAG_VMIN deg/s (offset free, the C3 estimator of
             rai_following_error.py), d in [0, LAG_DMAX] s; only for joints whose command moves
             more than LAG_MIN_RANGE deg. at_bound=True means the minimum sits on LAG_DMAX.
  coast      scripted: at each reversal segment start t_rev (the target switches back while the
             joint is moving), the joint's direction s = sign(pos(t_rev) - pos(t_rev - 0.1 s));
             coast_pos = max over [t_rev, t_rev + COAST_WIN] of s (pos - pos(t_rev)), with the time
             of that maximum; coast_cmd is the same for the command (what the law's own
             acceleration limit adds). Same definition as clamp_sim.py's coast_after_reversal_deg.
             teleop: the same, at every tick where the commanded velocity changes sign after
             at least COAST_VMIN deg/s over the previous 0.1 s.
  top speed  max positive and max negative present-position speed (central difference over
             +-2 ticks on t_pos), an empirical lower bound on the loaded no-load speed v_nl for that
             direction and pose range; with the commanded speed at the same tick.
  peaks      max |current| (mA), max temperature (C), min / max supply voltage (V) over the whole run.
  pacing     measured dt p50 / p95 / max, ticks above dt_max, work time p50 on plain ticks vs aux
             ticks (the throttled voltage/temperature reads), ticks whose work exceeded DT.
  check      clamped ticks whose |sent - pos| differs from max_relative_target by > 1e-3 deg
             (should be 0 when pos is the clamp read).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
PITCH = ["shoulder_lift", "elbow_flex", "wrist_flex"]
SHORT = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow", "wrist_flex": "wflex",
         "wrist_roll": "roll"}
CLAMP_EPS = 1e-4
LAG_VMIN = 5.0
LAG_DMAX = 1.0
LAG_STEP = 0.005
LAG_MIN_RANGE = 5.0
COAST_WIN = 2.0
COAST_VMIN = 20.0
STR_COLS = ("phase", "pos_src")


def load_run(json_path: str):
    with open(json_path) as fh:
        h = json.load(fh)
    csv_path = os.path.join(os.path.dirname(json_path), h["csv"])
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = {}
    for name in (rows[0].keys() if rows else h.get("columns", [])):
        if name in STR_COLS:
            cols[name] = np.array([r[name] for r in rows], dtype=object)
        else:
            cols[name] = np.array([float(r[name]) if r[name] != "" else np.nan for r in rows], float)
    return h, cols


def _window(h, c):
    ph = c["phase"]
    if h.get("mode") == "scripted":
        return np.array([p not in ("settle",) and not str(p).startswith("ramp") for p in ph])
    return (ph == "teleop") & (c["armed"] == 1)


def _speed(t, y, k=2):
    v = np.full_like(y, np.nan)
    if len(y) > 2 * k:
        dt = t[2 * k:] - t[:-2 * k]
        ok = dt > 0
        v[k:-k][ok] = (y[2 * k:] - y[:-2 * k])[ok] / dt[ok]
    return v


def _q(a, p):
    a = a[np.isfinite(a)]
    return float(np.percentile(a, p)) if len(a) else None


def lag_estimate(t, cmd, t_pos, pos, vcmd):
    rng = np.nanmax(cmd) - np.nanmin(cmd) if np.any(np.isfinite(cmd)) else 0.0
    mv = np.isfinite(vcmd) & (np.abs(vcmd) >= LAG_VMIN) & np.isfinite(pos) & np.isfinite(t_pos)
    if rng < LAG_MIN_RANGE or mv.sum() < 10:
        return None
    ds = np.arange(0.0, LAG_DMAX + 1e-9, LAG_STEP)
    cost = [float(np.var(pos[mv] - np.interp(t_pos[mv] - d, t, cmd))) for d in ds]
    i = int(np.argmin(cost))
    return {"delay_s": float(ds[i]), "resid_sd_deg": float(np.sqrt(cost[i])), "n": int(mv.sum()),
            "at_bound": bool(i == len(ds) - 1)}


def coast_at(t, y, t_pos, pos, t_rev):
    i = int(np.searchsorted(t, t_rev))
    if i >= len(t):
        return None
    p_rev = float(np.interp(t_rev, t_pos, pos))
    p_before = float(np.interp(t_rev - 0.1, t_pos, pos))
    v = (p_rev - p_before) / 0.1
    if abs(v) < LAG_VMIN:
        return {"v_at_rev_dps": v, "coast_pos_deg": None, "t_turn_s": None, "coast_cmd_deg": None}
    s = np.sign(v)
    w = (t_pos >= t_rev) & (t_pos <= t_rev + COAST_WIN)
    wc = (t >= t_rev) & (t <= t_rev + COAST_WIN)
    if not w.any() or not wc.any():
        return None
    ex = s * (pos[w] - p_rev)
    k = int(np.nanargmax(ex))
    c_rev = float(np.interp(t_rev, t, y))
    return {"v_at_rev_dps": float(v), "coast_pos_deg": float(max(0.0, ex[k])),
            "t_turn_s": float(t_pos[w][k] - t_rev),
            "coast_cmd_deg": float(max(0.0, np.nanmax(s * (y[wc] - c_rev))))}


def analyse_run(h, c) -> dict:
    win = _window(h, c)
    M = float(h["max_relative_target"])
    t, tp = c["t"], c["t_pos"]
    out = {"stem": h["stem"], "mode": h.get("mode"), "P": h.get("p_gain"), "M": M,
           "control_law": h.get("control_law"), "status": h.get("status"), "exit_path": h.get("exit_path"),
           "abort_reason": h.get("abort_reason"), "n_rows": int(len(t)), "n_window": int(win.sum()),
           "git_head": (h.get("git") or {}).get("head"), "started_local": h.get("started_local"), "joints": {}}
    if win.sum() == 0:
        return out
    diff_all = np.stack([np.abs(c[f"sent_{j}"] - c[f"cmd_{j}"]) for j in ARM_JOINTS + ["gripper"]], 1)
    clamped = np.nanmax(diff_all, 1) > CLAMP_EPS
    out["clamp_ticks"] = int(clamped[win].sum())
    out["clamp_pct"] = float(100.0 * clamped[win].mean())
    out["clamp_ticks_outside_window"] = int(clamped[~win].sum())
    # consistency of the clamp read
    bad = 0
    for j in ARM_JOINTS:
        cj = (np.abs(c[f"sent_{j}"] - c[f"cmd_{j}"]) > CLAMP_EPS) & (c["pos_src"] == "clamp_read")
        bad += int(np.sum(np.abs(np.abs(c[f"sent_{j}"][cj] - c[f"pos_{j}"][cj]) - M) > 1e-3))
    out["clamp_read_inconsistent"] = bad
    rev_t = {}
    if h.get("mode") == "scripted":
        for seg in h.get("reversal_segments") or []:
            k = np.where(c["phase"] == seg)[0]
            if len(k):
                rev_t[seg] = float(t[k[0]])
    for j in ARM_JOINTS:
        cmd, pos, sent = c[f"cmd_{j}"], c[f"pos_{j}"], c[f"sent_{j}"]
        lead = (cmd - pos)[win]
        vc = c[f"qd_cmd_{j}"]
        if not np.any(np.isfinite(vc[win])):
            vc = _speed(t, cmd)
        vp = _speed(tp, pos)
        jw = {"lead_max_deg": float(np.nanmax(np.abs(lead))), "lead_p95_deg": _q(np.abs(lead), 95),
              "clamp_ticks": int(np.sum(np.abs(sent - cmd)[win] > CLAMP_EPS)),
              "cmd_minus_sent_max_deg": float(np.nanmax(np.abs(cmd - sent)[win])),
              "lag": lag_estimate(t[win], cmd[win], tp[win], pos[win], vc[win])}
        vpw = vp[win]
        if np.any(np.isfinite(vpw)):
            ip, ineg = int(np.nanargmax(vpw)), int(np.nanargmin(vpw))
            jw["top_speed_pos_dps"] = float(vpw[ip])
            jw["top_speed_neg_dps"] = float(vpw[ineg])
            jw["cmd_speed_at_top_pos_dps"] = float(vc[win][ip]) if np.isfinite(vc[win][ip]) else None
            jw["cmd_speed_at_top_neg_dps"] = float(vc[win][ineg]) if np.isfinite(vc[win][ineg]) else None
        coasts = []
        tw, cw, tpw, pw = t[win], cmd[win], tp[win], pos[win]          # coast never reads ramp ticks
        if h.get("mode") == "scripted":
            for seg, tr in rev_t.items():
                r = coast_at(tw, cw, tpw, pw, tr)
                if r is not None:
                    r["event"] = seg
                    coasts.append(r)
        else:
            vv = vc.copy()
            idx = np.where(win[1:] & win[:-1] & (np.sign(vv[1:]) * np.sign(vv[:-1]) < 0))[0] + 1
            for i in idx:
                pre = (t > t[i] - 0.1) & (t < t[i]) & win
                if pre.sum() and np.nanmax(np.abs(vv[pre])) >= COAST_VMIN:
                    r = coast_at(tw, cw, tpw, pw, float(t[i]))
                    if r is not None and r["coast_pos_deg"] is not None:
                        r["event"] = f"t={t[i]:.2f}"
                        coasts.append(r)
        jw["coast"] = coasts
        cp = [x["coast_pos_deg"] for x in coasts if x.get("coast_pos_deg") is not None]
        jw["coast_pos_max_deg"] = float(max(cp)) if cp else None
        jw["coast_pos_median_deg"] = float(np.median(cp)) if cp else None
        jw["coast_n"] = len(cp)
        cur = c.get(f"cur_mA_{j}")
        jw["peak_current_mA"] = float(np.nanmax(np.abs(cur))) if cur is not None else None
        tmp = c.get(f"temp_{j}")
        jw["max_temp_c"] = float(np.nanmax(tmp)) if tmp is not None and np.any(np.isfinite(tmp)) else None
        out["joints"][j] = jw
    vcols = [c[f"volt_V_{j}"] for j in ARM_JOINTS + ["gripper"]]
    vv = np.concatenate(vcols)
    out["volt_min_V"] = float(np.nanmin(vv)) if np.any(np.isfinite(vv)) else None
    out["volt_max_V"] = float(np.nanmax(vv)) if np.any(np.isfinite(vv)) else None
    tt = np.concatenate([c[f"temp_{j}"] for j in ARM_JOINTS + ["gripper"]])
    out["temp_max_c"] = float(np.nanmax(tt)) if np.any(np.isfinite(tt)) else None
    # pacing
    dt = c["dt"][win]
    dt = dt[np.isfinite(dt)]
    DT = float(h.get("DT", 1 / 30))
    dt_max = float((h.get("velocity_law") or {}).get("dt_max_s", 2 * DT))
    if len(dt):
        aux = c["aux"][win] == 1
        wk = c["work_ms"][win]
        out["pacing"] = {"rate_hz": float(1.0 / np.median(dt)), "dt_ms_p50": _q(dt * 1e3, 50),
                         "dt_ms_p95": _q(dt * 1e3, 95), "dt_ms_max": float(dt.max() * 1e3),
                         "ticks_dt_over_dt_max": int(np.sum(dt > dt_max)),
                         "work_ms_p50_plain": _q(wk[~aux], 50), "work_ms_p50_aux": _q(wk[aux], 50),
                         "work_ms_max": _q(wk, 100), "ticks_work_over_DT": int(np.sum(wk > DT * 1e3)),
                         "skipped_law_ticks": int(np.nansum(c["vel_skipped"][win]))}
    return out


def _f(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def comparison_table(results) -> str:
    hdr = ("| run | mode | P | M | status | clamp % | max lead lift/elbow/wflex | p95 lead lift/elbow/wflex | "
           "lag ms lift/elbow/wflex | coast lift/elbow/wflex | top speed + / - lift | top speed + / - elbow | "
           "peak mA lift/elbow/wflex | max C | min V | Hz | dt>dt_max |")
    lines = [hdr, "|" + "---|" * 17]
    for r in results:
        J = r.get("joints") or {}

        def g(j, k, nd=1, scale=1.0):
            v = (J.get(j) or {}).get(k)
            return "-" if v is None else f"{v * scale:.{nd}f}"

        def lag(j):
            L = (J.get(j) or {}).get("lag")
            return "-" if not L else f"{L['delay_s'] * 1e3:.0f}" + ("*" if L["at_bound"] else "")
        pc = r.get("pacing") or {}
        lines.append(
            f"| {r['stem']} | {r['mode']} | {r['P']} | {r['M']:g} | {r['exit_path']} | {_f(r.get('clamp_pct'))} | "
            + "/".join(g(j, "lead_max_deg") for j in PITCH) + " | "
            + "/".join(g(j, "lead_p95_deg") for j in PITCH) + " | "
            + "/".join(lag(j) for j in PITCH) + " | "
            + "/".join(g(j, "coast_pos_max_deg") for j in PITCH) + " | "
            + f"{g('shoulder_lift', 'top_speed_pos_dps', 0)} / {g('shoulder_lift', 'top_speed_neg_dps', 0)} | "
            + f"{g('elbow_flex', 'top_speed_pos_dps', 0)} / {g('elbow_flex', 'top_speed_neg_dps', 0)} | "
            + "/".join(g(j, "peak_current_mA", 0) for j in PITCH) + " | "
            + f"{_f(r.get('temp_max_c'), 0)} | {_f(r.get('volt_min_V'), 1)} | {_f(pc.get('rate_hz'))} | "
            + f"{pc.get('ticks_dt_over_dt_max', '-')} |")
    return "\n".join(lines)


def run_detail(r) -> str:
    L = [f"### {r['stem']}", "",
         f"mode {r['mode']}, P={r['P']}, M={r['M']:g}, law {r.get('control_law')}, status {r['status']} "
         f"({r['exit_path']}{', ' + r['abort_reason'] if r.get('abort_reason') else ''}), "
         f"{r['n_window']} window ticks of {r['n_rows']}, git {str(r.get('git_head'))[:10]}", ""]
    if not r.get("joints"):
        return "\n".join(L + ["(no window ticks)", ""])
    L.append(f"clamped ticks: {r['clamp_ticks']} ({_f(r['clamp_pct'])} %), outside the window: "
             f"{r['clamp_ticks_outside_window']}; clamp-read inconsistencies: {r['clamp_read_inconsistent']}")
    pc = r.get("pacing") or {}
    if pc:
        L.append(f"pacing: {pc['rate_hz']:.1f} Hz, dt p50 {_f(pc['dt_ms_p50'])} p95 {_f(pc['dt_ms_p95'])} max "
                 f"{_f(pc['dt_ms_max'])} ms, dt > dt_max {pc['ticks_dt_over_dt_max']}, skipped law ticks "
                 f"{pc['skipped_law_ticks']}, work p50 plain {_f(pc['work_ms_p50_plain'])} ms / aux "
                 f"{_f(pc['work_ms_p50_aux'])} ms, max {_f(pc['work_ms_max'])} ms, work > DT {pc['ticks_work_over_DT']}")
    L.append(f"supply {_f(r.get('volt_min_V'))} to {_f(r.get('volt_max_V'))} V, max temperature {_f(r.get('temp_max_c'), 0)} C")
    L += ["", "| joint | max lead | p95 lead | clamp ticks | max cmd-sent | lag s (resid sd) | top + / - deg/s "
          "(cmd at top) | coast pos / cmd deg (t_turn s) per event | peak mA | max C |", "|" + "---|" * 10]
    for j in ARM_JOINTS:
        x = r["joints"][j]
        lag = x["lag"]
        lag_s = "-" if not lag else f"{lag['delay_s']:.3f}{'*' if lag['at_bound'] else ''} ({lag['resid_sd_deg']:.1f})"
        co = "; ".join(
            f"{e['event']}: {_f(e['coast_pos_deg'])} / {_f(e['coast_cmd_deg'])} ({_f(e['t_turn_s'], 2)})"
            for e in x["coast"] if e.get("coast_pos_deg") is not None) or "-"
        if len(x["coast"]) > 4:
            co = f"n={x['coast_n']}, median {_f(x['coast_pos_median_deg'])}, max {_f(x['coast_pos_max_deg'])}"
        L.append(f"| {j} | {_f(x['lead_max_deg'])} | {_f(x['lead_p95_deg'])} | {x['clamp_ticks']} | "
                 f"{_f(x['cmd_minus_sent_max_deg'])} | {lag_s} | {_f(x.get('top_speed_pos_dps'), 0)} / "
                 f"{_f(x.get('top_speed_neg_dps'), 0)} ({_f(x.get('cmd_speed_at_top_pos_dps'), 0)} / "
                 f"{_f(x.get('cmd_speed_at_top_neg_dps'), 0)}) | {co} | {_f(x['peak_current_mA'], 0)} | "
                 f"{_f(x['max_temp_c'], 0)} |")
    return "\n".join(L + [""])


def find_runs(paths) -> list:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "*.json")))
        else:
            out.append(p)
    runs = []
    for f in out:
        try:
            with open(f) as fh:
                h = json.load(fh)
        except Exception:
            continue
        if h.get("kind") == "logged_run" and os.path.exists(os.path.join(os.path.dirname(f), h.get("csv", ""))):
            runs.append(f)
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[os.path.join("outputs", "servo_lag")])
    ap.add_argument("--out", default=None, help="folder for results.md / summary.csv / analysis.json "
                    "(default <first folder>/analysis)")
    a = ap.parse_args(argv)
    files = find_runs(a.paths)
    if not files:
        print(f"no logged runs found in {a.paths}")
        return 1
    results = []
    for f in files:
        h, c = load_run(f)
        results.append(analyse_run(h, c))
    results.sort(key=lambda r: (r["mode"] or "", r["P"] or 0, r["M"], r.get("started_local") or ""))
    base = a.paths[0] if os.path.isdir(a.paths[0]) else os.path.dirname(a.paths[0])
    out = a.out or os.path.join(base, "analysis")
    os.makedirs(out, exist_ok=True)
    table = comparison_table(results)
    md = ["# Servo lag logged runs", "",
          "Lead = computed action minus the Present_Position lerobot read for the clamp. Lag marked * sits "
          "on the search bound. Coast = largest further travel after the reversal (scripted: target "
          "reversal; teleop: command turn). Top speed = present-position speed, an empirical lower bound on "
          "v_nl under load.", "", table, ""] + [run_detail(r) for r in results]
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(out, "analysis.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    keys = ["stem", "mode", "P", "M", "status", "exit_path", "n_window", "clamp_ticks", "clamp_pct"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        jk = ["lead_max_deg", "lead_p95_deg", "cmd_minus_sent_max_deg", "lag_s", "coast_pos_max_deg",
              "top_speed_pos_dps", "top_speed_neg_dps", "peak_current_mA", "max_temp_c"]
        w.writerow(keys + [f"{SHORT[j]}_{k}" for j in ARM_JOINTS for k in jk]
                   + ["volt_min_V", "rate_hz", "ticks_dt_over_dt_max"])
        for r in results:
            row = [r.get(k) for k in keys]
            for j in ARM_JOINTS:
                x = (r.get("joints") or {}).get(j) or {}
                for k in jk:
                    row.append((x.get("lag") or {}).get("delay_s") if k == "lag_s" else x.get(k))
            pc = r.get("pacing") or {}
            row += [r.get("volt_min_V"), pc.get("rate_hz"), pc.get("ticks_dt_over_dt_max")]
            w.writerow(["" if v is None else v for v in row])
    print(table)
    print(f"\n-> {out}/results.md, summary.csv, analysis.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
