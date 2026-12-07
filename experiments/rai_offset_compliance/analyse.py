"""Per-trial metrics, per-(gain, delta) aggregates, plots and a markdown table.

    python -m experiments.rai_offset_compliance.analyse outputs/rai_offset/session1

Needs numpy and matplotlib only. Writes <dir>/analysis/{trial_metrics.csv, summary.csv,
results.md, current_vs_delta.png, error_vs_delta.png}.

Metrics (hold window = last `analysis_window_frac` of the hold phase, pre window = the
same fraction of the pre-hold at the start pose):
  err_norm_deg    norm over the 3 pitch joints of the mean (command - measured), in deg
  ee_shortfall_mm mean (commanded progress - measured EE progress) along the push direction,
                  FK of the measured joints, i.e. how far the commanded reference sits beyond
                  where the end effector actually is (about delta when the wall is rigid)
  ee_stop_mm      measured EE progress minus the nominal contact distance (>0 = pushed past
                  the touch pose, <0 = short of it)
  cur_sum_mA      sum over the 3 pitch joints of mean |Present_Current| (force proxy, magnitude)
  cur_net_mA      cur_sum_mA minus the same quantity in the pre-hold window (removes the
                  free-space holding current at the start pose)
  load_sum        sum over the 3 pitch joints of mean |Present_Load| (0.1 % units)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from experiments.rai_offset_compliance.common import ALL_JOINTS, fk_xyz_from_deg  # noqa: E402

PITCH = ["shoulder_lift", "elbow_flex", "wrist_flex"]
METRICS = [("err_norm_deg", "tracking error, 3 pitch joints (deg)"),
           ("ee_shortfall_mm", "EE shortfall vs command (mm)"),
           ("ee_stop_mm", "EE position past touch pose (mm)"),
           ("cur_sum_mA", "current sum, 3 pitch joints (mA)"),
           ("cur_net_mA", "current minus pre-hold baseline (mA)"),
           ("load_sum", "load sum (0.1 %)")]


def load_csv(path):
    with open(path) as fh:
        r = csv.DictReader(fh)
        cols = {k: [] for k in r.fieldnames}
        for row in r:
            for k, v in row.items():
                cols[k].append(v)
    out = {}
    for k, v in cols.items():
        out[k] = np.array(v) if k == "phase" else np.array(v, dtype=float)
    return out


def trial_metrics(csv_path: str, json_path: str) -> dict:
    meta = json.load(open(json_path))
    d = {"stem": meta["stem"], "gain": meta["gain_name"], "P": meta["gain"]["P"],
         "delta_mm": meta["delta_mm"], "trial": meta["trial"], "status": meta["status"],
         "abort_reason": meta.get("abort_reason") or "", "rate_hz": meta.get("mean_rate_hz")}
    if meta["status"] != "ok":
        return d
    c = load_csv(csv_path)
    frac = meta["config"]["analysis_window_frac"]
    ph = meta["plan"]["phases"]
    h0, h1 = ph["hold"]
    p0, p1 = ph["pre_hold"]
    t = c["t"]
    hold = (t >= h1 - frac * (h1 - h0)) & (t < h1)
    pre = (t >= p1 - frac * (p1 - p0)) & (t < p1)
    if hold.sum() < 3 or pre.sum() < 3:
        d["status"] = "too_few_samples"
        return d
    err = np.stack([c[f"cmd_{j}"] - c[f"pos_{j}"] for j in PITCH], axis=1)
    d["err_norm_deg"] = float(np.linalg.norm(err[hold].mean(axis=0)))
    d["err_norm_pre_deg"] = float(np.linalg.norm(err[pre].mean(axis=0)))
    # end-effector progress from the measured joints (lerobot deg -> URDF rad -> FK)
    pos5 = np.stack([c[f"pos_{j}"] for j in ALL_JOINTS[:5]], axis=1)
    xyz = np.array([fk_xyz_from_deg(p) for p in pos5[hold | pre]])
    idx = np.where(hold | pre)[0]
    prog = np.full(len(t), np.nan)
    start = np.array(meta["plan"]["start_xyz_m"])
    dirv = np.array(meta["plan"]["direction"])
    prog[idx] = (xyz - start) @ dirv
    s_cmd = c["s_cmd_m"]
    d["ee_shortfall_mm"] = float(np.mean((s_cmd - prog)[hold]) * 1e3)
    d["ee_stop_mm"] = float((np.mean(prog[hold]) - meta["plan"]["approach_dist_m"]) * 1e3)
    cur = np.stack([np.abs(c[f"cur_mA_{j}"]) for j in PITCH], axis=1)
    d["cur_sum_mA"] = float(cur[hold].mean(axis=0).sum())
    d["cur_pre_mA"] = float(cur[pre].mean(axis=0).sum())
    d["cur_net_mA"] = d["cur_sum_mA"] - d["cur_pre_mA"]
    for k, j in enumerate(PITCH):
        d[f"cur_{j}_mA"] = float(cur[hold][:, k].mean())
    d["load_sum"] = float(sum(np.abs(c[f"load_{j}"][hold]).mean() for j in PITCH))
    d["cur_peak_mA"] = float(max(np.abs(c[f"cur_mA_{j}"]).max() for j in ALL_JOINTS[:5]))
    d["n_hold_samples"] = int(hold.sum())
    return d


def aggregate(rows):
    """One entry per (gain, delta) cell that has ANY trial file. n = usable trials, n_total = all files,
    n_aborted = status aborted/interrupted/error. Cells with no usable trial have NaN metrics.
    std is NaN when n < 2 (undefined, shown as n/a)."""
    keys = sorted({(r["gain"], r["delta_mm"]) for r in rows})
    out = []
    for g, dl in keys:
        allsel = [r for r in rows if r["gain"] == g and r["delta_mm"] == dl]
        sel = [r for r in allsel if "err_norm_deg" in r]
        a = {"gain": g, "P": allsel[0]["P"], "delta_mm": dl, "n": len(sel), "n_total": len(allsel),
             "n_aborted": sum(1 for r in allsel if r["status"] in ("aborted", "interrupted", "error"))}
        for m, _ in METRICS:
            v = np.array([r[m] for r in sel], float)
            a[m + "_mean"] = float(v.mean()) if len(v) else float("nan")
            a[m + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        out.append(a)
    return out


def _fmt(mean, std):
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean:.2f} ± " + (f"{std:.2f}" if np.isfinite(std) else "n/a")


def _plot(summary, rows, metric, ylabel, fname, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=140)
    for i, g in enumerate(sorted({s["gain"] for s in summary if s["n"] > 0})):
        sg = [s for s in summary if s["gain"] == g and s["n"] > 0]
        x = np.array([s["delta_mm"] for s in sg])
        ax.errorbar(x, [s[metric + "_mean"] for s in sg], yerr=[np.nan_to_num(s[metric + "_std"]) for s in sg],   # n < 2: no error bar
                    marker="o", capsize=3, color=colours[i % 4],
                    label=f"{g} (P={sg[0]['P']}, n={min(s['n'] for s in sg)}-{max(s['n'] for s in sg)}/cell)")
        px = [r["delta_mm"] for r in rows if r["gain"] == g and metric in r]
        py = [r[metric] for r in rows if r["gain"] == g and metric in r]
        ax.scatter(np.array(px) + 0.25 * (i - 0.5), py, s=10, alpha=0.35, color=colours[i % 4])
    ax.set_xlabel("reference offset into the stop, delta (mm)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)


def write_markdown(path, summary, rows, src):
    n_ok = sum(1 for r in rows if "err_norm_deg" in r)
    bad = [r for r in rows if "err_norm_deg" not in r]
    L = [f"# Results ({src})", "",
         f"{n_ok} usable trials, {len(bad)} excluded. Mean ± std across trials per cell. "
         "Gain = STS3215 position-loop P on the three pitch joints (joint-level position control, "
         "not Cartesian impedance). Current magnitude is a force proxy, not a calibrated force.", "",
         "| gain | P | delta (mm) | n ok / total | aborted | tracking err (deg) | EE shortfall (mm) | EE past touch (mm) | current sum (mA) | current net (mA) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        f = lambda m: _fmt(s[m + '_mean'], s[m + '_std'])
        L.append(f"| {s['gain']} | {s['P']} | {s['delta_mm']:g} | {s['n']} / {s['n_total']} | {s['n_aborted']} | {f('err_norm_deg')} | "
                 f"{f('ee_shortfall_mm')} | {f('ee_stop_mm')} | {f('cur_sum_mA')} | {f('cur_net_mA')} |")
    if bad:
        L += ["", "Excluded trials:", ""]
        L += [f"- {r['stem']}: {r['status']} {r['abort_reason']}" for r in bad]
    if not any(s["n"] > 0 for s in summary):
        L += ["", "No usable trial (all aborted, errored or too short): no plots written."]
    else:
        L += ["", "Figures: current_vs_delta.png, error_vs_delta.png."]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def analyse_dir(d: str, out: str | None = None) -> dict:
    out = out or os.path.join(d, "analysis")
    os.makedirs(out, exist_ok=True)
    rows = []
    for j in sorted(glob.glob(os.path.join(d, "g-*_t*.json"))):
        rows.append(trial_metrics(j[:-5] + ".csv", j))
    if not rows:
        raise SystemExit(f"no trial files found in {d}")
    summary = aggregate(rows)       # never empty: rows is non-empty and every row defines a cell
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(out, "trial_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    if any(s["n"] > 0 for s in summary):
        _plot(summary, rows, "cur_sum_mA", "current sum, 3 pitch joints (mA)",
              os.path.join(out, "current_vs_delta.png"), "Force proxy in contact vs reference offset")
        _plot(summary, rows, "err_norm_deg", "tracking error, command minus measured (deg)",
              os.path.join(out, "error_vs_delta.png"), "Steady-state tracking error in contact vs reference offset")
    write_markdown(os.path.join(out, "results.md"), summary, rows, os.path.basename(os.path.abspath(d)))
    return {"rows": rows, "summary": summary, "out": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = analyse_dir(a.dir, a.out)
    print(open(os.path.join(r["out"], "results.md"), encoding="utf-8").read())
