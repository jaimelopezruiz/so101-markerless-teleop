"""Figures for docs/research/orientation-budget-sim.md (run from the repo root):
    python3 -m experiments.orientation_budget.plots
Writes docs/media/tests/orientation_budget_*.png from the cached scenario JSON."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.orientation_budget.obsim import RULES

ROOT = Path(__file__).resolve().parents[2]
RES = Path(__file__).resolve().parent / "results"
MEDIA = ROOT / "docs" / "media" / "tests"
RN = [r.name for r in RULES]
# Categorical palette, fixed order (one slot per rule)
COL = dict(zip(RN, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
STYLE = dict(zip(RN, ["-", "-", "--", "--", ":", ":", "-.", "-."]))
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def load(scen, key):
    return json.loads((RES / scen / (key.replace("|", "__").replace("+", "_") + ".json")).read_text())


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def fig_s1():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=False)
    for ax, (case, title) in zip(axes, [("roll90", "roll mode: +90 deg roll step"),
                                         ("pitch45", "pitch mode: -45 deg pitch step"),
                                         ("both", "pitch_roll mode: both steps")]):
        for r in RN:
            d = load("s1", f"neutral|{case}|{r}")
            t, e = np.array(d["ts"]["t"], float), np.array([np.nan if v is None else v for v in d["ts"]["ori_err_deg"]], float)
            ax.plot(t, e, color=COL[r], linestyle=STYLE[r], linewidth=2, label=r)
        style(ax, f"NEUTRAL, {title}", "time (s)", "orientation error (deg)")
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    fig.suptitle("Scenario 1 (simulated): orientation step at a fixed position, per budget rule. "
                 "base30 and A30 overlap; B1 and B2 stay at the initial error.", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(MEDIA / "orientation_budget_s1_steps.png", dpi=150)
    plt.close(fig)


def fig_s2():
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    for r in RN:
        d = load("s2", f"both|step|{r}")
        t = np.array(d["ts"]["t"], float)
        axes[0].plot(t, d["ts"]["track_mm"], color=COL[r], linestyle=STYLE[r], linewidth=2, label=r)
        axes[1].plot(t, d["ts"]["ori_err_deg"], color=COL[r], linestyle=STYLE[r], linewidth=2, label=r)
    style(axes[0], "position error to the target (mm)", "", "mm")
    style(axes[1], "orientation error, pitch_roll mode (deg)", "time (s)", "deg")
    axes[0].set_xlim(0, 4)
    axes[0].legend(fontsize=8, frameon=False, ncol=4)
    fig.suptitle("Scenario 2 (simulated): step to r = 0.315 m at -40 deg with -45 deg pitch and +90 deg roll, "
                 "from NEUTRAL", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(MEDIA / "orientation_budget_s2_combined.png", dpi=150)
    plt.close(fig)


def fig_s4():
    sets = [("pitch_down90", "pitch target 90 deg (down)"), ("pitch_up45", "pitch target -45 deg (up)"),
            ("pr_down90_roll90", "pitch 90 deg + roll 90 deg")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    x = np.arange(len(RN))
    for ax, (oset, title) in zip(axes, sets):
        clip = [load("s4", f"{oset}|{r}|clip")["final_err_max_mm"] for r in RN]
        mask = [load("s4", f"{oset}|{r}|mask")["final_err_max_mm"] for r in RN]
        ax.bar(x - 0.2, clip, 0.38, color="#257de0", label="clip", edgecolor="white", linewidth=1)
        ax.bar(x + 0.2, mask, 0.38, color="#f47230", label="clip + mask", edgecolor="white", linewidth=1)
        for xi, (c, m) in enumerate(zip(clip, mask)):
            ax.text(xi - 0.2, c + 0.3, f"{c:.1f}", ha="center", fontsize=6.5, color=INK2)
            ax.text(xi + 0.2, m + 0.3, f"{m:.1f}", ha="center", fontsize=6.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(RN, fontsize=8, rotation=30)
        style(ax, title, "", "max final position error over 20 targets (mm)" if oset == "pitch_down90" else "")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Scenario 4 (simulated): 20-target annulus sweep from PARK, 10 s each. "
                 "B1/B2 hold position because their secondary term never moves.", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(MEDIA / "orientation_budget_s4_jointstops.png", dpi=150)
    plt.close(fig)


def fig_s5():
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for r in RN:
        d = load("s5", f"park_on_target|none|{r}")
        ax.plot(d["ts"]["t"], d["ts"]["sec_dps"], color=COL[r], linestyle=STYLE[r], linewidth=2, label=r)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlim(0, 12)
    style(ax, "secondary (posture) term speed after arming at PARK, mode none (deg/s, symlog)", "time (s)", "deg/s")
    ax.legend(fontsize=8, frameon=False, ncol=4)
    fig.suptitle("Scenario 5 (simulated): arming transient. base30 and A30 overlap; B1 and B2 stay at 0.",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(MEDIA / "orientation_budget_s5_arming.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    fig_s1()
    fig_s2()
    fig_s4()
    fig_s5()
    print("wrote", sorted(p.name for p in MEDIA.glob("orientation_budget_*.png")))
