"""G7: velocity statistics on public SO-100/SO-101 LeRobotDatasets vs markerless_c6.

Downloads parquet + meta/info.json only (no videos) to an external cache outside
the repo, verifies that each dataset's joint angles are stored in true degrees
(by checking the Feetech 12-bit encoder quantization step: 360/4096 = 0.08789
or 360/4095 = 0.08791 deg/step), computes c6_velocity_caps.py-style velocity
estimators (per_tick_all, per_tick_moving, change_to_change, observed_state),
saves compact JSON stats to experiments/velocity_caps_external/, and plots a
side-by-side comparison to docs/media/tests/g7_velocity_caps_comparison.png.

Run from repo root:
    python experiments/velocity_caps_external/analyze_external_caps.py --cache-dir <dir>
"""
import argparse
import json
from pathlib import Path
import requests
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_C6 = Path.home() / ".cache" / "huggingface" / "lerobot" / "JaimeLR" / "markerless_c6"
DEFAULT_STATS_OUT = Path(__file__).resolve().parent / "external_velocity_stats.json"
DEFAULT_FIG_OUT = REPO_ROOT / "docs" / "media" / "tests" / "g7_velocity_caps_comparison.png"

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ESTIMATORS = ["per_tick_all", "per_tick_moving", "change_to_change", "observed_state"]
PCTS = [50, 90, 95, 99, 100]

# Verified-degree, zero-duplicate public leader-follower datasets on Hugging Face Hub
EXTERNAL_DATASETS = [
    ("lerobot/svla_so100_pickplace", "svla_so100_pickplace (SO-100, 30 Hz)"),
    ("lerobot/svla_so100_sorting", "svla_so100_sorting (SO-100, 30 Hz)"),
    ("IlyaGusev/so101_pick_gum", "so101_pick_gum (SO-101, 20 Hz)"),
    ("StrandsAgents/so101_arm1_fill_trim", "so101_arm1_fill_trim (SO-101, 30 Hz)"),
]

# Provisional V4 caps from bridge/bridge.py (deg/s)
V4_CAPS_DPS = [30.0, 84.3, 43.4, 63.6, 30.0]

# Hardware no-load ceilings (deg/s) from Waveshare & Core Electronics datasheets
HW_CEILINGS_DPS = {
    "7.4 V (52 RPM, datasheet)": 312.0,
    "12 V (45 RPM, datasheet)": 270.0,
    "6 V (42 RPM, datasheet)": 252.0,
    "5 V (~35 RPM, linear est.)": 210.0,
}


def _names(feature):
    names = feature.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()))
    return list(names)


def _match_joint_cols(names):
    cols = []
    for j in JOINTS:
        hits = [i for i, n in enumerate(names) if j in n]
        if not hits:
            raise ValueError(f"Could not find joint {j!r} in {names}")
        cols.append(hits[0])
    return cols


def download_parquet_only(repo_id: str, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    info_path = dest / "meta" / "info.json"
    if not info_path.exists():
        info_path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://huggingface.co/datasets/{repo_id}/resolve/main/meta/info.json", timeout=30)
        r.raise_for_status()
        info_path.write_bytes(r.content)
    r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/main/data/chunk-000", timeout=30)
    r.raise_for_status()
    files = [x["path"] for x in r.json() if x.get("path", "").endswith(".parquet")]
    for fp in files:
        out_p = dest / fp
        if not out_p.exists():
            out_p.parent.mkdir(parents=True, exist_ok=True)
            rf = requests.get(f"https://huggingface.co/datasets/{repo_id}/resolve/main/{fp}", timeout=60)
            rf.raise_for_status()
            out_p.write_bytes(rf.content)


def load_dataset(root: Path):
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])
    names = _names(info["features"]["action"])
    cols = _match_joint_cols(names)
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {root / 'data'}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    dups = len(df) - len(df.drop_duplicates(["episode_index", "frame_index"]))
    if dups > 0:
        raise ValueError(f"{root.name}: found {dups} duplicate (episode_index, frame_index) rows")
    has_state = "observation.state" in df.columns
    episodes = []
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        act = np.stack(g["action"].to_numpy()).astype(float)[:, cols]
        st = np.stack(g["observation.state"].to_numpy()).astype(float)[:, cols] if has_state else None
        episodes.append((int(ep), act, st))
    return info, fps, episodes


def check_step_sizes(episodes):
    all_act = np.vstack([ep[1] for ep in episodes])
    steps = []
    for j in range(len(JOINTS)):
        u = np.unique(all_act[:, j])
        diffs = np.diff(u)
        diffs = diffs[diffs > 1e-4]
        steps.append(round(float(np.median(diffs)), 5) if len(diffs) else None)
    return steps, np.round(all_act.min(axis=0), 1).tolist(), np.round(all_act.max(axis=0), 1).tolist()


def compute_velocities(fps, episodes):
    """Exact same estimator definitions as experiments/c6_velocity_caps.py."""
    out = {k: [] for k in ESTIMATORS}
    gaps, n_ticks, n_hold = [], 0, 0
    for _, act, st in episodes:
        d = np.diff(act, axis=0)
        moving = np.any(d != 0.0, axis=1)
        n_ticks += len(d)
        n_hold += int(np.sum(~moving))
        out["per_tick_all"].append(np.abs(d) * fps)
        if np.any(moving):
            out["per_tick_moving"].append(np.abs(d[moving]) * fps)
        ch = np.nonzero(moving)[0] + 1
        if len(ch) > 1:
            k = np.diff(ch)
            gaps.append(k)
            out["change_to_change"].append(np.abs(np.diff(act[ch], axis=0)) * fps / k[:, None])
        if st is not None:
            out["observed_state"].append(np.abs(np.diff(st, axis=0)) * fps)
    vel = {k: np.vstack(v) for k, v in out.items() if v}
    gaps = np.concatenate(gaps) if gaps else np.array([], dtype=int)
    return vel, {
        "ticks": n_ticks,
        "hold_ticks": n_hold,
        "hold_pct": round(100.0 * n_hold / max(n_ticks, 1), 1),
        "median_gap_ticks": float(np.median(gaps)) if gaps.size else None,
        "eff_cmd_hz": round(float(fps / np.median(gaps)), 1) if gaps.size else None,
    }


def summarize_dataset(label: str, repo_id: str, root: Path):
    info, fps, episodes = load_dataset(root)
    steps, vmin, vmax = check_step_sizes(episodes)
    vel, stats = compute_velocities(fps, episodes)
    pct_table = {}
    for est, arr in vel.items():
        pct_table[est] = {
            f"p{p}": [round(float(np.percentile(arr[:, j], p)), 1) for j in range(len(JOINTS))]
            for p in PCTS
        }
    return {
        "label": label,
        "repo_id": repo_id,
        "robot_type": info.get("robot_type"),
        "codebase_version": info.get("codebase_version"),
        "fps": fps,
        "episodes": len(episodes),
        "frames": int(sum(len(e[1]) for e in episodes)),
        "median_encoder_step_deg": steps,
        "action_min_deg": vmin,
        "action_max_deg": vmax,
        "cadence": stats,
        "percentiles_dps": pct_table,
    }


def make_plot(results: list, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(16, 5.2), sharey=True)
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    short_labels = [
        "c6\n(markerless)",
        "svla_so100\npickplace",
        "svla_so100\nsorting",
        "so101\npick_gum",
        "so101_arm1\nfill_trim",
    ]

    x = np.arange(len(results))
    for j, (ax, jname) in enumerate(zip(axes, JOINTS)):
        for i, (res, col) in enumerate(zip(results, colours)):
            c2c = res["percentiles_dps"]["change_to_change"]
            p50 = c2c["p50"][j]
            p90 = c2c["p90"][j]
            p95 = c2c["p95"][j]
            p99 = c2c["p99"][j]
            obs95 = res["percentiles_dps"]["observed_state"]["p95"][j]

            # Skip undetermined c6 joints (pan, wrist_roll)
            if i == 0 and j in (0, 4):
                ax.text(i + 0.05, 42, "no\ndata", ha="center", va="bottom", fontsize=8, color="#666666")
                continue

            # Vertical range p50 -> p99, thick bar p50 -> p95, markers for p90, p95, p99
            ax.plot([i, i], [p50, p99], color=col, linewidth=1.8, alpha=0.65, zorder=2)
            ax.plot([i, i], [p50, p95], color=col, linewidth=5.0, alpha=0.85, zorder=3)
            ax.scatter([i], [p50], color="white", edgecolor=col, s=36, zorder=4, label="p50" if (i == 1 and j == 0) else None)
            ax.scatter([i], [p90], color=col, marker="s", s=34, zorder=4, label="p90" if (i == 1 and j == 0) else None)
            ax.scatter([i], [p95], color=col, marker="o", s=52, edgecolor="black", linewidth=0.7, zorder=5, label="p95 (change-to-change)" if (i == 1 and j == 0) else None)
            ax.scatter([i], [p99], color=col, marker="^", s=44, zorder=4, label="p99" if (i == 1 and j == 0) else None)
            ax.scatter([i + 0.18], [obs95], color=col, marker="D", s=26, alpha=0.7, zorder=4, label="p95 (observed_state)" if (i == 1 and j == 0) else None)

        # Provisional V4 cap
        ax.axhline(V4_CAPS_DPS[j], color="#333333", linestyle="-.", linewidth=1.4,
                   label="Provisional V4 cap" if j == 0 else None)
        # Hardware ceilings
        ax.axhline(210.0, color="#8c564b", linestyle=":", linewidth=1.2,
                   label="5 V est. (~210 deg/s)" if j == 0 else None)
        ax.axhline(252.0, color="#e377c2", linestyle="--", linewidth=1.2,
                   label="6 V ceiling (252 deg/s)" if j == 0 else None)
        ax.axhline(270.0, color="#7f7f7f", linestyle="--", linewidth=1.2,
                   label="12 V ceiling (270 deg/s)" if j == 0 else None)
        ax.axhline(312.0, color="#bcbd22", linestyle="--", linewidth=1.2,
                   label="7.4 V ceiling (312 deg/s)" if j == 0 else None)

        ax.set_title(jname, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=7.5, rotation=25, ha="right")
        ax.grid(axis="y", color="#e0e0e0", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Joint speed |dq/dt| (deg/s)", fontsize=10)
    axes[0].set_ylim(0, 345)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("SO-100 / SO-101 Joint Speeds: markerless_c6 vs Leader-Follower Datasets vs STS3215 No-Load Ceilings",
                 fontsize=11, y=1.04)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True, help="External directory holding downloaded HF parquets")
    ap.add_argument("--c6-dir", type=Path, default=DEFAULT_C6)
    ap.add_argument("--download", action="store_true", help="Download missing HF parquets")
    ap.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_OUT)
    ap.add_argument("--fig-out", type=Path, default=DEFAULT_FIG_OUT)
    args = ap.parse_args()

    results = [summarize_dataset("markerless_c6 (SO-101, 30 Hz)", "JaimeLR/markerless_c6", args.c6_dir)]
    for repo_id, label in EXTERNAL_DATASETS:
        rdir = args.cache_dir / repo_id.replace("/", "__")
        if args.download or not (rdir / "meta" / "info.json").exists():
            download_parquet_only(repo_id, rdir)
        results.append(summarize_dataset(label, repo_id, rdir))

    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps({"joints": JOINTS, "v4_caps_dps": V4_CAPS_DPS, "hw_ceilings_dps": HW_CEILINGS_DPS, "datasets": results}, indent=2), encoding="utf-8")
    make_plot(results, args.fig_out)

    # Print readable console summary
    for res in results:
        c = res["cadence"]
        print(f"\n=== {res['repo_id']} ({res['robot_type']}, fps={res['fps']}, eps={res['episodes']}, frames={res['frames']}) ===")
        print(f"  holds={c['hold_pct']}% | med_gap={c['median_gap_ticks']} ticks (~{c['eff_cmd_hz']} Hz) | enc_step_deg={res['median_encoder_step_deg']}")
        for est in ("change_to_change", "per_tick_all", "observed_state"):
            tbl = res["percentiles_dps"][est]
            print(f"  [{est}]")
            for p in (50, 90, 95, 99):
                vals = " ".join(f"{v:7.1f}" for v in tbl[f"p{p}"])
                print(f"    p{p:<2}: {vals}")
    print(f"\nSaved stats: {args.stats_out}\nSaved plot : {args.fig_out}")


if __name__ == "__main__":
    main()
