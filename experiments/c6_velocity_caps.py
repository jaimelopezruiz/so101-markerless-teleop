"""V3: per-joint velocity caps from a recorded LeRobot dataset (PLAN T3, V3).

Reads the dataset's parquet files and meta/info.json directly (pandas/pyarrow, no
lerobot import), so it runs anywhere the files are. Offline, no pipeline change.

Run from the repo root:
    python experiments/c6_velocity_caps.py
    python experiments/c6_velocity_caps.py --root <dataset dir> --out docs/media/tests
    python experiments/c6_velocity_caps.py --make-synthetic <dir>   # schema-matched test set
Outputs <dataset name>_velocity_hist.png and <dataset name>_velocity_caps.json in
--out, so a T3 A/B pair recorded as two datasets gets two figures side by side.

WHY SEVERAL ESTIMATORS. PLAN's caveat: the per-tick action velocity is bimodal,
a genuine-motion bulk plus the hold/step artifact (the disease T3 cures), so a
naive 99th percentile caps on the artifact. The artifact has two parts, and each
estimator below removes a different amount of it:
  - per_tick_all      finite difference of the action at record fps, every tick.
                      This IS T6's "before" distribution: holds pile up at 0 and
                      each step carries the motion of several ticks.
  - per_tick_moving   the same, hold ticks (exactly unchanged action) dropped.
                      Removes the zero pile, keeps the step inflation (a step
                      that lands every 2nd tick reads ~2x the real speed).
  - change_to_change  displacement between consecutive action CHANGES divided by
                      the time between them. Undoes the hold/step quantization,
                      so it estimates the speed the operator actually commanded.
  - observed_state    finite difference of observation.state: what the servos
                      really did (their own low-pass on top of the commands).
Which one the cap is taken from is Jaime's decision (see the V3/V4 agent report);
this script reports all of them and does not pick.

PRE-ARMING FRAMES (G4 correction). The teleoperator holds PARK until the ready-pose
gate arms, so an episode can start with a long run of identical actions that is
the operator waiting, not operator motion (c6 episode 0: 539 frames, 18 s), and the
first tick after it is the one-time snap from PARK to the first IK solution (2100
deg/s on lift in c6), not a motion speed. By default every episode's leading run
of identical actions is dropped when it is at least --prearm-min-ticks long (the
snap tick is dropped with it). Cadence holds at an episode start are 1-3 ticks, so
they are kept. --include-prearming restores the old behaviour. The default is
exclude (decided 2026-12-07 with D3.4: the parked frames are the operator
waiting for the gate, not motion).
Why --prearm-min-ticks defaults to 10 (decided 2026-12-07, D3.4): on c6 the
leading parked run is 539 frames (episode 0), the other episodes start moving
within 1 or 2 frames, and runs of identical actions during motion never exceed 3
ticks, so any value from 4 to 538 gives identical results. 10 ticks (0.33 s at 30
fps) sits inside that gap with margin on both sides. The gap is a property of c6:
check it again before reusing the default on a new dataset.

Cap rule (decided in PLAN): percentile of the chosen distribution x margin,
with percentile ~90-95 and margin 1.2. A joint with too little motion in the
data (pan and wrist_roll in c6: the radial mapping never drives them) gets no
data-derived cap; it is reported as undetermined rather than as a tiny number.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = Path.home() / ".cache" / "huggingface" / "lerobot" / "JaimeLR" / "markerless_c6"
DEFAULT_OUT = REPO_ROOT / "docs" / "media" / "tests"
ARM_JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
              "wrist_flex.pos", "wrist_roll.pos"]      # gripper excluded: no channel yet
ESTIMATORS = ["per_tick_all", "per_tick_moving", "change_to_change", "observed_state"]
# A joint needs at least this many moving samples, with a p95 above
# MIN_P95_DPS, before a percentile of its distribution means anything.
MIN_MOVING = 100
MIN_P95_DPS = 2.0
# A leading run of identical actions at least this long (ticks) is pre-arming
# parking. The longest cadence hold in c6 is 3 ticks and the gate needs 8
# consecutive frames, so 10 separates the two cases cleanly.
PREARM_MIN_TICKS = 10


def _names(feature):
    names = feature.get("names")
    if isinstance(names, dict):              # older layouts: {"motors": [...]}
        names = next(iter(names.values()))
    return list(names)


def load(root: Path):
    """Returns (fps, names, episodes) where episodes is a list of
    (episode_index, action (T,n), state (T,n) or None) in frame order."""
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    names = _names(info["features"]["action"])
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {root / 'data'}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    cols = [names.index(j) for j in ARM_JOINTS]
    has_state = "observation.state" in df.columns
    episodes = []
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        ts = g["timestamp"].to_numpy(dtype=float)
        if len(ts) > 2 and np.max(np.abs(np.diff(ts) - 1.0 / fps)) > 0.25 / fps:
            print(f"warning: episode {ep} timestamps are not uniform at {fps} fps")
        act = np.stack(g["action"].to_numpy()).astype(float)[:, cols]
        st = np.stack(g["observation.state"].to_numpy()).astype(float)[:, cols] if has_state else None
        episodes.append((int(ep), act, st))
    return fps, names, episodes


def trim_prearming(episodes, min_ticks=PREARM_MIN_TICKS):
    """Drops each episode's leading run of identical actions (frames 0..k-1 where
    k is the first frame whose action differs from frame 0) when k >= min_ticks.
    The transition into frame k, the arming snap, goes with it because
    differences are taken only inside the kept frames. Returns (episodes,
    {episode_index: frames_dropped})."""
    kept, dropped = [], {}
    for ep, act, st in episodes:
        changed = np.any(act != act[0], axis=1)
        k = int(np.argmax(changed)) if changed.any() else len(act)
        if k >= min_ticks:
            dropped[ep] = k
            act = act[k:]
            st = st[k:] if st is not None else None
        kept.append((ep, act, st))
    return kept, dropped


def velocities(fps, episodes):
    """Absolute per-joint velocities (deg/s) per estimator, plus artifact stats.
    Differences never cross an episode boundary."""
    out = {k: [] for k in ESTIMATORS}
    gaps, n_ticks, n_hold = [], 0, 0
    for _, act, st in episodes:
        d = np.diff(act, axis=0)
        moving = np.any(d != 0.0, axis=1)        # holds repeat the action exactly
        n_ticks += len(d)
        n_hold += int(np.sum(~moving))
        out["per_tick_all"].append(np.abs(d) * fps)
        out["per_tick_moving"].append(np.abs(d[moving]) * fps)
        ch = np.nonzero(moving)[0] + 1           # frames where a new value lands
        if len(ch) > 1:
            k = np.diff(ch)
            gaps.append(k)
            out["change_to_change"].append(np.abs(np.diff(act[ch], axis=0)) * fps / k[:, None])
        if st is not None:
            out["observed_state"].append(np.abs(np.diff(st, axis=0)) * fps)
    vel = {k: np.vstack(v) for k, v in out.items() if v}
    gaps = np.concatenate(gaps) if gaps else np.array([], dtype=int)
    return vel, {"ticks": n_ticks, "hold_ticks": n_hold, "gaps": gaps}


def caps(vel, pcts=(90, 95), margin=1.2):
    """{estimator: {pct: [cap or None per joint]}} in deg/s."""
    moving = vel["per_tick_moving"]
    determined = [bool(np.sum(moving[:, j] > 0) >= MIN_MOVING
                        and np.percentile(moving[:, j], 95) >= MIN_P95_DPS)
                  for j in range(len(ARM_JOINTS))]
    res = {}
    for est, v in vel.items():
        res[est] = {p: [round(float(np.percentile(v[:, j], p) * margin), 1) if determined[j] else None
                        for j in range(len(ARM_JOINTS))] for p in pcts}
    return res, determined


def report(fps, vel, stats, res, determined, pcts, margin):
    short = [j.split(".")[0] for j in ARM_JOINTS]
    print(f"fps={fps:g}  ticks={stats['ticks']}  hold ticks={stats['hold_ticks']} "
          f"({100 * stats['hold_ticks'] / max(stats['ticks'], 1):.1f}%)")
    if stats["gaps"].size:
        bc = np.bincount(stats["gaps"])
        print("ticks between action changes: " +
              ", ".join(f"{k}:{c}" for k, c in enumerate(bc) if c) +
              f"  (median {np.median(stats['gaps']):g} -> new commands at "
              f"~{fps / np.median(stats['gaps']):.1f} Hz)")
    print("undetermined (too little motion in the data): " +
          (", ".join(s for s, d in zip(short, determined) if not d) or "none"))
    print(f"\ncandidate caps, deg/s = percentile x {margin}")
    print(f"{'estimator':<18}{'pct':>4} | " + " ".join(f"{s:>14}" for s in short))
    for est in res:
        for p in pcts:
            row = " ".join(f"{'-' if c is None else f'{c:.1f}':>14}" for c in res[est][p])
            print(f"{est:<18}{p:>4} | {row}")
    print("\nraw percentiles (deg/s, no margin)")
    for est, v in vel.items():
        for q in (50, 90, 95, 99, 100):
            print(f"{est:<18}{'p' + str(q):>5} | " +
                  " ".join(f"{np.percentile(v[:, j], q):14.1f}" for j in range(v.shape[1])))
    print("\nconfig-ready lines (undetermined joints left as None; fill by decision):")
    for est in res:
        for p in pcts:
            print(f"  {est} p{p}: vel_max_dps={res[est][p]}")


def figure(vel, res, determined, out_dir: Path, pct, title_note="", stem="c6"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Categorical slots 1-3 (fixed order); text stays neutral.
    colours = {"per_tick_all": "#257de0", "change_to_change": "#f47230", "observed_state": "#00b894"}
    labels = {"per_tick_all": "per-tick action (T6 'before')",
              "change_to_change": "change-to-change action",
              "observed_state": "observation.state"}
    joints = [j for j, d in enumerate(determined) if d] or list(range(len(ARM_JOINTS)))
    fig, axes = plt.subplots(len(joints), 1, figsize=(8, 2.6 * len(joints)), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, j in zip(axes, joints):
        hi = np.percentile(vel["per_tick_all"][:, j], 99.5) * 1.1
        bins = np.linspace(0, max(hi, 1.0), 60)
        for est in ("per_tick_all", "change_to_change", "observed_state"):
            if est not in vel:
                continue
            ax.hist(np.clip(vel[est][:, j], 0, bins[-1]), bins=bins, histtype="step",
                    linewidth=2, color=colours[est], label=labels[est])
            cap = res[est][pct][j]
            if cap is not None:
                ax.axvline(cap, color=colours[est], linewidth=1, linestyle="--")
        ax.set_yscale("log")
        ax.set_title(ARM_JOINTS[j].split(".")[0], loc="left", fontsize=10)
        ax.set_ylabel("ticks", fontsize=9)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("|joint velocity| (deg/s); dashed = p%d x 1.2 cap; last bin collects the tail" % pct)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Per-joint commanded velocity" + title_note, fontsize=11)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}_velocity_hist.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_synthetic(out: Path, fps=30.0, cam_hz=15.0, n_eps=3, T=600, seed=0):
    """Schema-matched v3.0-style dataset with a KNOWN genuine velocity, sampled the
    way the position path records it: the commanded pose only changes when a new
    camera frame lands (free-running camera, jittered), and holds otherwise. Pan
    and roll stay flat, like c6. Lets the estimators be checked against truth."""
    rng = np.random.default_rng(seed)
    rows, idx = [], 0
    for ep in range(n_eps):
        t = np.arange(T) / fps
        amp = np.array([0.0, 30.0, 20.0, 25.0, 0.0])          # deg
        w = 2 * np.pi * np.array([0.0, 0.35, 0.5, 0.42, 0.0])   # rad/s
        base = np.array([0.57, -60.0, 60.0, 40.0, 1.63])
        q = lambda tt: base + amp * np.sin(w * tt)
        cam_t = np.cumsum(rng.uniform(0.8, 1.2, size=int(T / fps * cam_hz) + 10) / cam_hz)
        held = q(0.0)
        k = 0
        for i, ti in enumerate(t):
            while k < len(cam_t) and cam_t[k] <= ti:
                held = q(cam_t[k])
                k += 1
            if ep == 0 and i < 120:                      # parked prefix, like c6 episode 0
                held = q(0.0)
            a = np.append(held, 0.0).astype(np.float32)
            # observation.state is a plain copy of the action here (no servo
            # model), so only the action-based estimators are meaningful.
            rows.append({"action": a, "observation.state": a.copy(),
                         "timestamp": np.float32(i / fps), "frame_index": i,
                         "episode_index": ep, "index": idx, "task_index": 0})
            idx += 1
    df = pd.DataFrame(rows)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    names = ARM_JOINTS + ["gripper.pos"]
    info = {"codebase_version": "v3.0", "fps": int(fps), "total_episodes": n_eps,
            "features": {"action": {"dtype": "float32", "shape": [6], "names": names},
                         "observation.state": {"dtype": "float32", "shape": [6], "names": names}}}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    true_peak = np.abs(amp * w)                       # deg/s peak of the true motion
    print(f"synthetic dataset written to {out}; true peak speed per joint (deg/s): "
          f"{np.round(true_peak, 1).tolist()}")
    return true_peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="dataset directory (has meta/ and data/)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="figure + json output directory")
    ap.add_argument("--pct", type=int, nargs="+", default=[90, 95], help="percentiles to report")
    ap.add_argument("--margin", type=float, default=1.2)
    ap.add_argument("--include-prearming", action="store_true",
                    help="keep the parked frames before the gate armed (default: drop them)")
    ap.add_argument("--prearm-min-ticks", type=int, default=PREARM_MIN_TICKS,
                    help="shortest leading run of identical actions counted as pre-arming")
    ap.add_argument("--fig-pct", type=int, default=95, help="percentile drawn as the dashed cap line")
    ap.add_argument("--make-synthetic", type=Path, default=None,
                    help="write a schema-matched synthetic dataset here, then analyse it")
    args = ap.parse_args()

    root = args.root
    note = ""
    if args.make_synthetic is not None:
        make_synthetic(args.make_synthetic)
        root = args.make_synthetic
        note = " (SYNTHETIC test data)"

    pcts = sorted(set(args.pct) | {args.fig_pct})
    fps, _, episodes = load(root)
    dropped = {}
    if not args.include_prearming:
        episodes, dropped = trim_prearming(episodes, args.prearm_min_ticks)
        print("pre-arming frames excluded (episode: frames): " +
              (", ".join(f"{e}: {n} ({n / fps:.1f} s)" for e, n in dropped.items()) or "none") +
              "   [--include-prearming to keep]")
    vel, stats = velocities(fps, episodes)
    res, determined = caps(vel, pcts, args.margin)
    report(fps, vel, stats, res, determined, pcts, args.margin)

    out_dir = args.out
    stem = "synthetic" if note else root.name
    if not args.include_prearming and not note:
        stem += "_armed"      # leaves the earlier all-frames outputs untouched
    fig = figure(vel, res, determined, out_dir, args.fig_pct, note or f" ({root.name})", stem=stem)
    summary = {"dataset": str(root), "synthetic": bool(note), "fps": fps, "margin": args.margin,
               "joints": ARM_JOINTS, "determined": determined,
               "prearming_excluded": {str(e): n for e, n in dropped.items()},
               "ticks": stats["ticks"], "hold_ticks": stats["hold_ticks"],
               "caps_dps": {e: {str(p): c for p, c in d.items()} for e, d in res.items()}}
    jpath = out_dir / f"{stem}_velocity_caps.json"
    jpath.write_text(json.dumps(summary, indent=2))
    print(f"\nfigure: {fig}\nsummary: {jpath}")


if __name__ == "__main__":
    main()
