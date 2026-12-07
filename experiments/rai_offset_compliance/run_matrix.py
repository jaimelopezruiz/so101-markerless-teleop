"""Run the whole trial matrix in ONE connection, randomised order, resumable.

    python -m experiments.rai_offset_compliance.run_matrix --port COM3 --robot-id jlo ^
        --config experiments/rai_offset_compliance/my_config.json ^
        --gains stiff,soft --deltas 0,5,10,20 --trials 5 --seed 1 --out outputs/rai_offset/session1

Between trials it pauses so you can reset the box (Enter = next, q = stop).
--no-pause skips the prompt (dry-run default). --resume skips trials whose JSON exists (any status; the status is printed).
Gains: P/I/D is restored to 16/0/32 once at exit, not after every trial.
The order is written to <out>/matrix.csv before the first trial.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from experiments.rai_offset_compliance.common import RealClock, VirtualClock  # noqa: E402
from experiments.rai_offset_compliance.config import GAINS, RESTORE_GAIN, load_config  # noqa: E402
from experiments.rai_offset_compliance.run_trial import (add_common_args, at_park, connect_and_hold,  # noqa: E402
                                                         make_robot, run_trial, safe_shutdown, set_gains,
                                                         torque_all_on)
from experiments.rai_offset_compliance.trajectory import build_plan, resolve_contact  # noqa: E402


def trial_delta(d) -> int:
    """Integer mm used in file names; same rounding as run_trial's stem."""
    return int(round(d))


def make_matrix(gains, deltas, n_trials, seed):
    items = [(g, d, k) for g, d, k in itertools.product(gains, deltas, range(n_trials))]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    return [items[i] for i in order]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--gains", default="stiff,soft")
    ap.add_argument("--deltas", default="0,5,10,20", help="mm, comma separated")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-pause", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-on-abort", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    import experiments.rai_offset_compliance.run_trial as _rt
    _rt.PARK_CHECK_DEG = float(cfg.park_check_deg)
    gains = a.gains.split(",")
    deltas = [float(x) for x in a.deltas.split(",")]
    for g in gains:
        assert g in GAINS, g
    contact = resolve_contact(cfg, a.dry_run)
    plans = {d: build_plan(cfg, d, contact) for d in deltas}      # fails early if any delta is infeasible
    matrix = make_matrix(gains, deltas, a.trials, a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows_new = [["order", "gain", "delta_mm", "trial"]] + [[i, g, trial_delta(d), k] for i, (g, d, k) in enumerate(matrix)]
    mpath = os.path.join(a.out, "matrix.csv")
    if a.resume and os.path.exists(mpath):
        with open(mpath, newline="") as fh:
            old = [r for r in csv.reader(fh)]
        if old != [[str(x) for x in r] for r in rows_new]:
            raise SystemExit(f"--resume: {mpath} differs from the matrix these flags generate. "
                             "Use the same --gains/--deltas/--trials/--seed, or a new --out.")
    else:
        with open(mpath, "w", newline="") as fh:
            csv.writer(fh).writerows(rows_new)
    est = sum(plans[d].duration + 12 for _, d, _ in matrix) / 60
    print(f"{len(matrix)} trials, about {est:.0f} min of motion (plus box resets).")

    clock = VirtualClock() if a.dry_run else RealClock()
    robot = make_robot(a, cfg, contact, clock)
    results = []
    try:
        connect_and_hold(robot)
        for i, (g, d, k) in enumerate(matrix):
            stem = f"g-{g}_d{trial_delta(d):02d}_t{k:02d}"
            jp = os.path.join(a.out, stem + ".json")
            if a.resume and os.path.exists(jp):
                with open(jp) as fh:
                    st = json.load(fh).get("status")
                print(f"[{i+1}/{len(matrix)}] {stem}: exists (status {st}), skipped")
                continue
            if not a.no_pause and not a.dry_run:
                ans = input(f"[{i+1}/{len(matrix)}] next: gain={g} delta={d:g} mm trial={k}. "
                            "Reset the box and clear the area. Enter to run, q to stop: ")
                if ans.strip().lower() == "q":
                    break
            meta = run_trial(robot, cfg, plans[d], g, k, a.out, clock, dry_run=a.dry_run,
                             extra_meta={"matrix_order": i}, restore_gains=False)
            results.append(meta)
            print(f"[{i+1}/{len(matrix)}] {stem}: {meta['status']} {meta.get('mean_rate_hz') or 0:.0f} Hz "
                  f"{meta.get('abort_reason') or ''}")
            if meta["status"] != "ok" and a.stop_on_abort:
                print("stopping the matrix after a non-ok trial. Inspect, then rerun with --resume.")
                break
    finally:
        _restore_gains_once(robot, cfg)
        safe_shutdown(robot)
    return 0 if all(m["status"] == "ok" for m in results) else 1


def _restore_gains_once(robot, cfg):
    """Best effort: P/I/D back to 16/0/32 once, at exit. Limp arm -> write with torque off; arm holding
    at park -> normal guarded write; anything else -> skip (connect() resets P=16 on the next run)."""
    try:
        if torque_all_on(robot):
            if at_park(robot):
                set_gains(robot, cfg, RESTORE_GAIN)
        else:
            set_gains(robot, cfg, RESTORE_GAIN, torque_already_off=True)
    except Exception as e:
        print(f"gain restore at exit failed ({type(e).__name__}: {e}); the next lerobot connect() resets P=16 anyway")


if __name__ == "__main__":
    sys.exit(main())
