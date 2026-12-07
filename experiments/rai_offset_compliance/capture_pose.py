"""Jog the arm BY HAND (torque off) to touch the stop and record the contact pose.

    python -m experiments.rai_offset_compliance.capture_pose --port COM3 --robot-id jlo

The arm goes limp when this starts (like tests/joint_check.py). SUPPORT THE ARM with
your other hand. Touch the end effector to the stop with just-contact pressure, press
Enter to record (it averages 20 reads), repeat a few times, then type q. It prints the
JSON line to paste into your config as contact_joints_deg, plus the FK position.
Repeating the touch 3-5 times shows how repeatable your 'touch' is (your delta=0
accuracy is no better than that spread).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from experiments.rai_offset_compliance.common import ARM_JOINTS, RealClock, VirtualClock, fk_xyz_from_deg  # noqa: E402
from experiments.rai_offset_compliance.config import load_config  # noqa: E402
from experiments.rai_offset_compliance.run_trial import emergency_disable_torque, make_robot, safe_shutdown  # noqa: E402


def read_avg(robot, n=20):
    xs = [[robot.bus.sync_read("Present_Position")[j] for j in ARM_JOINTS] for _ in range(n)]
    return np.mean(xs, axis=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--robot-id", default="jlo")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.config, a.set, a.out = None, [], None
    cfg = load_config()
    clock = VirtualClock() if a.dry_run else RealClock()
    robot = make_robot(a, cfg, cfg.demo_contact_xyz_m, clock)
    samples = []
    try:
        robot.connect(calibrate=False)            # no send_action: do not command a goal just before going limp
        emergency_disable_torque(robot)
        print("Torque OFF. Support the arm. Touch the stop, Enter = record, q = finish.")
        while True:
            ans = "q" if (a.dry_run and samples) else ("" if a.dry_run else input("> "))
            if ans.strip().lower() == "q":
                break
            deg = read_avg(robot)
            xyz = fk_xyz_from_deg(deg)
            samples.append(deg)
            print(f"#{len(samples)} deg={np.round(deg, 2).tolist()}  FK xyz [m]={np.round(xyz, 4).tolist()}")
    finally:
        safe_shutdown(robot)
    if samples:
        S = np.array(samples)
        med = np.median(S, axis=0)
        print("\nspread of recorded touches (deg, max-min):", np.round(S.max(0) - S.min(0), 2).tolist())
        xyzs = np.array([fk_xyz_from_deg(s) for s in S])
        print("spread of FK xyz (mm, max-min):", np.round((xyzs.max(0) - xyzs.min(0)) * 1e3, 1).tolist())
        print("\nPaste into your config JSON:")
        print(json.dumps({"contact_joints_deg": np.round(med, 2).tolist()}))


if __name__ == "__main__":
    main()
