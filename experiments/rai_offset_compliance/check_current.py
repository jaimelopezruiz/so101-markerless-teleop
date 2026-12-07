"""Step 2 of PROTOCOL.md: see what Present_Current looks like on YOUR firmware.

    python -m experiments.rai_offset_compliance.check_current --port COM3 --robot-id jlo

Connects, holds the arm where it is (torque ON), then for 20 s prints raw and decoded
Present_Current for the three pitch joints. While it runs, gently push the elbow up and
then down by hand. If any raw value is 32768 or more, your firmware uses the sign bit
(bit 15) and the decoding in common.py matters. Torque goes OFF at the end or on Ctrl+C:
support the arm.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from experiments.rai_offset_compliance.common import decode_present_current  # noqa: E402
from experiments.rai_offset_compliance.config import load_config  # noqa: E402
from experiments.rai_offset_compliance.run_trial import connect_and_hold, make_robot, safe_shutdown  # noqa: E402

JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--robot-id", default="jlo")
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args(argv)
    a.dry_run, a.config, a.set, a.out = False, None, [], None
    cfg = load_config()
    robot = make_robot(a, cfg, cfg.demo_contact_xyz_m, None)
    seen_sign_bit = False
    try:
        connect_and_hold(robot)
        print("Torque ON, holding. Push the elbow gently up, then down. Ctrl+C to stop early.")
        t_end = time.time() + a.seconds
        while time.time() < t_end:
            raw = robot.bus.sync_read("Present_Current")
            parts = []
            for j in JOINTS:
                r = int(raw[j])
                seen_sign_bit |= r >= 32768
                parts.append(f"{j}: raw={r:6d} decoded={decode_present_current(r):6d}")
            print(" | ".join(parts))
            time.sleep(0.25)
    finally:
        safe_shutdown(robot)
    print("\nSign bit seen:", "YES (decoding needed, already handled)" if seen_sign_bit else "no (raw values stayed below 32768)")


if __name__ == "__main__":
    main()
