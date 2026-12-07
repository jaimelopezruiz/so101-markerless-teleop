"""Shared helpers: repo-root import path, joint maps, FK, clocks."""
from __future__ import annotations

import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from bridge import bridge                      # noqa: E402  (M, Blist, limits, maps, to_action)
from kinematics.core import FKinBody           # noqa: E402

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = ARM_JOINTS + ["gripper"]


def deg_to_urdf_rad(deg5) -> np.ndarray:
    """Inverse of bridge.RobotArm.to_action's map (same as tests/joint_check.py)."""
    return np.radians((np.asarray(deg5, float) - bridge.JOINT_OFFSET) / bridge.JOINT_SIGN)


def theta_to_action(theta_rad, gripper: float) -> dict:
    """URDF radians -> lerobot degrees action dict, via the repo's own to_action."""
    a = bridge.RobotArm.to_action(np.asarray(theta_rad, float))
    a = {k: float(v) for k, v in a.items()}
    a["gripper.pos"] = float(gripper)
    return a


def action_to_deg5(action: dict) -> np.ndarray:
    return np.array([action[f"{j}.pos"] for j in ARM_JOINTS], float)


def fk_xyz(theta_rad) -> np.ndarray:
    return FKinBody(bridge.M, bridge.Blist, np.asarray(theta_rad, float))[:3, 3].copy()


def fk_xyz_from_deg(deg5) -> np.ndarray:
    return fk_xyz(deg_to_urdf_rad(deg5))


def decode_present_current(raw) -> int:
    """Present_Current raw 16-bit register -> signed counts. Sign-magnitude, sign in bit 15,
    magnitude in the low 15 bits, as Feetech's SMS_STS ReadCurrent does. lerobot 0.5.1 does NOT
    decode this register (it is absent from STS_SMS_SERIES_ENCODINGS_TABLE), so a reverse current
    would otherwise arrive as >= 32768 counts. Same convention as lerobot's decode_sign_magnitude(raw, 15)."""
    raw = int(raw)
    mag = raw & 0x7FFF
    return -mag if (raw >> 15) & 1 else mag


PARK_ACTION_GRIPPER0 = theta_to_action(bridge.THETALIST_PARK, 0.0)


class RealClock:
    def time(self) -> float:
        return time.perf_counter()

    def sleep(self, dt: float) -> None:
        if dt > 0:
            time.sleep(dt)


class VirtualClock:
    """Dry-run clock: sleep() and fake bus latency advance simulated time only."""

    def __init__(self) -> None:
        self.t = 0.0

    def time(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, dt)
