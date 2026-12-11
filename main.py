"""Live teleop harness: MarkerlessTeleop.get_action() -> SO101Follower.send_action().

The single live entry point (PLAN T3 V5). It drives the arm through the same
MarkerlessTeleop that lerobot-record uses, with this loop standing in for the
record loop: it owns the follower, the closed-loop ramps to PARK (before teleop
and on exit), the overlay window and the loop pacing. Arm-length calibration
and the ready-pose gate live in the teleop. What to check on the arm:
  - no first-tick jump (arm holds PARK until the gate arms)
  - hold-last on occlusion / low visibility
  - tracks the operator once armed

Needs the arm connected AND a webcam. Not part of the offline suite.
Run:  python main.py                            ('q' in the window, or Ctrl+C, to stop)
      python main.py --control-law velocity     # T3 A/B
      python main.py --camera-index 1 --port COM5
      (--camera-index and --port default to CAMERA_INDEX and PORT below; find the
      camera index with python -m tests.camera_probe)
"""
import argparse
import time

import cv2
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from bridge import bridge
from lerobot_teleoperator_markerless import MarkerlessTeleop, MarkerlessTeleopConfig

PORT = "COM3"                 # find with lerobot's find_port utility
ROBOT_ID = "jlo"              # must match the id set when calibrating the arm
CAMERA_INDEX = 0
# lerobot safety clamp: per joint, each sent goal is limited to within this many
# degrees of the PRESENT position read from the servo. Rationale (from the old
# standalone main.py): under the position law, folding is the largest
# reconfiguration (~44 deg of elbow travel), so at 10 deg it folds in ~5 frames
# while still bounding a runaway jump (perception glitch, IK basin jump).
# Under the velocity law, velocity_step already bounds single-tick steps to
# <= 8.4 deg with a 0.12 s accel ramp, so M=10 choked normal fast moves (16.9%
# clamped at P=16, 3.2% even at P=32); raising to 20.0 eliminated clamping
# completely (0.0% across 1605 live ticks; agent-tickets/decisions.md D7.8).
MAX_RELATIVE_TARGET = 10.0          # float! position-law default (an int raises TypeError)
MAX_RELATIVE_TARGET_VELOCITY = 20.0 # float! velocity-law default (D7.8)
# Pitch-joint proportional gain (D7.7): lerobot's configure() writes P=16 on
# every connect. Under velocity mode, raising P to 32 on the three pitch joints
# (shoulder_lift, elbow_flex, wrist_flex) cut tracking lag ~195 -> 105 ms and
# halved lead with zero shaking (5V 4A supply); pan, wrist_roll and gripper stay
# at 16. Always restored to 16 on exit.
PITCH_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
LEROBOT_DEFAULT_P = 16
PITCH_P_VELOCITY = 32
DT = 1 / 30                   # control tick; must match MarkerlessTeleopConfig.nominal_fps
STARTUP_STEP_DEG = 5.0


def set_pitch_p(follower, p_gain: int) -> None:
    """Write P_Coefficient on PITCH_JOINTS only while the arm rests at PARK.
    Disables torque briefly (as lerobot's configure() does) and writes the
    current present position as goal before torque re-enables so the arm does
    not twitch."""
    p_gain = int(p_gain)
    current = [int(follower.bus.read("P_Coefficient", j)) for j in PITCH_JOINTS]
    if all(v == p_gain for v in current):
        return
    with follower.bus.torque_disabled():
        for j in PITCH_JOINTS:
            follower.bus.write("P_Coefficient", j, p_gain)
        present = follower.get_observation()
        follower.send_action({k: v for k, v in present.items() if k.endswith(".pos")})


def ramp_to(follower, target_pose: dict, step_deg: float = STARTUP_STEP_DEG,
            dt: float = DT, tol: float = 1.0, max_steps: int = 400) -> None:
    """Closed-loop synchronized ramp: re-read present position each step, move
    the largest-gap joint by step_deg and the rest by the same fraction, so they
    arrive together without tripping the clamp."""
    for _ in range(max_steps):
        present = follower.get_observation()
        gaps = {k: target_pose[k] - present[k] for k in target_pose}
        max_gap = max(abs(g) for g in gaps.values())
        if max_gap <= tol:
            return
        ratio = min(step_deg / max_gap, 1.0)
        follower.send_action({k: present[k] + ratio * gaps[k] for k in target_pose})
        time.sleep(dt)


def _overlay(teleop, snap) -> np.ndarray:
    """Annotated camera frame + gate telemetry. Display stays on THIS (main)
    thread -- the perception thread deliberately owns no cv2 GUI.

    Unarmed, the scalar distance says how far but not which way, so split it
    into the two knobs the operator actually controls: reach (arm extension)
    and angle (hand direction).
    """
    bgr = cv2.cvtColor(snap.annotated_frame, cv2.COLOR_RGB2BGR)
    lines = []
    if teleop._armed:
        lines.append(("ARMED - teleop live", (0, 255, 0)))
    elif teleop._last_xz is None:
        lines.append(("holding PARK | no valid landmarks yet", (0, 165, 255)))
    else:
        dist = float(np.linalg.norm(np.array(teleop._last_xz) - teleop.arm.park_xz))
        r_now, a_now = teleop.arm.polar(teleop._last_xz)
        r_park, a_park = teleop.arm.polar(teleop.arm.park_xz)
        lines.append((
            f"holding PARK | {dist * 100:5.1f} cm from ready "
            f"(need <{teleop.config.gate_eps * 100:.1f}) | "
            f"{teleop._ready_count}/{teleop.config.gate_n_frames}",
            (0, 165, 255),
        ))
        # Actionable deltas: which way to move, not just how far off.
        reach_hint = "extend" if r_now < r_park else "fold"
        angle_hint = "raise" if a_now < a_park else "lower"
        lines.append((
            f"reach {r_now * 100:5.1f} -> {r_park * 100:.1f} cm  ({reach_hint} arm)",
            (255, 255, 255),
        ))
        lines.append((
            f"angle {a_now:+6.1f} -> {a_park:+.1f} deg  ({angle_hint} hand)",
            (255, 255, 255),
        ))
    for i, (text, colour) in enumerate(lines):
        cv2.putText(bgr, text, (10, 30 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    return bgr


def run(control_law: str = "position", camera_index: int = CAMERA_INDEX,
        port: str = PORT, max_relative_target: float | None = None,
        pitch_p: int | None = None) -> None:
    if max_relative_target is None:
        max_relative_target = (MAX_RELATIVE_TARGET_VELOCITY if control_law == "velocity"
                               else MAX_RELATIVE_TARGET)
    if pitch_p is None:
        pitch_p = PITCH_P_VELOCITY if control_law == "velocity" else LEROBOT_DEFAULT_P
    max_relative_target = float(max_relative_target)
    pitch_p = int(pitch_p)

    follower = SO101Follower(SO101FollowerConfig(
        port=port, id=ROBOT_ID, use_degrees=True,
        max_relative_target=max_relative_target,
    ))
    teleop = MarkerlessTeleop(MarkerlessTeleopConfig(camera_index=camera_index,
                                                     control_law=control_law))
    print(f"control_law={control_law} camera_index={camera_index} port={port} "
          f"max_relative_target={max_relative_target:g} pitch_p={pitch_p}")

    follower.connect(calibrate=False)
    p_modified = False
    try:
        teleop.connect()          # starts perception, then blocks for arm-length calibration
        # Ramp to PARK before any teleop action: theta_prev is seeded to PARK, so
        # the first get_action() then commands the pose the arm is already in.
        ramp_to(follower, teleop.arm.to_action(bridge.THETALIST_PARK))
        if pitch_p != LEROBOT_DEFAULT_P:
            set_pitch_p(follower, pitch_p)
            p_modified = True
        print("ready -- bring your hand to the ready pose to arm ('q' to quit)")

        while True:
            loop_t0 = time.perf_counter()
            follower.send_action(teleop.get_action())
            snap = teleop.perception.latest()
            if snap is not None and snap.annotated_frame is not None:
                cv2.imshow("markerless teleop", _overlay(teleop, snap))
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
            # Subtract the work already done this tick, the way lerobot's record
            # loop paces itself. A bare sleep(DT) made the true period
            # DT + get_action + send_action + imshow + waitKey, so this harness
            # ran slow and its rate drifted with however long a frame took to
            # draw. That is fine for a hold-last controller and not fine for one
            # that integrates against dt.
            time.sleep(max(0.0, DT - (time.perf_counter() - loop_t0)))
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        cv2.destroyAllWindows()
        teleop.disconnect()
        parked = False
        try:
            ramp_to(follower, teleop.arm.to_action(bridge.THETALIST_PARK))
            parked = True
        except ConnectionError:
            print("could not park arm: connection lost.")
        if p_modified and parked:
            try:
                set_pitch_p(follower, LEROBOT_DEFAULT_P)
            except Exception as exc:
                print(f"could not restore pitch P={LEROBOT_DEFAULT_P}: {exc}")
        elif p_modified:
            print(f"skipping P={LEROBOT_DEFAULT_P} restore (not parked); next lerobot connect resets P=16.")
        follower.disconnect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="hardware teleop harness (see module docstring)")
    ap.add_argument("--control-law", choices=("position", "velocity"), default="position",
                    help="PLAN T3 A/B flag (default: position, the pre-T3 path)")
    ap.add_argument("--camera-index", type=int, default=CAMERA_INDEX,
                    help=f"webcam index for perception (default: CAMERA_INDEX = {CAMERA_INDEX})")
    ap.add_argument("--port", default=PORT,
                    help=f"follower arm serial port (default: PORT = {PORT})")
    ap.add_argument("--max-relative-target", type=float, default=None,
                    help="override lerobot clamp deg (default: 10.0 position, 20.0 velocity)")
    ap.add_argument("--pitch-p", type=int, default=None,
                    help="override P_Coefficient on lift/elbow/wrist_flex (default: 16 position, 32 velocity)")
    args = ap.parse_args()
    run(args.control_law, camera_index=args.camera_index, port=args.port,
        max_relative_target=args.max_relative_target, pitch_p=args.pitch_p)
