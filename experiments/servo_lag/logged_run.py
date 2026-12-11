"""Logged hardware run for the servo tracking lag question (agent-tickets/decisions.md D7.5, D7.6).

Run from the repo root on Windows with the .venv active (see RUNBOOK.md for the full order):

    python -m experiments.servo_lag.logged_run --dump-registers
    python -m experiments.servo_lag.logged_run --mode scripted --p-gain 16 --max-relative-target 10
    python -m experiments.servo_lag.logged_run --mode teleop   --p-gain 32 --max-relative-target 10

Modes
  --dump-registers  read-only register dump on all six servos, no motion, then exit. Opens the
                    bus only (robot.bus.connect(handshake=False)); robot.connect() is NOT called
                    because lerobot's configure() writes registers on every connect. Every bus
                    write is blocked by a guard while the dump runs; torque state is read before
                    and after and must match.
  scripted          a fixed reach-and-reverse target schedule (SCRIPT below) driven through the real
                    T3 law, bridge.RobotArm.velocity_step, with the teleop's own velocity parameters
                    (MarkerlessTeleopConfig defaults: set C caps, kp, k0, null cap, accel ramp,
                    dt_max). Same schedule every run, so P=16/32 x M=10/20 are comparable.
  teleop            the main.py loop (MarkerlessTeleop, calibration, closed-loop ramps, ready-pose
                    gate, overlay window, work-subtracting pacing at main.DT) with logging added.

Gains (D7.5): --p-gain is written to P_Coefficient on shoulder_lift, elbow_flex and wrist_flex only,
AFTER connect (lerobot's configure() writes P=16 on every connect), with torque briefly disabled
while the arm rests at PARK, as experiments/rai_offset_compliance/run_trial.set_gains does. I and D
are read back, never written. shoulder_pan, wrist_roll and gripper keep lerobot's P=16. P=16 is
restored on the three joints on every exit path before disconnect.

Safety, on every exit path (normal end, 'q', Ctrl+C, exception, current/temperature abort):
  1. closed-loop ramp to PARK with main.py's policy (re-read present, move the largest-gap joint by
     main.STARTUP_STEP_DEG, the rest by the same fraction, sleep main.DT, tolerance 1 deg, 400
     steps), with the current check still active;
  2. if that ramp fails, trips, is interrupted (a second Ctrl+C) or ends away from PARK, torque is
     disabled on every motor (rai run_trial.emergency_disable_torque) and the arm goes limp: support it;
  3. P=16 restored on the pitch joints (at PARK with torque briefly off, or with torque already off);
  4. disconnect (lerobot disables torque, the arm rests limp at PARK).
  Abort limits are the RAI experiment's defaults (ExperimentConfig): |Present_Current| above
  current_limit_mA (1200) on any of the five arm joints for current_abort_consecutive (2)
  consecutive ticks, or any Present_Temperature at or above temp_limit_c (55). The park ramp after
  an abort keeps the current check and skips the temperature check (a hot servo still parks rather
  than drops).

Logging (one CSV row per tick, plus a JSON header written at start and rewritten at the end):
  cmd_<j>   computed_action: the action handed to send_action (teleop.get_action() or
            RobotArm.to_action(theta_prev) after velocity_step).
  sent_<j>  send_action's return value (the goal actually written, after max_relative_target).
  pos_<j>   Present_Position as read BY lerobot inside send_action for the clamp (pos_src
            "clamp_read"). The read is captured by wrapping robot.bus.sync_read on this robot
            instance (no extra bus traffic, lerobot untouched). If no such read happened on a tick,
            the script reads Present_Position right after send_action (pos_src "post_read").
            t_pos is the time of that read.
  load_<j>  Present_Load raw (0.1 % duty, signed; lerobot decodes the bit-10 sign), every tick.
  cur_mA_<j> Present_Current, sign-magnitude decoded (bit 15), x 6.5 mA, every tick (it feeds the
            abort check).
  volt_V_<j>, temp_<j>  Present_Voltage (V) and Present_Temperature (C), throttled to one read each
            every AUX_PERIOD_S (aux=1 on those ticks, blank otherwise).
  dt        measured control period (the dt the velocity law integrated with; None -> blank on the
            first tick); send_ms, reads_ms, work_ms: time inside send_action, inside the extra reads,
            and the whole tick before the pacing sleep.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.rai_offset_compliance import run_trial as rai                      # noqa: E402
from experiments.rai_offset_compliance.common import (ALL_JOINTS, ARM_JOINTS,      # noqa: E402
                                                      RealClock, bridge, decode_present_current)
from experiments.rai_offset_compliance.config import CURRENT_LSB_MA, ExperimentConfig  # noqa: E402

# ---------------------------------------------------------------- settled constants
PITCH_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")      # D7.5: --p-gain goes here only
LEROBOT_P, LEROBOT_I, LEROBOT_D = 16, 0, 32                        # what configure() writes on connect
P_CHOICES = (16, 24, 32)

_RAI_CFG = ExperimentConfig()                                       # RAI defaults, reused as-is
CURRENT_LIMIT_MA = float(_RAI_CFG.current_limit_mA)                 # 1200
CURRENT_ABORT_CONSECUTIVE = int(_RAI_CFG.current_abort_consecutive) # 2
TEMP_LIMIT_C = float(_RAI_CFG.temp_limit_c)                         # 55

AUX_PERIOD_S = 0.25          # Present_Voltage + Present_Temperature: 4 Hz (D7.5: about 2-5 Hz)
RAMP_TOL_DEG = 1.0           # main.ramp_to defaults
RAMP_MAX_STEPS = 400

DEFAULT_OUT = os.path.join("outputs", "servo_lag")   # gitignored (outputs/)

# Scripted schedule: (segment, target, duration s). Targets are task-space (x, z) points on the
# teleop's mapped annulus about bridge.WS_CENTER: radius in [WS_RMIN, MAP_RMAX] = [0.165, 0.32] m.
# "P" is FKinBody(PARK)'s (x, z), the point the teleop's ready-pose gate arms at, so the law starts
# exactly as live teleop does (theta_prev seeded at PARK). Offline, with ideal tracking, this
# schedule keeps every joint at least 5.4 deg inside the URDF limits after it leaves PARK and the
# end-effector frame at z >= 0.095 m after the first reach; the elbow reaches its 126.6 deg/s cap
# on the first reach. The *_out segments are cut short so the target reverses while the joints
# are still moving: those are the reversal events the analyser measures coast on.
SCRIPT_TARGETS_POLAR = {          # name: (radius m, angle deg above horizontal about WS_CENTER)
    "A": (0.26, 40.0),            # up and forward: x 0.269, z 0.347
    "D": (0.22, -20.0),           # forward and low: x 0.277, z 0.105
}
SCRIPT = (
    ("settle", "P", 1.0),
    ("reach_A", "A", 3.0),        # big lift/elbow move out of the fold (elbow at its cap)
    ("to_D", "D", 3.0),
    ("to_A", "A", 3.0),
    ("rev1_out", "D", 0.5),       # heads for D ...
    ("rev1_back", "A", 3.0),      # ... and reverses to A while moving
    ("to_D2", "D", 3.0),
    ("rev2_out", "A", 0.5),       # heads for A ...
    ("rev2_back", "D", 3.0),      # ... and reverses to D while moving
)
REVERSAL_SEGMENTS = ("rev1_back", "rev2_back")

DUMP_REGISTERS = (
    # asked for in D7.6 / brief question 10
    "Goal_Velocity", "Acceleration", "Torque_Limit", "Max_Torque_Limit",
    "CW_Dead_Zone", "CCW_Dead_Zone", "Minimum_Startup_Force",
    "P_Coefficient", "D_Coefficient", "I_Coefficient",
    "Firmware_Major_Version", "Firmware_Minor_Version", "Model_Number", "Present_Voltage",
    # read-only context for interpreting them
    "Torque_Enable", "Operating_Mode", "Maximum_Acceleration", "Protection_Current",
    "Overload_Torque", "Max_Temperature_Limit", "Present_Temperature",
)

BASE_COLS = ["t", "tick", "phase", "seg_t", "target_x", "target_z", "armed", "frame_id",
             "vel_skipped", "s_task", "s_acc", "dt", "send_ms", "reads_ms", "work_ms", "t_pos",
             "pos_src", "aux"]
JOINT_GROUPS = ["cmd", "sent", "pos", "load", "cur_mA", "qd_cmd", "volt_V", "temp"]
UNITS = {
    "t": "s since run start, tick start", "seg_t": "s since segment start (scripted)",
    "target_x/target_z": "m, task-space target handed to velocity_step (scripted; teleop: last mapped target)",
    "armed": "teleop ready-pose gate armed (1/0); scripted 1 during the schedule",
    "dt": "s, measured control period used by the law (blank = first tick)",
    "send_ms/reads_ms/work_ms": "ms: send_action (clamp read + goal write), extra reads (load, current, aux), whole tick before the pacing sleep",
    "t_pos": "s, time of the Present_Position read that pos_<j> holds",
    "cmd/sent/pos": "lerobot degrees (gripper 0-100)",
    "load": "Present_Load raw, 0.1 % duty, signed",
    "cur_mA": f"Present_Current sign-magnitude decoded x {CURRENT_LSB_MA} mA",
    "qd_cmd": "deg/s, velocity law's commanded joint velocity (RobotArm.qdot_prev); blank when the law did not run",
    "volt_V": "V (Present_Voltage / 10), aux ticks only", "temp": "deg C, aux ticks only",
}


def columns() -> list:
    c = list(BASE_COLS)
    for g in JOINT_GROUPS:
        c += [f"{g}_{j}" for j in ALL_JOINTS]
    return c


class SafetyAbort(rai.SafetyAbort):
    pass


# ---------------------------------------------------------------- small helpers
def git_info() -> dict:
    out = {"head": None, "dirty_tracked": None}
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["head"] = r.stdout.strip()
        r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                           capture_output=True, text=True, timeout=20)
        if r.returncode == 0:
            out["dirty_tracked"] = [ln for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as e:                       # git missing, OneDrive lock: fall back to .git/HEAD
        out["error"] = f"{type(e).__name__}: {e}"
    if out["head"] is None:
        try:
            head = open(os.path.join(REPO_ROOT, ".git", "HEAD")).read().strip()
            if head.startswith("ref: "):
                ref = head[5:]
                p = os.path.join(REPO_ROOT, ".git", *ref.split("/"))
                out["head"] = open(p).read().strip() if os.path.exists(p) else head
            else:
                out["head"] = head
        except Exception as e:
            out["error_head_file"] = f"{type(e).__name__}: {e}"
    return out


def lerobot_version():
    try:
        import importlib.metadata as im
        return im.version("lerobot")
    except Exception:
        return None


def target_xz(name: str, park_xz) -> tuple:
    if name == "P":
        return float(park_xz[0]), float(park_xz[1])
    r, a = SCRIPT_TARGETS_POLAR[name]
    return (float(bridge.WS_CENTER[0] + r * math.cos(math.radians(a))),
            float(bridge.WS_CENTER[1] + r * math.sin(math.radians(a))))


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "" if not math.isfinite(f) else f"{f:.7g}"


def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def park_action() -> dict:
    """Same PARK target main.py ramps to: teleop.arm.to_action(THETALIST_PARK) (gripper 0)."""
    return {k: float(v) for k, v in bridge.RobotArm.to_action(bridge.THETALIST_PARK).items()}


def velocity_kwargs(cfg) -> dict:
    """Velocity-law parameters exactly as MarkerlessTeleop.__init__ builds them from its config."""
    return dict(
        dt_max=cfg.dt_max_factor / cfg.nominal_fps,
        kp=cfg.vel_kp,
        k0=cfg.vel_k0,
        v_max=np.radians(np.asarray(cfg.vel_max_dps, dtype=float)),
        null_cap=float(np.radians(cfg.vel_null_cap_dps)),
        accel_ramp_s=cfg.vel_accel_ramp_s,
    )


# ---------------------------------------------------------------- registers (read-only)
def read_registers(robot, names=DUMP_REGISTERS) -> dict:
    """Per-motor raw register values via bus.read(normalize=False). Never writes. A register
    missing from lerobot's table or a failed read is recorded as a string, not raised."""
    out = {}
    for j in ALL_JOINTS:
        row = {}
        for name in names:
            try:
                row[name] = int(robot.bus.read(name, j, normalize=False, num_retry=2))
            except KeyError as e:
                row[name] = f"not in lerobot table ({e})"
            except Exception as e:
                row[name] = f"read failed ({type(e).__name__}: {e})"
        out[j] = row
    return out


class _WriteGuard:
    """While active, any bus write raises: the dump is provably read-only on the software side."""
    WRITERS = ("write", "sync_write", "enable_torque", "disable_torque", "write_calibration")

    def __init__(self, bus):
        self.bus = bus
        self.saved = {}

    def __enter__(self):
        for name in self.WRITERS:
            if hasattr(self.bus, name):
                self.saved[name] = self.bus.__dict__.get(name)

                def blocked(*a, _n=name, **k):
                    raise RuntimeError(f"register dump is read-only: bus.{_n} blocked")
                setattr(self.bus, name, blocked)
        return self

    def __exit__(self, *exc):
        for name, prev in self.saved.items():
            if prev is None:
                try:
                    delattr(self.bus, name)
                except AttributeError:
                    pass
            else:
                setattr(self.bus, name, prev)
        return False


def dump_registers(robot, out_dir: str, log=print) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"{stamp}_registers.json")
    meta = {"kind": "register_dump", "started_utc": datetime.now(timezone.utc).isoformat(),
            "git": git_info(), "lerobot_version": lerobot_version(), "host": platform.node(),
            "platform": platform.platform(), "python": sys.version.split()[0],
            "note": ("Raw register values (bus.read normalize=False). Bus opened with handshake=False; "
                     "robot.connect() not called (its configure() writes registers). Writes blocked "
                     "by a guard. Values are whatever the servos hold now: lerobot's connect writes "
                     "P=16/I=0/D=32, Acceleration=254, Maximum_Acceleration=254 and the gripper limits, "
                     "and SRAM registers reset at power-up."),
            "registers": DUMP_REGISTERS}
    robot.bus.connect(handshake=False)
    try:
        with _WriteGuard(robot.bus):
            before = {j: robot.bus.read("Torque_Enable", j, normalize=False, num_retry=2) for j in ALL_JOINTS}
            meta["values"] = read_registers(robot)
            after = {j: robot.bus.read("Torque_Enable", j, normalize=False, num_retry=2) for j in ALL_JOINTS}
        meta["torque_enable_before"] = {j: int(v) for j, v in before.items()}
        meta["torque_enable_after"] = {j: int(v) for j, v in after.items()}
        meta["torque_state_unchanged"] = meta["torque_enable_before"] == meta["torque_enable_after"]
    finally:
        robot.bus.disconnect(disable_torque=False)      # leave torque exactly as found
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=_json_default)
    # console table
    w = max(len(n) for n in DUMP_REGISTERS)
    log(f"{'register':<{w}} " + " ".join(f"{j[:12]:>12}" for j in ALL_JOINTS))
    for n in DUMP_REGISTERS:
        vals = []
        for j in ALL_JOINTS:
            v = meta["values"][j][n]
            vals.append(f"{v:>12}" if isinstance(v, int) else f"{'n/a':>12}")
        log(f"{n:<{w}} " + " ".join(vals))
    bad = {(j, n): v for j in ALL_JOINTS for n, v in meta["values"][j].items() if not isinstance(v, int)}
    for (j, n), v in bad.items():
        log(f"  {j}.{n}: {v}")
    log(f"torque state unchanged: {meta['torque_state_unchanged']}  -> {path}")
    meta["path"] = path
    return meta


# ---------------------------------------------------------------- gains
def read_pid(robot, joints=ALL_JOINTS) -> dict:
    return {j: {"P": int(robot.bus.read("P_Coefficient", j)), "I": int(robot.bus.read("I_Coefficient", j)),
                "D": int(robot.bus.read("D_Coefficient", j))} for j in joints}


def set_pitch_p(robot, p: int, *, torque_already_off: bool = False, log=print) -> dict:
    """Write P_Coefficient=p on PITCH_JOINTS only. Same pattern as rai run_trial.set_gains: skip when
    the registers already hold p; otherwise refuse unless the arm is at PARK, then write with torque
    disabled (as lerobot's configure() does) and set goal = present before torque comes back. I and
    D are only read back. Returns the read-back of all six motors."""
    p = int(p)
    rb = read_pid(robot, PITCH_JOINTS)
    if not all(rb[j]["P"] == p for j in PITCH_JOINTS):
        if torque_already_off:
            for j in PITCH_JOINTS:
                robot.bus.write("P_Coefficient", j, p)
        else:
            if not rai.at_park(robot):
                raise rai.PreflightRefusal("Refusing to disable torque to write P: the arm is not at PARK. "
                                           + rai.park_gap_report(robot))
            with robot.bus.torque_disabled():
                for j in PITCH_JOINTS:
                    robot.bus.write("P_Coefficient", j, p)
                robot.send_action({f"{j}.pos": v for j, v in rai.read_pos(robot).items()})
    rb_all = read_pid(robot)
    if not all(rb_all[j]["P"] == p for j in PITCH_JOINTS):
        raise RuntimeError(f"P read-back mismatch: wanted {p} on {PITCH_JOINTS}, got {rb_all}")
    odd = {j: v for j, v in rb_all.items() if (v["I"], v["D"]) != (LEROBOT_I, LEROBOT_D)
           or (j not in PITCH_JOINTS and v["P"] != LEROBOT_P)}
    if odd:
        log(f"NOTE: registers differ from lerobot's connect values (not written by this script): {odd}")
    return rb_all


# ---------------------------------------------------------------- monitor + logger
class Monitor:
    """RAI SafetyMonitor's rule on this script's throttled reads: |current| of the five arm joints
    above CURRENT_LIMIT_MA for CURRENT_ABORT_CONSECUTIVE consecutive ticks, or the last temperature
    read at or above TEMP_LIMIT_C (skipped when check_temp is False, i.e. during the exit park ramp)."""

    def __init__(self):
        self.over_cnt = 0
        self.temps = np.full(6, np.nan)
        self.check_temp = True
        self.peak_cur = np.zeros(6)
        self.peak_temp = np.full(6, np.nan)
        self.min_volt = np.full(6, np.nan)

    def check(self, cur_mA: np.ndarray):
        mag = np.abs(cur_mA[:5])
        self.peak_cur = np.maximum(self.peak_cur, np.abs(cur_mA))
        if np.any(mag > CURRENT_LIMIT_MA):
            self.over_cnt += 1
            if self.over_cnt >= CURRENT_ABORT_CONSECUTIVE:
                j = ARM_JOINTS[int(np.argmax(mag))]
                return f"current {mag.max():.0f} mA on {j} > limit {CURRENT_LIMIT_MA:.0f} mA"
        else:
            self.over_cnt = 0
        if self.check_temp and np.any(np.isfinite(self.temps)) and np.nanmax(self.temps) >= TEMP_LIMIT_C:
            j = ALL_JOINTS[int(np.nanargmax(self.temps))]
            return f"temperature {np.nanmax(self.temps):.0f} C on {j} >= limit {TEMP_LIMIT_C:.0f} C"
        return None


class RunLogger:
    """Owns the per-tick bus traffic (send_action + reads), the safety check and the CSV."""

    def __init__(self, robot, clock, csv_path: str, log=print):
        self.robot = robot
        self.clock = clock
        self.log = log
        self.mon = Monitor()
        self.t0 = clock.time()          # reset by start(); set here so an early exit can still log its park ramp
        self.n = 0
        self.last_aux_t = -np.inf
        self.last_tick_t = None
        self._pos_cache = None
        self._pending = None
        self.cols = columns()
        self.fh = open(csv_path, "w", newline="")
        self.w = csv.writer(self.fh)
        self.w.writerow(self.cols)
        self._install_spy()

    def _install_spy(self):
        """Capture the Present_Position read lerobot's send_action makes for the clamp. Wraps the
        bound method on THIS bus instance only; arguments and return value pass through unchanged."""
        bus = self.robot.bus
        orig = bus.sync_read
        logger = self

        def sync_read_spy(data_name, *args, **kwargs):
            out = orig(data_name, *args, **kwargs)
            if data_name == "Present_Position":
                logger._pos_cache = (dict(out), logger.clock.time())
            return out
        bus.sync_read = sync_read_spy
        self._orig_sync_read = orig

    def start(self):
        self.t0 = self.clock.time()

    def rel(self, t):
        return t - self.t0

    def tick(self, phase: str, computed: dict, *, t_tick: float, dt=None, seg_t=np.nan,
             target=(np.nan, np.nan), armed=np.nan, frame_id=np.nan, vel_diag=None, qd_deg=None):
        """send_action(computed) + reads + safety check. Builds the row; finish() writes it."""
        robot = self.robot
        if dt is None and self.last_tick_t is not None and phase.startswith("ramp"):
            dt = t_tick - self.last_tick_t
        self.last_tick_t = t_tick
        self._pos_cache = None
        ts0 = self.clock.time()
        sent = robot.send_action(computed)
        ts1 = self.clock.time()
        if self._pos_cache is not None:
            pos, t_pos = self._pos_cache
            src = "clamp_read"
        else:
            pos = robot.bus.sync_read("Present_Position")
            t_pos = self.clock.time()
            src = "post_read"
        tr0 = self.clock.time()
        load = robot.bus.sync_read("Present_Load")
        raw_cur = robot.bus.sync_read("Present_Current")
        cur = np.array([decode_present_current(raw_cur[j]) * CURRENT_LSB_MA for j in ALL_JOINTS], float)
        volt = np.full(6, np.nan)
        temp = np.full(6, np.nan)
        aux = 0
        if tr0 - self.last_aux_t >= AUX_PERIOD_S:
            vv = robot.bus.sync_read("Present_Voltage")
            tt = robot.bus.sync_read("Present_Temperature")
            volt = np.array([vv[j] / 10.0 for j in ALL_JOINTS], float)
            temp = np.array([tt[j] for j in ALL_JOINTS], float)
            self.mon.temps = temp.copy()
            self.mon.peak_temp = np.fmax(self.mon.peak_temp, temp)
            self.mon.min_volt = np.fmin(self.mon.min_volt, volt)
            self.last_aux_t = tr0
            aux = 1
        tr1 = self.clock.time()
        d = vel_diag or {}
        qd = np.full(6, np.nan)
        if qd_deg is not None:
            qd[:5] = qd_deg
        row = {"t": self.rel(t_tick), "tick": self.n, "phase": phase, "seg_t": seg_t,
               "target_x": target[0], "target_z": target[1], "armed": armed, "frame_id": frame_id,
               "vel_skipped": (np.nan if not d else int(bool(d.get("skipped", False)))),
               "s_task": d.get("s_task", np.nan), "s_acc": d.get("s_acc", np.nan),
               "dt": dt, "send_ms": (ts1 - ts0) * 1e3, "reads_ms": (tr1 - tr0) * 1e3, "work_ms": np.nan,
               "t_pos": self.rel(t_pos), "pos_src": src, "aux": aux}
        for i, j in enumerate(ALL_JOINTS):
            k = f"{j}.pos"
            row[f"cmd_{j}"] = computed.get(k, np.nan)
            row[f"sent_{j}"] = sent.get(k, np.nan)
            row[f"pos_{j}"] = pos.get(j, np.nan)
            row[f"load_{j}"] = load.get(j, np.nan)
            row[f"cur_mA_{j}"] = cur[i]
            row[f"qd_cmd_{j}"] = qd[i]
            row[f"volt_V_{j}"] = volt[i]
            row[f"temp_{j}"] = temp[i]
        self._pending = (row, t_tick)
        self.n += 1
        reason = self.mon.check(cur)
        if reason:
            self.finish()
            raise SafetyAbort(reason)
        return sent

    def finish(self):
        """Write the pending row with work_ms = tick start to now (call just before the pacing sleep)."""
        if self._pending is None:
            return
        row, t_tick = self._pending
        row["work_ms"] = (self.clock.time() - t_tick) * 1e3
        self.w.writerow([_fmt(row[c]) for c in self.cols])
        self._pending = None
        if self.n % 30 == 0:
            self.fh.flush()

    def close(self):
        try:
            self.finish()
        finally:
            self.fh.flush()
            self.fh.close()


# ---------------------------------------------------------------- motion primitives
def ramp_to(lg: RunLogger, target: dict, phase: str, *, step_deg: float, dt: float,
            tol: float = RAMP_TOL_DEG, max_steps: int = RAMP_MAX_STEPS) -> float:
    """main.ramp_to's closed-loop synchronized ramp, every step logged and safety-checked.
    Returns the largest remaining gap (deg, gripper included, as main.py computes it)."""
    robot, clock = lg.robot, lg.clock
    max_gap = float("inf")
    for _ in range(max_steps):
        t_tick = clock.time()
        present = robot.get_observation()
        gaps = {k: target[k] - present[k] for k in target}
        max_gap = max(abs(g) for g in gaps.values())
        if max_gap <= tol:
            return float(max_gap)
        ratio = min(step_deg / max_gap, 1.0)
        lg.tick(phase, {k: present[k] + ratio * gaps[k] for k in target}, t_tick=t_tick)
        lg.finish()
        clock.sleep(dt)
    present = robot.get_observation()
    return float(max(abs(target[k] - present[k]) for k in target))


def run_scripted(lg: RunLogger, arm, vel_kwargs: dict, DT: float, log=print) -> None:
    clock = lg.clock
    last_tick = None
    for seg, tname, dur in SCRIPT:
        x, z = target_xz(tname, arm.park_xz)
        log(f"[scripted] {seg}: target {tname} ({x:.3f}, {z:.3f}) for {dur:.1f} s")
        seg_t0 = clock.time()
        while True:
            t_tick = clock.time()
            if t_tick - seg_t0 >= dur:
                break
            dt = None if last_tick is None else t_tick - last_tick
            last_tick = t_tick
            arm.velocity_step(x, z, dt, **vel_kwargs)
            action = arm.to_action(arm.theta_prev)
            lg.tick(seg, action, t_tick=t_tick, dt=dt, seg_t=t_tick - seg_t0, target=(x, z), armed=1,
                    vel_diag=arm.vel_diag, qd_deg=np.degrees(arm.qdot_prev))
            lg.finish()
            clock.sleep(max(0.0, DT - (clock.time() - t_tick)))


def run_teleop(lg: RunLogger, teleop, live, cv2, log=print) -> str:
    """main.run's loop body with logging. Returns 'q' when the operator quits from the window."""
    clock = lg.clock
    DT = live.DT
    while True:
        t_tick = clock.time()
        action = teleop.get_action()
        armed = bool(teleop._armed)
        vd = teleop.arm.vel_diag if (teleop._velocity and armed) else None
        qd = np.degrees(teleop.arm.qdot_prev) if (teleop._velocity and armed) else None
        xz = teleop._last_xz if teleop._last_xz is not None else (np.nan, np.nan)
        lg.tick("teleop", action, t_tick=t_tick, dt=teleop._dt, target=xz, armed=int(armed),
                frame_id=teleop._last_frame_id, vel_diag=vd, qd_deg=qd)
        snap = teleop.perception.latest()
        if snap is not None and snap.annotated_frame is not None:
            cv2.imshow("markerless teleop (logged)", live._overlay(teleop, snap))
        key = cv2.waitKey(1) & 0xFF
        lg.finish()
        if key == ord("q"):
            return "q"
        clock.sleep(max(0.0, DT - (clock.time() - t_tick)))


# ---------------------------------------------------------------- the run
def make_robot(port: str, robot_id: str, max_relative_target: float):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    return SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True,
                                             max_relative_target=max_relative_target))


def loop_stats(csv_path: str, DT: float, dt_max: float, phases_prefix=("ramp",)) -> dict:
    """Pacing summary from the CSV just written (law/teleop ticks only, ramps excluded)."""
    try:
        with open(csv_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
    except Exception as e:
        return {"error": str(e)}
    rows = [r for r in rows if not r["phase"].startswith(phases_prefix)]

    def arr(name, keep=None):
        vals = [float(r[name]) if r[name] != "" else np.nan for r in rows if keep is None or keep(r)]
        return np.array(vals, float)
    dt = arr("dt")
    dt = dt[np.isfinite(dt)]
    work = arr("work_ms")
    if len(dt) == 0:
        return {"n_ticks": len(rows)}
    aux_work = arr("work_ms", lambda r: r["aux"] == "1")
    plain_work = arr("work_ms", lambda r: r["aux"] == "0")
    q = lambda a, p: float(np.nanpercentile(a, p)) if np.any(np.isfinite(a)) else None   # noqa: E731
    return {
        "n_ticks": len(rows), "rate_hz_from_median_dt": float(1.0 / np.median(dt)),
        "dt_ms_p50": q(dt * 1e3, 50), "dt_ms_p95": q(dt * 1e3, 95), "dt_ms_max": float(dt.max() * 1e3),
        "ticks_dt_over_1p2_DT": int(np.sum(dt > 1.2 * DT)), "ticks_dt_over_dt_max": int(np.sum(dt > dt_max)),
        "work_ms_p50": q(work, 50), "work_ms_p95": q(work, 95), "work_ms_max": q(work, 100),
        "ticks_work_over_DT": int(np.sum(work > DT * 1e3)),
        "work_ms_p50_aux_ticks": q(aux_work, 50), "work_ms_p50_plain_ticks": q(plain_work, 50),
        "send_ms_p50": q(arr("send_ms"), 50), "reads_ms_p50": q(arr("reads_ms"), 50),
        "reads_ms_p50_aux_ticks": q(arr("reads_ms", lambda r: r["aux"] == "1"), 50),
    }


def run(args, *, robot=None, clock=None, teleop=None, input_fn=input, log=print, live=None, cv2=None) -> dict:
    """One logged run. Injectable robot / clock / teleop / input / main module / cv2 for the offline
    test. Returns the final header dict (also written as JSON)."""
    mrt = args.max_relative_target
    if not isinstance(mrt, float) or not math.isfinite(mrt) or mrt <= 0:
        raise TypeError(f"--max-relative-target must be a positive float, got {mrt!r} "
                        "(an int raises TypeError inside lerobot's ensure_safe_goal_position)")
    if args.p_gain not in P_CHOICES:
        raise ValueError(f"--p-gain must be one of {P_CHOICES}, got {args.p_gain!r}")
    clock = clock or RealClock()
    if live is None:
        import main as live                                     # the live harness: DT, ramp step, overlay
    if args.mode == "teleop" and cv2 is None:
        import cv2                                              # noqa: F811
    from lerobot_teleoperator_markerless import MarkerlessTeleopConfig
    from bridge.bridge import validate_velocity_params

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"{stamp}_{args.mode}_P{args.p_gain}_M{mrt:g}"
    csv_path = os.path.join(args.out, stem + ".csv")
    json_path = os.path.join(args.out, stem + ".json")

    tcfg = MarkerlessTeleopConfig(camera_index=args.camera_index,
                                  control_law=(args.control_law if args.mode == "teleop" else "velocity"))
    vkw = velocity_kwargs(tcfg)
    validate_velocity_params(n_joints=5, **vkw)
    park = park_action()
    header = {
        "kind": "logged_run", "stem": stem, "status": "starting", "exit_path": None, "abort_reason": None,
        "error": None, "settings": {k: getattr(args, k) for k in vars(args)},
        "mode": args.mode, "p_gain": int(args.p_gain), "p_gain_joints": list(PITCH_JOINTS),
        "other_joints_P": LEROBOT_P, "max_relative_target": mrt,
        "max_relative_target_type": type(mrt).__name__,
        "control_law": tcfg.control_law, "DT": live.DT, "ramp": {
            "policy": "main.ramp_to (closed loop)", "step_deg": live.STARTUP_STEP_DEG,
            "tol_deg": RAMP_TOL_DEG, "max_steps": RAMP_MAX_STEPS},
        "velocity_law": {"source": "bridge.RobotArm.velocity_step with MarkerlessTeleopConfig defaults",
                         "vel_max_dps": list(tcfg.vel_max_dps), "vel_kp": tcfg.vel_kp, "vel_k0": tcfg.vel_k0,
                         "vel_null_cap_dps": tcfg.vel_null_cap_dps, "vel_accel_ramp_s": tcfg.vel_accel_ramp_s,
                         "dt_max_s": vkw["dt_max"]},
        "script": ([{"segment": s, "target": n, "duration_s": d, "target_xz_m": target_xz(n, _park_xz())}
                    for s, n, d in SCRIPT] if args.mode == "scripted" else None),
        "script_targets_polar": SCRIPT_TARGETS_POLAR if args.mode == "scripted" else None,
        "reversal_segments": list(REVERSAL_SEGMENTS) if args.mode == "scripted" else None,
        "park_action": park,
        "safety": {"current_limit_mA": CURRENT_LIMIT_MA, "current_abort_consecutive": CURRENT_ABORT_CONSECUTIVE,
                   "current_joints": ARM_JOINTS, "temp_limit_c": TEMP_LIMIT_C,
                   "source": "experiments/rai_offset_compliance/config.py ExperimentConfig defaults",
                   "park_check_deg": rai.PARK_CHECK_DEG},
        "aux_period_s": AUX_PERIOD_S,
        "present_position_source": ("pos_<j> is the Present_Position lerobot's send_action reads for the "
                                    "max_relative_target clamp, captured by wrapping robot.bus.sync_read "
                                    "(pos_src=clamp_read); post_read = an explicit read right after send_action"),
        "columns": columns(), "units": UNITS,
        "git": git_info(), "lerobot_version": lerobot_version(), "python": sys.version.split()[0],
        "host": platform.node(), "platform": platform.platform(),
        "started_utc": datetime.now(timezone.utc).isoformat(), "started_local": datetime.now().isoformat(),
        "csv": os.path.basename(csv_path),
    }

    def write_header():
        with open(json_path, "w") as fh:
            json.dump(header, fh, indent=2, default=_json_default)

    write_header()

    # ---- warnings and the go/no-go prompt, before anything touches the bus
    log(f"mode={args.mode} P={args.p_gain} on {', '.join(PITCH_JOINTS)} (others 16) "
        f"max_relative_target={mrt} port={args.port} id={args.robot_id}")
    if args.p_gain >= 24:
        log("!" * 78)
        log(f"WARNING: P={args.p_gain}. Run P=24/32 ONLY on the 5V 4A supply (decisions.md D7.4), not the "
            "5V 2A: higher P draws more transient current and can brown out the bus. Watch for "
            "shaking and heat; Ctrl+C parks the arm.")
        log("!" * 78)
    if args.mode == "scripted":
        log("The arm will move ON ITS OWN: PARK -> reach up/forward -> swing low/high with two sharp "
            "reversals -> PARK (about 20 s of motion). Clear the workspace; keep a hand near the arm.")
    try:
        input_fn("Press ENTER to connect and start (Ctrl+C to cancel) ...")
    except (KeyboardInterrupt, EOFError):
        header.update(status="cancelled", exit_path="cancelled_before_connect",
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_header()
        log("cancelled before connecting; nothing was sent to the arm.")
        return header

    robot = robot if robot is not None else make_robot(args.port, args.robot_id, mrt)
    lg = RunLogger(robot, clock, csv_path, log)
    connected = False
    reraise = None
    try:
        robot.connect(calibrate=False)          # lerobot configure(): P=16/I=0/D=32 on all six
        connected = True
        # hold where it is (rai connect_and_hold): goal = present before anything else
        obs = robot.get_observation()
        robot.send_action({k: v for k, v in obs.items() if k.endswith(".pos")})
        header["registers_after_connect"] = read_registers(robot)
        write_header()
        if args.mode == "teleop":
            if teleop is None:
                from lerobot_teleoperator_markerless import MarkerlessTeleop
                teleop = MarkerlessTeleop(tcfg)
            teleop.connect()                    # perception + blocking arm-length calibration
        lg.start()
        header["start_park_gap_deg"] = ramp_to(lg, park, "ramp_start", step_deg=live.STARTUP_STEP_DEG, dt=live.DT)
        header["gains_before"] = read_pid(robot)
        header["gains_after_write"] = set_pitch_p(robot, args.p_gain, log=log)
        header["status"] = "running"
        write_header()
        log(f"P read-back: {header['gains_after_write']}")
        if args.mode == "scripted":
            arm = bridge.RobotArm(bridge.M, bridge.Blist, bridge.limits, theta_park=bridge.THETALIST_PARK,
                                  theta_neutral=bridge.THETALIST_NEUTRAL)
            run_scripted(lg, arm, vkw, live.DT, log)
            header["exit_path"] = "normal_end"
        else:
            log("ready -- bring your hand to the ready pose to arm ('q' in the window to quit)")
            header["exit_path"] = run_teleop(lg, teleop, live, cv2, log)
        header["status"] = "ok"
    except rai.PreflightRefusal as e:
        header.update(status="refused", exit_path="preflight_refused", error=str(e))
        log(f"REFUSED: {e}")
    except SafetyAbort as e:
        header.update(status="aborted", exit_path="safety_abort", abort_reason=str(e))
        log(f"ABORT: {e}. Parking.")
    except KeyboardInterrupt:
        header.update(status="interrupted", exit_path="ctrl_c")
        log("\ninterrupted (Ctrl+C). Parking; press Ctrl+C again to drop torque instead.")
    except BaseException as e:
        header.update(status="error", exit_path="exception", error=f"{type(e).__name__}: {e}")
        log(f"ERROR: {type(e).__name__}: {e}. Parking.")
        if not isinstance(e, Exception):
            reraise = e
    finally:
        try:
            lg.finish()
        except Exception:
            pass
        if args.mode == "teleop":
            try:
                if cv2 is not None:
                    cv2.destroyAllWindows()
            except Exception:
                pass
            try:
                if teleop is not None:
                    teleop.disconnect()
            except Exception as e:
                log(f"teleop disconnect raised {type(e).__name__}: {e}")
        if connected:
            header["shutdown"] = shutdown(lg, park, live, log)
        try:
            lg.close()
        except Exception:
            pass
        header["loop_stats"] = loop_stats(csv_path, live.DT, vkw["dt_max"])
        header["peaks"] = {"cur_mA_abs": dict(zip(ALL_JOINTS, lg.mon.peak_cur.tolist())),
                           "temp_c": dict(zip(ALL_JOINTS, lg.mon.peak_temp.tolist())),
                           "min_volt_V": dict(zip(ALL_JOINTS, lg.mon.min_volt.tolist()))}
        header["n_rows"] = lg.n
        header["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_header()
        _print_summary(header, csv_path, log)
    if reraise is not None:
        raise reraise
    return header


def _park_xz():
    from kinematics.core import FKinBody
    p = FKinBody(bridge.M, bridge.Blist, bridge.THETALIST_PARK)[:3, 3]
    return np.array([p[0], p[2]])


def shutdown(lg: RunLogger, park: dict, live, log=print) -> dict:
    """Park (closed loop, current check on), else torque off; restore P=16; disconnect.
    Each step runs even if the one before failed."""
    robot = lg.robot
    info = {"parked": False, "torque_off": False, "torque_disable_failed": None,
            "gains_restored": None, "park_gap_deg": None}
    try:
        lg.mon.over_cnt = 0
        lg.mon.check_temp = False
        info["park_gap_deg"] = ramp_to(lg, park, "ramp_park", step_deg=live.STARTUP_STEP_DEG, dt=live.DT)
        info["parked"] = bool(rai.at_park(robot))
        if not info["parked"]:
            log(f"park ramp ended {info['park_gap_deg']:.1f} deg from PARK, outside the "
                f"{rai.PARK_CHECK_DEG:.0f} deg gain-write tolerance.")
    except BaseException as e:                  # trip, second Ctrl+C, lost connection
        info["park_error"] = f"{type(e).__name__}: {e}"
        log(f"park ramp failed: {info['park_error']}")
    finally:
        try:
            lg.finish()
        except Exception:
            pass
    if not info["parked"]:
        log("DISABLING TORQUE on every motor: the arm goes limp. Support it.")
        try:
            info["torque_disable_failed"] = rai.emergency_disable_torque(robot, log)
        except BaseException as e:
            info["torque_disable_failed"] = f"{type(e).__name__}: {e}"
        info["torque_off"] = True
    # restore lerobot's P=16 on the pitch joints
    try:
        if info["torque_off"] and info["torque_disable_failed"]:
            info["gains_restored"] = False
            log("P NOT restored: torque could not be confirmed off. lerobot's next connect() writes P=16.")
        else:
            set_pitch_p(robot, LEROBOT_P, torque_already_off=info["torque_off"], log=log)
            info["gains_restored"] = True
    except BaseException as e:
        info["gains_restored"] = False
        info["restore_error"] = f"{type(e).__name__}: {e}"
        log(f"P restore FAILED ({info['restore_error']}). P stays in EEPROM until lerobot's next "
            "connect() writes 16: run main.py once or this script's --dump-registers to check.")
    try:
        info["gains_final"] = read_pid(robot)
    except BaseException as e:
        info["gains_final"] = f"read failed: {type(e).__name__}: {e}"
    try:
        robot.disconnect()                      # lerobot: torque off on every motor, arm limp at PARK
        info["disconnected"] = True
    except BaseException as e:
        info["disconnected"] = False
        info["disconnect_error"] = f"{type(e).__name__}: {e}"
        log(f"disconnect raised {info['disconnect_error']}")
    log(f"shutdown: parked={info['parked']} torque_off_early={info['torque_off']} "
        f"P restored={info['gains_restored']}")
    return info


def _print_summary(h: dict, csv_path: str, log=print) -> None:
    s = h.get("loop_stats") or {}
    log(f"{h['stem']}: status={h['status']} exit={h['exit_path']}"
        + (f" abort={h['abort_reason']}" if h.get("abort_reason") else "")
        + (f" error={h['error']}" if h.get("error") else ""))
    if s.get("rate_hz_from_median_dt"):
        log(f"  loop {s['rate_hz_from_median_dt']:.1f} Hz | dt p50 {s['dt_ms_p50']:.1f} p95 {s['dt_ms_p95']:.1f} "
            f"max {s['dt_ms_max']:.1f} ms | dt > dt_max: {s['ticks_dt_over_dt_max']} | work p50 "
            f"{s['work_ms_p50']:.1f} p95 {s['work_ms_p95']:.1f} ms (aux ticks {s['work_ms_p50_aux_ticks']}, "
            f"plain {s['work_ms_p50_plain_ticks']}) | ticks with work > DT: {s['ticks_work_over_DT']}")
    log(f"  -> {csv_path}")


def build_parser() -> argparse.ArgumentParser:
    port, rid, cam = "COM3", "jlo", 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=port, help="follower serial port (default COM3)")
    ap.add_argument("--robot-id", default=rid, help="lerobot calibration id (default jlo)")
    ap.add_argument("--p-gain", type=int, choices=P_CHOICES, default=16,
                    help="P_Coefficient for shoulder_lift, elbow_flex, wrist_flex (others stay 16)")
    ap.add_argument("--max-relative-target", type=float, default=None,
                    help="lerobot clamp in deg, parsed as float (e.g. 10 or 20). Required for a run.")
    ap.add_argument("--mode", choices=("scripted", "teleop"), default=None)
    ap.add_argument("--camera-index", type=int, default=cam, help="teleop mode webcam index (default 0)")
    ap.add_argument("--control-law", choices=("position", "velocity"), default="velocity",
                    help="teleop mode control law (default velocity); scripted mode always uses velocity_step")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"output folder (default {DEFAULT_OUT}, gitignored)")
    ap.add_argument("--dump-registers", action="store_true",
                    help="read-only register dump on all six servos, no motion, then exit")
    return ap


def main(argv=None, **inject) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.dump_registers:
        robot = inject.get("robot") or make_robot(a.port, a.robot_id, float(a.max_relative_target or 10.0))
        dump_registers(robot, a.out, log=inject.get("log", print))
        return 0
    if a.mode is None or a.max_relative_target is None:
        ap.error("a run needs --mode {scripted,teleop} and --max-relative-target (float, e.g. 10 or 20)")
    h = run(a, **inject)
    return 0 if h.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
