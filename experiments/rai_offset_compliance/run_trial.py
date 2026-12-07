"""Run ONE trial of the offset/compliance experiment on the SO-101 (or a fake one).

Windows (real arm), from the repo root with the .venv active:
    python -m experiments.rai_offset_compliance.run_trial --port COM3 --robot-id jlo ^
        --config experiments/rai_offset_compliance/my_config.json ^
        --delta-mm 10 --gain stiff --trial 0 --out outputs/rai_offset/session1

Offline (no hardware, works in any Python with numpy):
    python -m experiments.rai_offset_compliance.run_trial --dry-run --delta-mm 10 --gain stiff --trial 0 --out /tmp/x

HARD RULES this script follows:
  * Gains are written with torque disabled, only when the arm rests in the park pose
    (the same thing lerobot's configure() does on every connect).
  * Any current or temperature trip, any exception and Ctrl+C disable torque at once on every
    motor (broadcast sync write first, then per-motor retries). The arm goes limp: support it.
  * Normal completion: torque is disabled (arm limp) unless cfg.ramp_to_park_on_success, which
    ramps to park with the same current/temperature checks. P=16/I=0/D=32 is restored afterwards
    (run_matrix restores once at the end instead of after every trial).
  * Joint-level P gain on the pitch joints. NOT Cartesian impedance.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from experiments.rai_offset_compliance.common import (ALL_JOINTS, ARM_JOINTS, PARK_ACTION_GRIPPER0,  # noqa: E402
                                                      RealClock, VirtualClock, bridge, decode_present_current)
from experiments.rai_offset_compliance.config import (CURRENT_LSB_MA, GAINS, RESTORE_GAIN,  # noqa: E402
                                                      ExperimentConfig, GainSetting, load_config)
from experiments.rai_offset_compliance.trajectory import Plan, PlanError, build_plan, resolve_contact  # noqa: E402

PARK_CHECK_DEG = 10.0


def load_hook(spec):
    """OPEN DECISION 5 (camera): hook only. 'pkg.mod:fn' -> fn(event: str, ctx: dict).
    Events: trial_start, trial_end. Nothing is implemented here on purpose."""
    if not spec:
        return lambda event, ctx: None
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn)


# ---------------------------------------------------------------- robot helpers
def make_robot(args, cfg, contact_xyz, clock):
    if args.dry_run:
        from experiments.rai_offset_compliance.fake_bus import make_fake
        return make_fake(cfg, clock, contact_xyz, cfg.direction_unit())
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig   # lazy: not needed offline
    return SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True,
                                             max_relative_target=None))


def connect_and_hold(robot):
    """Same connect call as tests/joint_check.py and tests/teleop_live.py. lerobot's
    configure() runs inside connect (torque off, P=16/I=0/D=32, torque on). Immediately
    command the present position so the servos hold where they are."""
    robot.connect(calibrate=False)
    obs = robot.get_observation()
    robot.send_action({k: v for k, v in obs.items() if k.endswith(".pos")})


def read_pos(robot) -> dict:
    return robot.bus.sync_read("Present_Position")


def park_gap_report(robot) -> str:
    """Per-joint present vs park (lerobot deg) so the operator knows which joint to move."""
    pos = read_pos(robot)
    parts = []
    for j in ARM_JOINTS:
        tgt = PARK_ACTION_GRIPPER0[f"{j}.pos"]
        gap = pos[j] - tgt
        flag = "  <-- move" if abs(gap) >= PARK_CHECK_DEG else ""
        parts.append(f"{j}: now {pos[j]:.1f}, park {tgt:.1f}, off by {gap:+.1f}{flag}")
    return f"Tolerance {PARK_CHECK_DEG:.0f} deg per joint. " + "; ".join(parts)


def at_park(robot) -> bool:
    pos = read_pos(robot)
    return all(abs(pos[j] - PARK_ACTION_GRIPPER0[f"{j}.pos"]) < PARK_CHECK_DEG for j in ARM_JOINTS)


class PreflightRefusal(RuntimeError):
    """Raised BEFORE any motion command when a precondition fails (e.g. gain write away from park).
    run_trial leaves the torque state unchanged: disabling torque there would drop an arm that is
    not at park, which is exactly what the guard exists to prevent."""


class SafetyAbort(Exception):
    """A safety limit tripped (current, temperature, tracking error, watchdog). Handled by run_trial,
    which disables torque on every motor."""


def read_current_mA(robot) -> np.ndarray:
    """Signed Present_Current in mA for ALL_JOINTS (sign-magnitude, bit 15 = sign)."""
    raw = robot.bus.sync_read("Present_Current")
    return np.array([decode_present_current(raw[j]) * CURRENT_LSB_MA for j in ALL_JOINTS], float)


class SafetyMonitor:
    """Current / temperature checks shared by ramp_to and the trial loop. Current is checked on the
    MAGNITUDE (abs) of the 5 arm joints, so a reverse current trips the same as a forward one."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.over_cnt = 0
        self.temps = np.full(6, np.nan)
        self.last_temp_t = -np.inf

    def update_temps(self, robot, now: float) -> None:
        if now - self.last_temp_t >= self.cfg.temp_read_period_s:
            tt = robot.bus.sync_read("Present_Temperature")
            self.temps = np.array([tt[j] for j in ALL_JOINTS], float)
            self.last_temp_t = now

    def reset_current(self) -> None:
        self.over_cnt = 0

    def check(self, cur_mA: np.ndarray):
        mag = np.abs(cur_mA[:5])
        reason = None
        if np.any(mag > self.cfg.current_limit_mA):
            self.over_cnt += 1
            if self.over_cnt >= self.cfg.current_abort_consecutive:
                j = ARM_JOINTS[int(np.argmax(mag))]
                reason = f"current {mag.max():.0f} mA on {j} > limit {self.cfg.current_limit_mA:.0f}"
        else:
            self.over_cnt = 0
        if reason is None and np.any(np.isfinite(self.temps)) and np.nanmax(self.temps) >= self.cfg.temp_limit_c:
            reason = f"temperature {np.nanmax(self.temps):.0f} C >= limit {self.cfg.temp_limit_c:.0f}"
        return reason


def emergency_disable_torque(robot, log=print) -> list:
    """Torque off on EVERY motor, whatever fails. Returns the list of motors that could not be
    confirmed off (empty = all good).
      1. one sync-write packet Torque_Enable=0 to all six IDs (lerobot 0.5.1 bus.sync_write: a single
         TX packet, no per-motor ACK wait, so one dead motor cannot block the others),
      2. per-motor acknowledged Torque_Enable=0 with retries, each in its own try/except,
      3. per-motor Lock=0 (so the P/I/D restore can write EEPROM), same isolation,
      4. read back Torque_Enable (best effort). With a read-back the returned list is exactly the motors
         still reporting torque ON; without one it is the motors whose acknowledged write failed.
    Only Exception is caught: a second Ctrl+C still propagates, after step 1 has already been sent."""
    bus = robot.bus
    try:
        bus.sync_write("Torque_Enable", 0, num_retry=2)
    except Exception as e:
        log(f"emergency disable: sync write failed ({type(e).__name__}: {e}); falling back to per-motor")
    failed = []
    for j in ALL_JOINTS:
        ok = False
        for _ in range(3):
            try:
                bus.write("Torque_Enable", j, 0, num_retry=2)
                ok = True
                break
            except Exception as e:
                err = e
        if not ok:
            failed.append(j)
            log(f"emergency disable: could NOT write Torque_Enable=0 on {j} ({type(err).__name__}: {err})")
    for j in ALL_JOINTS:
        try:
            bus.write("Lock", j, 0, num_retry=2)
        except Exception as e:
            log(f"emergency disable: Lock=0 failed on {j} ({type(e).__name__}: {e})")
    try:
        on = bus.sync_read("Torque_Enable", num_retry=2)
        still = [j for j in ALL_JOINTS if int(on[j]) != 0]
        failed = still                    # the read-back is the authority when we have it
        if still:
            log(f"emergency disable: read-back says torque still ON for {still}")
    except Exception as e:
        log(f"emergency disable: read-back failed ({type(e).__name__}: {e})")
    return failed


def torque_all_on(robot) -> bool:
    on = robot.bus.sync_read("Torque_Enable")
    return all(int(on[j]) != 0 for j in ALL_JOINTS)


def rearm(robot) -> None:
    """Torque back on after a limp arm: hold the present pose (goal = present, before and after enable)."""
    present = {f"{j}.pos": v for j, v in read_pos(robot).items()}
    robot.send_action(present)
    robot.bus.enable_torque()
    robot.send_action(present)


def safe_shutdown(robot, log=print) -> None:
    """Disable torque everywhere, then disconnect; neither step can stop the other."""
    try:
        emergency_disable_torque(robot, log)
    except Exception as e:
        log(f"shutdown: disable failed ({e})")
    try:
        robot.disconnect()
    except Exception as e:
        log(f"shutdown: disconnect raised ({type(e).__name__}: {e})")


def _ramp_timed(robot, target: dict, cfg: ExperimentConfig, clock, tol_deg: float, mon, keys) -> float:
    """Time-scheduled synchronised move: every joint follows the same smoothstep profile from where it
    is now to the target, so all joints start and arrive together (a joint with a small move goes slowly,
    the largest move sets the duration at cfg.ramp_speed_dps peak-average). The command follows the
    schedule, not the measured position, so a joint that lags under gravity sees a growing error and
    more torque instead of stalling. Same safety checks as the lead policy; a lag beyond
    cfg.max_tracking_error_deg aborts. After the schedule ends, holds the target until within tol_deg
    or cfg.ramp_stall_s passes, and returns the remaining gap."""
    p = read_pos(robot)
    q0 = {k: p[k.removesuffix(".pos")] for k in keys}
    dist = max(abs(target[k] - q0[k]) for k in keys)
    T = max(dist / max(cfg.ramp_speed_dps, 1e-6), 0.5)
    t0 = clock.time()
    gap = dist
    t_end = None
    while True:
        now = clock.time()
        s = min((now - t0) / T, 1.0)
        w = s * s * (3.0 - 2.0 * s)                  # smoothstep: zero velocity at both ends
        cmd = {k: q0[k] + w * (target[k] - q0[k]) for k in keys}
        robot.send_action(cmd)
        clock.sleep(cfg.ramp_dt_s)
        p = read_pos(robot)
        cur = read_current_mA(robot)
        mon.update_temps(robot, clock.time())
        reason = mon.check(cur)
        if reason is None:
            te = max(abs(p[k.removesuffix(".pos")] - cmd[k]) for k in keys)
            if te > cfg.max_tracking_error_deg:
                reason = f"tracking error {te:.1f} deg > {cfg.max_tracking_error_deg}"
        if reason:
            raise SafetyAbort(f"during ramp: {reason}")
        gap = max(abs(target[k] - p[k.removesuffix(".pos")]) for k in keys)
        if s >= 1.0:
            if gap <= tol_deg:
                break
            t_end = t_end if t_end is not None else clock.time()
            if clock.time() - t_end > cfg.ramp_stall_s:
                break                                   # settled short of the target (sag, friction, obstacle)
    if "gripper.pos" in target:
        robot.send_action({"gripper.pos": target["gripper.pos"]})
    return float(gap)


def ramp_to(robot, target: dict, cfg: ExperimentConfig, clock, tol_deg: float, max_steps: int = 600,
            monitor: SafetyMonitor | None = None) -> float:
    """Closed-loop synchronised ramp (same policy as main.py / tests/teleop_live.py).
    Runs the trial's current / temperature / tracking-error checks every step (SafetyAbort on a trip)
    and gives up early (returns the remaining gap) when the gap stops shrinking for cfg.ramp_stall_s."""
    mon = monitor or SafetyMonitor(cfg)
    keys = [k for k in target if k != "gripper.pos"]
    if cfg.ramp_mode == "timed":
        return _ramp_timed(robot, target, cfg, clock, tol_deg, mon, keys)
    gap, best, t_best, last_cmd = np.inf, np.inf, clock.time(), None
    for _ in range(max_steps):
        now = clock.time()
        p = read_pos(robot)
        cur = read_current_mA(robot)
        mon.update_temps(robot, now)
        gaps = {k: target[k] - p[k.removesuffix(".pos")] for k in target}
        gap = max(abs(gaps[k]) for k in keys)
        reason = mon.check(cur)
        if reason is None and last_cmd is not None:
            te = max(abs(p[k.removesuffix(".pos")] - last_cmd[k]) for k in keys)
            if te > cfg.max_tracking_error_deg:
                reason = f"tracking error {te:.1f} deg > {cfg.max_tracking_error_deg}"
        if reason:
            raise SafetyAbort(f"during ramp: {reason}")
        if gap <= tol_deg:
            break
        if gap < best - cfg.ramp_min_progress_deg:
            best, t_best = gap, now
        elif now - t_best > cfg.ramp_stall_s:
            break                                   # not getting closer (sag, friction or an obstacle)
        ratio = min(cfg.ramp_step_deg / gap, 1.0)
        last_cmd = {k: p[k.removesuffix(".pos")] + ratio * gaps[k] for k in target}
        robot.send_action(last_cmd)
        clock.sleep(cfg.ramp_dt_s)
    if "gripper.pos" in target:                     # the gap test above ignores the gripper
        robot.send_action({"gripper.pos": target["gripper.pos"]})
    return float(gap)


def set_gains(robot, cfg: ExperimentConfig, gain: GainSetting, *, torque_already_off: bool = False) -> dict:
    """Write P/I/D to the pitch joints (torque disabled, arm at park). Skips the write
    (and the EEPROM wear) when the registers already hold the target. Returns readback."""
    def readback():
        return {j: {"P": int(robot.bus.read("P_Coefficient", j)), "I": int(robot.bus.read("I_Coefficient", j)),
                    "D": int(robot.bus.read("D_Coefficient", j))} for j in cfg.pitch_joints}
    want = {"P": gain.P, "I": gain.I, "D": gain.D}
    rb = readback()
    if all(rb[j] == want for j in cfg.pitch_joints):
        return rb
    def write_all():
        for j in cfg.pitch_joints:
            robot.bus.write("P_Coefficient", j, gain.P)
            robot.bus.write("I_Coefficient", j, gain.I)
            robot.bus.write("D_Coefficient", j, gain.D)
    if torque_already_off:                      # after a safety abort: nothing left to drop
        write_all()
    else:
        if not at_park(robot):
            raise PreflightRefusal("Refusing to disable torque to write gains: the arm is not in the park pose. "
                               "Rest it in park (or run a park ramp) first. "
                               + park_gap_report(robot))
        with robot.bus.torque_disabled():
            write_all()
            # re-enable below must not chase a stale Goal_Position: set goal = present first
            robot.send_action({f"{j}.pos": v for j, v in read_pos(robot).items()})
    rb = readback()
    if not all(rb[j] == want for j in cfg.pitch_joints):
        raise RuntimeError(f"gain readback mismatch: wanted {want}, got {rb}")
    return rb


# ---------------------------------------------------------------- the trial
def run_trial(robot, cfg: ExperimentConfig, plan: Plan, gain_name: str, trial_idx: int, out_dir: str,
              clock, *, dry_run: bool, log=print, extra_meta: dict | None = None,
              restore_gains: bool = True) -> dict:
    gain = GAINS[gain_name]
    delta_mm = plan.delta_m * 1e3
    stem = f"g-{gain_name}_d{int(round(delta_mm)):02d}_t{trial_idx:02d}"
    os.makedirs(out_dir, exist_ok=True)
    hook = load_hook(cfg.camera_hook)
    meta = {"stem": stem, "gain_name": gain_name, "gain": {"P": gain.P, "I": gain.I, "D": gain.D},
            "delta_mm": delta_mm, "trial": trial_idx, "dry_run": dry_run, "status": "started",
            "abort_reason": None, "config": cfg.to_dict(), "plan": plan.meta(),
            "host": platform.node(), "platform": platform.platform(),
            "started_utc": datetime.now(timezone.utc).isoformat(), "units": {
                "t": "s", "cmd/pos": "lerobot deg (gripper 0-100)", "cur_mA": f"Present_Current (sign-magnitude, bit 15 = sign) * {CURRENT_LSB_MA} mA, signed",
                "load": "Present_Load raw (0.1 %), signed", "temp": "deg C"}}
    try:
        import importlib.metadata as im
        meta["lerobot_version"] = im.version("lerobot")
    except Exception:
        meta["lerobot_version"] = None
    if extra_meta:
        meta.update(extra_meta)

    rows, aborted, torque_off = [], False, False
    reraise = None
    mon = SafetyMonitor(cfg)
    try:
        # 0. a limp arm (previous trial ended with torque off) is re-armed after the gain write
        armed = torque_all_on(robot)
        for _ in range(10):                      # a limp arm may still be sinking to its rest pose
            if armed or at_park(robot):
                break
            clock.sleep(0.3)
        if not armed and not at_park(robot):
            raise PreflightRefusal("torque is off and the arm is not near the park pose; rest it in park first")
        # 1. gains at park, then ramp to the start pose
        meta["gain_readback"] = set_gains(robot, cfg, gain, torque_already_off=not armed)
        if not armed:
            rearm(robot)
        gap = ramp_to(robot, plan.start_action(), cfg, clock, tol_deg=cfg.start_tol_deg, max_steps=400, monitor=mon)
        meta["start_gap_deg"] = gap
        if gap > cfg.start_tol_deg:
            raise RuntimeError(f"could not reach the start pose (gap {gap:.1f} deg > {cfg.start_tol_deg})")
        hook("trial_start", {"stem": stem, "plan": plan})

        # 2. run the plan at the maximum achievable loop rate
        mon.reset_current()
        t0 = clock.time()
        t_prev = None
        while True:
            t = clock.time() - t0
            if t >= plan.duration:
                break
            if t_prev is not None and t - t_prev > cfg.max_tick_dt_s:
                raise SafetyAbort(f"watchdog: control loop period {t - t_prev:.2f} s > {cfg.max_tick_dt_s} s")
            t_prev = t
            cmd5 = plan.command_deg(t)
            action = {f"{j}.pos": float(cmd5[i]) for i, j in enumerate(ARM_JOINTS)}
            action["gripper.pos"] = float(plan.gripper)
            robot.send_action(action)
            pos = robot.bus.sync_read("Present_Position")
            cur_mA = read_current_mA(robot)
            load = robot.bus.sync_read("Present_Load")
            mon.update_temps(robot, clock.time())
            t_log = clock.time() - t0
            p = np.array([pos[j] for j in ALL_JOINTS])
            rows.append([t_log, plan.phase_at(t), plan.command_s(t)]
                        + [action[f"{j}.pos"] for j in ALL_JOINTS] + list(p) + list(cur_mA)
                        + [load[j] for j in ALL_JOINTS] + list(mon.temps))

            reason = mon.check(cur_mA)
            if reason is None and np.max(np.abs(p[:5] - cmd5)) > cfg.max_tracking_error_deg:
                reason = f"tracking error {np.max(np.abs(p[:5] - cmd5)):.1f} deg > {cfg.max_tracking_error_deg}"
            if reason:
                meta["abort_t_s"] = t_log
                raise SafetyAbort(reason)

        # 3. normal completion: park with torque on (option), or release torque (default, arm goes limp)
        if cfg.ramp_to_park_on_success:
            pg = ramp_to(robot, PARK_ACTION_GRIPPER0, cfg, clock, tol_deg=cfg.park_tol_deg, max_steps=800,
                         monitor=mon)
            meta["park_gap_deg"] = pg
            if pg > cfg.park_tol_deg and not at_park(robot):
                log("park not reached; disabling torque")
                meta["torque_disable_failed"] = emergency_disable_torque(robot, log)
                torque_off = True
        else:
            meta["torque_disable_failed"] = emergency_disable_torque(robot, log)
            torque_off = True
            log("trial finished: torque disabled, the arm is limp."
                + (f" WARNING: torque NOT confirmed off on {meta['torque_disable_failed']}." if meta["torque_disable_failed"] else ""))
        meta["status"] = "ok"
    except PreflightRefusal as e:
        meta.update(status="error", error=f"PreflightRefusal: {e}")
        log(f"trial refused before any motion: {e} (torque state unchanged)")
    except SafetyAbort as e:
        failed = emergency_disable_torque(robot, log)            # FIRST action: torque off, every motor
        aborted = torque_off = True
        meta.update(status="aborted", abort_reason=str(e), torque_disable_failed=failed)
        log(f"ABORT: {e}. Torque disabled" + (f" (NOT confirmed on {failed})." if failed else "."))
    except BaseException as e:                                   # includes KeyboardInterrupt, serial errors
        failed = emergency_disable_torque(robot, log)            # FIRST action: torque off, every motor
        aborted = torque_off = True
        meta["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "error"
        meta["error"] = f"{type(e).__name__}: {e}"
        meta["torque_disable_failed"] = failed
        log(f"trial stopped: {meta['error']}. Torque disabled.")
        if not isinstance(e, Exception):
            reraise = e                                          # never swallow Ctrl+C / SystemExit
    finally:
        # restore P/I/D (once per trial unless run_matrix restores at exit), write outputs
        try:
            if restore_gains and not meta.get("torque_disable_failed"):
                if torque_off:
                    set_gains(robot, cfg, RESTORE_GAIN, torque_already_off=True)
                    meta["gains_restored"] = True
                elif at_park(robot):
                    set_gains(robot, cfg, RESTORE_GAIN)
                    meta["gains_restored"] = True
                else:
                    meta["gains_restored"] = False
                    log("gains NOT restored (arm not at park). lerobot connect() resets P=16 anyway.")
            else:
                meta["gains_restored"] = None if not restore_gains else False
        except Exception as e:
            meta["gains_restored"] = False
            log(f"gain restore failed: {e}")
        try:
            hook("trial_end", {"stem": stem, "status": meta["status"]})
        except Exception as e:
            log(f"trial_end hook failed: {e}")
        meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_outputs(out_dir, stem, rows, meta)
    if reraise is not None:
        raise reraise
    return meta


def _columns():
    c = ["t", "phase", "s_cmd_m"]
    for pre in ("cmd", "pos", "cur_mA", "load", "temp"):
        c += [f"{pre}_{j}" for j in ALL_JOINTS]
    return c


def _write_outputs(out_dir, stem, rows, meta):
    if rows:
        t = np.array([r[0] for r in rows])
        meta["n_samples"] = len(rows)
        meta["mean_rate_hz"] = float((len(rows) - 1) / (t[-1] - t[0])) if len(rows) > 1 else None
        meta["min_rate_hz"] = float(1.0 / np.max(np.diff(t))) if len(rows) > 1 else None
    with open(os.path.join(out_dir, stem + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(_columns())
        w.writerows(rows)
    with open(os.path.join(out_dir, stem + ".json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ---------------------------------------------------------------- CLI
def add_common_args(ap):
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--robot-id", default="jlo")
    ap.add_argument("--config", help="JSON file overriding ExperimentConfig fields")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="override one config field")
    ap.add_argument("--dry-run", action="store_true", help="fake servo + wall, virtual time, no hardware")
    ap.add_argument("--out", required=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--delta-mm", type=float, required=True)
    ap.add_argument("--gain", required=True, choices=sorted(GAINS))
    ap.add_argument("--trial", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    global PARK_CHECK_DEG
    PARK_CHECK_DEG = float(cfg.park_check_deg)
    contact = resolve_contact(cfg, a.dry_run)
    plan = build_plan(cfg, a.delta_mm, contact)
    clock = VirtualClock() if a.dry_run else RealClock()
    robot = make_robot(a, cfg, contact, clock)
    try:
        connect_and_hold(robot)
        meta = run_trial(robot, cfg, plan, a.gain, a.trial, a.out, clock, dry_run=a.dry_run)
    finally:
        safe_shutdown(robot)
    print(f"{meta['stem']}: {meta['status']}  {meta.get('mean_rate_hz', 0) or 0:.0f} Hz  "
          f"{meta.get('abort_reason') or ''}")
    return 0 if meta["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
