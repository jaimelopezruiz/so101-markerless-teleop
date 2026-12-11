"""Offline test of logged_run.py and analyse_logged_run.py. No arm, no camera, no lerobot needed.

    python -I experiments/servo_lag/test_offline.py            # every test (about 1-2 min, real-time parts)
    python -I experiments/servo_lag/test_offline.py scripted_virtual ctrl_c dump analyse

lerobot, cv2 and perception.perception_thread are replaced by in-memory stub modules for this
process only (they shadow a real install), and the arm is experiments/servo_lag/fake_follower.py.
The teleop test drives the REAL MarkerlessTeleop (gate, velocity law) with synthetic landmarks.
Outputs go to a temporary folder outside the repo, printed at the end.
"""
from __future__ import annotations

import builtins
import collections
import csv
import json
import math
import os
import sys
import tempfile
import time
import types
from dataclasses import dataclass

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

T_START = time.perf_counter()
OUT = tempfile.mkdtemp(prefix="servo_lag_offline_")


# ---------------------------------------------------------------- stubs
def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class _Teleoperator:
    def __init__(self, config):
        self.config = config


@dataclass
class _TeleoperatorConfig:
    @classmethod
    def register_subclass(cls, name):
        return lambda c: c


def _no_hw(*a, **k):
    raise RuntimeError("stub: no hardware in the offline test")


class _CV2:
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16
    COLOR_RGB2BGR = 4

    def __init__(self):
        self.q_after_s = None
        self.t0 = None
        self.n_imshow = 0

    def imshow(self, *a):
        self.n_imshow += 1

    def waitKey(self, *a):
        if self.q_after_s is not None and self.t0 is not None and time.perf_counter() - self.t0 > self.q_after_s:
            return ord("q")
        return -1

    def destroyAllWindows(self):
        pass

    def cvtColor(self, img, code):
        return img

    def putText(self, *a, **k):
        pass


CV2 = _CV2()
_mod("lerobot")
_mod("lerobot.teleoperators")
_mod("lerobot.teleoperators.teleoperator", Teleoperator=_Teleoperator)
_mod("lerobot.teleoperators.config", TeleoperatorConfig=_TeleoperatorConfig)
_mod("lerobot.robots")
_mod("lerobot.robots.so_follower", SO101Follower=_no_hw, SO101FollowerConfig=_no_hw)
sys.modules["cv2"] = CV2

LM = collections.namedtuple("LM", "x y")
Snapshot = collections.namedtuple("Snapshot", ["shoulder", "wrist", "visibility", "frame_id", "timestamp",
                                               "annotated_frame"])


class FakePerceptionThread:
    """Synthetic camera at 25 Hz. hand_fn(t) -> (rel_x, rel_y) shoulder->wrist, t since start()."""
    hand_fn = None

    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.t0 = None
        self.error = None

    @property
    def is_running(self):
        return self.t0 is not None

    def start(self):
        self.t0 = time.perf_counter()

    def stop(self):
        self.t0 = None

    def latest(self):
        if self.t0 is None:
            return None
        t = time.perf_counter() - self.t0
        fid = int(t * 25.0) + 1
        rx, ry = FakePerceptionThread.hand_fn(fid / 25.0)
        return Snapshot(LM(0.0, 0.0), LM(rx, ry), 0.99, fid, fid / 25.0, np.zeros((4, 4, 3), np.uint8))


import perception  # noqa: E402,F401  (real package; only its perception_thread module is replaced)
_mod("perception.perception_thread", PerceptionThread=FakePerceptionThread, Snapshot=Snapshot)

# ---------------------------------------------------------------- imports under test
import main as live                                                       # noqa: E402
from bridge import bridge                                                 # noqa: E402
from experiments.rai_offset_compliance.common import ALL_JOINTS, RealClock, VirtualClock  # noqa: E402
from experiments.servo_lag import analyse_logged_run as ana               # noqa: E402
from experiments.servo_lag import logged_run as lr                        # noqa: E402
from experiments.servo_lag.fake_follower import FakeFollower              # noqa: E402
from lerobot_teleoperator_markerless import MarkerlessTeleop, MarkerlessTeleopConfig  # noqa: E402

PITCH = set(lr.PITCH_JOINTS)
LOGS = []


def log(msg=""):
    LOGS.append(str(msg))


def args_for(mode="scripted", p=16, m="10", extra=()):
    a = lr.build_parser().parse_args(["--mode", mode, "--p-gain", str(p), "--max-relative-target", m,
                                      "--out", OUT, *extra])
    return a


def read_csv(h):
    with open(os.path.join(OUT, h["csv"]), newline="") as fh:
        return list(csv.DictReader(fh))


def check_common(h, robot, p, *, expect_parked=True):
    """Gains only on the pitch joints and restored to 16; float M; every column; disconnected."""
    assert h["max_relative_target_type"] == "float", h["max_relative_target_type"]
    run_writes = [e for e in robot.bus.events if e[0] == "write" and e[4] != "configure"]
    pw = [e for e in run_writes if e[1] == "P_Coefficient"]
    assert all(e[2] in PITCH for e in pw), f"P written outside the pitch joints: {pw}"
    assert not [e for e in run_writes if e[1] in ("I_Coefficient", "D_Coefficient")], "I/D written"
    if p != 16:
        seq = {j: [e[3] for e in pw if e[2] == j] for j in PITCH}
        assert all(s == [p, 16] for s in seq.values()), seq
    else:
        assert not pw, pw
    for j in ALL_JOINTS:
        assert robot.regs[j]["P_Coefficient"] == 16, (j, robot.regs[j]["P_Coefficient"])
    assert h["shutdown"]["gains_restored"] is True, h["shutdown"]
    assert h["shutdown"]["disconnected"] is True
    assert not robot.bus.is_connected and not robot.tq.any(), "torque must be off after disconnect"
    rows = read_csv(h)
    assert rows and list(rows[0].keys()) == lr.columns(), "CSV header mismatch"
    for col in ("cmd_shoulder_lift", "sent_elbow_flex", "pos_wrist_flex", "load_shoulder_lift",
                "cur_mA_elbow_flex", "dt", "work_ms"):
        assert any(r[col] != "" for r in rows), col
    assert any(r["aux"] == "1" and r["volt_V_shoulder_lift"] != "" and r["temp_elbow_flex"] != "" for r in rows)
    assert all(r["pos_src"] == "clamp_read" for r in rows), "pos must be lerobot's clamp read"
    assert any(r["phase"] == "ramp_park" for r in rows) or not expect_parked or h["shutdown"]["parked"]
    if expect_parked:
        assert h["shutdown"]["parked"] is True, h["shutdown"]
        gap = h["shutdown"]["park_gap_deg"]
        assert gap is not None and gap <= lr.RAMP_TOL_DEG + 1e-9, f"park ramp ended {gap} deg from PARK"
    for k in ("head", "dirty_tracked"):
        assert k in h["git"]
    for k in ("started_utc", "finished_utc", "loop_stats", "settings", "units"):
        assert k in h, k
    return rows


# ---------------------------------------------------------------- tests
def t_constants():
    """kwargs and ramp policy are the teleop's and main.py's, not copies."""
    cfg = MarkerlessTeleopConfig(control_law="velocity")
    tel = MarkerlessTeleop(cfg)
    mine = lr.velocity_kwargs(cfg)
    for k, v in tel._vel_kwargs.items():
        assert np.allclose(np.asarray(mine[k], float), np.asarray(v, float)), k
    assert list(cfg.vel_max_dps) == [79.1, 120.2, 126.6, 63.6, 44.3]
    assert lr.park_action() == {k: float(v) for k, v in tel.arm.to_action(bridge.THETALIST_PARK).items()}
    assert (lr.CURRENT_LIMIT_MA, lr.TEMP_LIMIT_C, lr.CURRENT_ABORT_CONSECUTIVE) == (1200.0, 55.0, 2)
    print(f"constants ok: vel kwargs == MarkerlessTeleop._vel_kwargs, DT={live.DT:.4f}, "
          f"ramp step {live.STARTUP_STEP_DEG} deg, current {lr.CURRENT_LIMIT_MA} mA, temp {lr.TEMP_LIMIT_C} C")


def t_float_guard():
    a = args_for()
    a.max_relative_target = 10                     # int
    try:
        lr.run(a, robot=FakeFollower(VirtualClock(), 10), clock=VirtualClock(), input_fn=lambda *_: "", log=log)
        raise AssertionError("int max_relative_target accepted")
    except TypeError:
        pass
    r = FakeFollower(VirtualClock(), 10)
    r.connect()
    try:
        r.send_action(lr.park_action())
        raise AssertionError("fake should mirror lerobot's TypeError for an int")
    except TypeError:
        pass
    a = lr.build_parser().parse_args(["--mode", "scripted", "--max-relative-target", "10"])
    assert isinstance(a.max_relative_target, float)
    try:
        lr.build_parser().parse_args(["--mode", "scripted", "--p-gain", "20", "--max-relative-target", "10"])
        raise AssertionError("P=20 accepted")
    except SystemExit:
        pass
    print("float guard ok: int M refused before connect; --max-relative-target parses to float; P=20 refused")


def _scripted(p, m, clock, **kw):
    robot = FakeFollower(clock, float(m))
    h = lr.run(args_for("scripted", p, m), robot=robot, clock=clock, input_fn=lambda *_: "", log=log, **kw)
    return h, robot


def t_scripted_virtual():
    for p, m in ((16, "10"), (16, "20"), (32, "10"), (32, "20")):
        h, robot = _scripted(p, m, VirtualClock())
        assert h["status"] == "ok" and h["exit_path"] == "normal_end", (h["status"], h.get("error"))
        rows = check_common(h, robot, p)
        segs = [s for s, _, _ in lr.SCRIPT]
        seen = [r["phase"] for r in rows]
        assert all(s in seen for s in segs)
        assert all(isinstance(v, int) for d in h["registers_after_connect"].values() for v in d.values())
        print(f"scripted P={p} M={m} (virtual clock): ok, {len(rows)} rows, gains_after_write "
              f"{ {j: v['P'] for j, v in h['gains_after_write'].items()} }, final P "
              f"{ {j: v['P'] for j, v in h['shutdown']['gains_final'].items()} }")


def t_scripted_realtime():
    h, robot = _scripted(32, "10", RealClock())
    assert h["status"] == "ok", h
    check_common(h, robot, 32)
    s = h["loop_stats"]
    assert 27.0 < s["rate_hz_from_median_dt"] < 33.0, s
    print("scripted P=32 M=10 (REAL clock, fake bus latencies): loop_stats", json.dumps(s))


def _inject(robot, after_reads, exc, *, names=("Present_Load",), once=True):
    st = {"n": 0, "fired": False}

    def hook(name):
        if name in names:
            st["n"] += 1
            if st["n"] >= after_reads and not (once and st["fired"]):
                st["fired"] = True
                raise exc
    robot.bus.on_sync_read = hook
    return st


def t_ctrl_c():
    clock = VirtualClock()
    robot = FakeFollower(clock, 10.0)
    _inject(robot, 200, KeyboardInterrupt())
    h = lr.run(args_for("scripted", 32, "10"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    assert h["status"] == "interrupted" and h["exit_path"] == "ctrl_c", h["status"]
    check_common(h, robot, 32)
    print(f"Ctrl+C mid-run: exit={h['exit_path']} parked={h['shutdown']['parked']} "
          f"P restored={h['shutdown']['gains_restored']} final P {[v['P'] for v in h['shutdown']['gains_final'].values()]}")


def t_exception():
    clock = VirtualClock()
    robot = FakeFollower(clock, 10.0)
    _inject(robot, 150, RuntimeError("injected bus fault"))
    h = lr.run(args_for("scripted", 24, "20"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    assert h["status"] == "error" and h["exit_path"] == "exception" and "injected" in h["error"]
    check_common(h, robot, 24)
    print(f"exception mid-run: exit={h['exit_path']} error='{h['error']}' parked={h['shutdown']['parked']} "
          f"P restored={h['shutdown']['gains_restored']}")


def t_current_abort():
    # transient over-current on elbow_flex: abort, park normally
    clock = VirtualClock()
    robot = FakeFollower(clock, 10.0)
    st = {"n": 0}

    def hook(name):
        if name == "Present_Current":
            st["n"] += 1
            robot.bus.inject_current_mA = {"elbow_flex": 1500.0} if 120 <= st["n"] < 123 else {}
    robot.bus.on_sync_read = hook
    h = lr.run(args_for("scripted", 32, "10"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    assert h["status"] == "aborted" and "current" in h["abort_reason"] and "elbow_flex" in h["abort_reason"]
    check_common(h, robot, 32)
    print(f"current abort (transient): reason='{h['abort_reason']}' parked={h['shutdown']['parked']} "
          f"P restored={h['shutdown']['gains_restored']}")
    # persistent over-current: the park ramp trips too -> torque off, P restored with torque off
    clock = VirtualClock()
    robot = FakeFollower(clock, 10.0)
    st = {"n": 0}

    def hook2(name):
        if name == "Present_Current":
            st["n"] += 1
            if st["n"] >= 120:
                robot.bus.inject_current_mA = {"shoulder_lift": 1500.0}
    robot.bus.on_sync_read = hook2
    h = lr.run(args_for("scripted", 32, "10"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    sd = h["shutdown"]
    assert h["status"] == "aborted" and sd["parked"] is False and sd["torque_off"] is True
    assert "current" in sd["park_error"] and sd["torque_disable_failed"] == []
    check_common(h, robot, 32, expect_parked=False)
    print(f"current abort (persistent): park ramp tripped ('{sd['park_error']}'), torque off, "
          f"P restored={sd['gains_restored']} (written with torque off)")


def t_temp_abort():
    clock = VirtualClock()
    robot = FakeFollower(clock, 10.0)
    st = {"n": 0}

    def hook(name):
        if name == "Present_Temperature":
            st["n"] += 1
            if st["n"] >= 30:
                robot.bus.inject_temp_c = 60
    robot.bus.on_sync_read = hook
    h = lr.run(args_for("scripted", 32, "20"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    assert h["status"] == "aborted" and "temperature" in h["abort_reason"], h["abort_reason"]
    check_common(h, robot, 32)
    print(f"temperature abort: reason='{h['abort_reason']}' parked={h['shutdown']['parked']} "
          f"(temperature check off during the exit ramp, current check on) P restored={h['shutdown']['gains_restored']}")


def t_ctrl_c_during_park():
    clock = VirtualClock()
    robot = FakeFollower(clock, 10.0)
    st = {"n": 0, "phase2": False}

    def hook(name):
        if name == "Present_Load":
            st["n"] += 1
            if st["n"] == 200:
                raise KeyboardInterrupt()           # first Ctrl+C: stop the run, start parking
            if st["n"] == 205:
                raise KeyboardInterrupt()           # second Ctrl+C during the park ramp
    robot.bus.on_sync_read = hook
    h = lr.run(args_for("scripted", 32, "10"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    sd = h["shutdown"]
    assert h["exit_path"] == "ctrl_c" and sd["parked"] is False and sd["torque_off"] is True
    assert "KeyboardInterrupt" in sd["park_error"]
    check_common(h, robot, 32, expect_parked=False)
    print(f"second Ctrl+C during the park ramp: torque disabled at once (limp), P restored={sd['gains_restored']}")


def t_early_ctrl_c():
    """Ctrl+C right after connect, before the start ramp: still parks, restores, disconnects."""
    clock = VirtualClock()
    park = lr.park_action()
    start = [park[f"{j}.pos"] + (8.0 if j == "elbow_flex" else 0.0) for j in ALL_JOINTS]
    robot = FakeFollower(clock, 10.0, start_pos=start)
    st = {"n": 0}

    def hook(name):
        if name == "Present_Position":
            st["n"] += 1
            if st["n"] == 1:
                raise KeyboardInterrupt()
    robot.bus.on_sync_read = hook
    h = lr.run(args_for("scripted", 32, "10"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    assert h["exit_path"] == "ctrl_c"
    check_common(h, robot, 16)                      # P never changed from 16
    print(f"Ctrl+C before the start ramp: parked={h['shutdown']['parked']} (from 8 deg off), "
          f"P restored={h['shutdown']['gains_restored']}, no P write")


def t_preflight():
    clock = VirtualClock()
    park = lr.park_action()
    start = [park[f"{j}.pos"] for j in ALL_JOINTS]
    robot = FakeFollower(clock, 10.0, start_pos=start)
    # an obstacle: the elbow cannot get within 10 deg of PARK (goal ignored past a stop)
    orig = robot._step

    def blocked(hh):
        orig(hh)
        robot.pos[2] = min(robot.pos[2], park["elbow_flex.pos"] - 15.0)
    robot._step = blocked
    h = lr.run(args_for("scripted", 32, "10"), robot=robot, clock=clock, input_fn=lambda *_: "", log=log)
    assert h["exit_path"] == "preflight_refused", h["exit_path"]
    pw = [e for e in robot.bus.events if e[0] == "write" and e[1] == "P_Coefficient" and e[4] != "configure"]
    assert not pw, pw
    assert not any(r["phase"] in dict.fromkeys(s for s, _, _ in lr.SCRIPT) for r in read_csv(h))
    print(f"preflight: arm held 15 deg off PARK -> no P write, no scripted motion ({h['error'][:60]}...)")


def t_cancel():
    robot = FakeFollower(VirtualClock(), 10.0)

    def cancel(*_):
        raise KeyboardInterrupt()
    h = lr.run(args_for("scripted", 32, "10"), robot=robot, clock=VirtualClock(), input_fn=cancel, log=log)
    assert h["exit_path"] == "cancelled_before_connect" and not robot.bus.events
    print("cancel at the prompt: nothing sent to the bus")


def t_dump():
    clock = VirtualClock()
    robot = FakeFollower(clock, 10.0)
    robot.tq[:] = [True, True, False, True, True, False]          # arbitrary state to preserve
    tq0 = robot.tq.copy()
    regs0 = json.dumps(robot.regs, sort_keys=True)
    rc = lr.main(["--dump-registers", "--out", OUT], robot=robot, log=log)
    assert rc == 0
    writes = [e for e in robot.bus.events if e[0] in ("write", "sync_write", "torque")]
    assert not writes, writes
    assert (robot.tq == tq0).all() and json.dumps(robot.regs, sort_keys=True) == regs0
    path = sorted(f for f in os.listdir(OUT) if f.endswith("_registers.json"))[-1]
    d = json.load(open(os.path.join(OUT, path)))
    assert d["torque_state_unchanged"] is True
    for j in ALL_JOINTS:
        for n in lr.DUMP_REGISTERS:
            assert isinstance(d["values"][j][n], int), (j, n, d["values"][j][n])
    # the guard really blocks writes during the dump
    r2 = FakeFollower(VirtualClock(), 10.0)
    r2.bus.connect()
    with lr._WriteGuard(r2.bus):
        try:
            r2.bus.write("P_Coefficient", "elbow_flex", 32)
            raise AssertionError("write not blocked")
        except RuntimeError:
            pass
    r2.bus.write("Lock", "elbow_flex", 1)        # restored after the guard
    print(f"dump: {len(lr.DUMP_REGISTERS)} registers x 6 servos read, 0 writes, torque state unchanged, "
          f"guard blocks writes -> {path}")
    print("\n".join(l for l in LOGS[-(len(lr.DUMP_REGISTERS) + 2):]))


def _hand(r, a_deg, L=0.5):
    """Inverse of RobotArm.map_target: shoulder->wrist vector that maps to reach r at angle a."""
    out = (r - bridge.WS_RMIN) / (bridge.MAP_RMAX - bridge.WS_RMIN)
    if out <= bridge.RADIUS_BREAK_FRAC:
        inp = out / bridge.RADIUS_BREAK_FRAC * bridge.EXT_BREAK_FRAC
    else:
        inp = bridge.EXT_BREAK_FRAC + (out - bridge.RADIUS_BREAK_FRAC) / (1 - bridge.RADIUS_BREAK_FRAC) * (1 - bridge.EXT_BREAK_FRAC)
    n = L * (bridge.EXT_MIN_FRAC + inp * (1 - bridge.EXT_MIN_FRAC))
    a = math.radians(a_deg)
    return n * math.cos(a), -n * math.sin(a)


def t_teleop():
    """Real MarkerlessTeleop (calibration, gate, velocity law) on synthetic landmarks; quits with 'q'."""
    arm = bridge.RobotArm(bridge.M, bridge.Blist, bridge.limits, theta_park=bridge.THETALIST_PARK,
                          theta_neutral=bridge.THETALIST_NEUTRAL)
    r_p, a_p = arm.polar(arm.park_xz)

    def hand(t):
        if t < 1.5:
            return 0.5, 0.0                                         # extended: calibration (L = 0.5)
        if t < 3.0:
            return _hand(r_p, a_p)                                  # ready pose: gate arms
        if t < 6.0:                                                 # sweep up and out, then back down
            s = (t - 3.0) / 3.0
            return _hand(r_p + s * (0.27 - r_p), a_p + s * (30.0 - a_p))
        if t < 6.6:
            return _hand(0.22, -20.0)                               # sharp jump: command reverses
        return _hand(0.25, 10.0)
    FakePerceptionThread.hand_fn = staticmethod(hand)
    CV2.t0 = time.perf_counter()
    CV2.q_after_s = 9.0
    orig_input = builtins.input
    builtins.input = lambda *_: ""                                  # ENTER for calibrate()
    try:
        clock = RealClock()
        robot = FakeFollower(clock, 10.0)
        tel = MarkerlessTeleop(MarkerlessTeleopConfig(camera_index=0, control_law="velocity", log_every_s=0))
        h = lr.run(args_for("teleop", 32, "10"), robot=robot, clock=clock, teleop=tel, input_fn=lambda *_: "",
                   log=log, live=live, cv2=CV2)
    finally:
        builtins.input = orig_input
    assert h["status"] == "ok" and h["exit_path"] == "q", (h["status"], h.get("error"))
    rows = check_common(h, robot, 32)
    tr = [r for r in rows if r["phase"] == "teleop"]
    armed = [r for r in tr if r["armed"] == "1"]
    assert armed, "gate never armed"
    lift = np.array([float(r["cmd_shoulder_lift"]) for r in armed])
    assert np.ptp(lift) > 20.0, f"velocity law did not move the lift ({np.ptp(lift):.1f} deg)"
    assert CV2.n_imshow > 0
    print(f"teleop ('q' after 9 s, real MarkerlessTeleop + velocity law): {len(tr)} teleop ticks, "
          f"{len(armed)} armed, lift command range {np.ptp(lift):.1f} deg, parked={h['shutdown']['parked']}, "
          f"P restored={h['shutdown']['gains_restored']}, loop {h['loop_stats'].get('rate_hz_from_median_dt', 0):.1f} Hz")


def t_analyse():
    rc = ana.main([OUT, "--out", os.path.join(OUT, "analysis")])
    assert rc == 0
    res = json.load(open(os.path.join(OUT, "analysis", "analysis.json")))
    sc = [r for r in res if r["mode"] == "scripted" and r["status"] == "ok"]
    assert sc
    for r in sc:
        assert r["clamp_read_inconsistent"] == 0, r["stem"]
        for j in ("shoulder_lift", "elbow_flex"):
            x = r["joints"][j]
            assert x["lag"] is not None and x["top_speed_pos_dps"] is not None, (r["stem"], j)
            assert len(x["coast"]) == 2, x["coast"]
    by = {(r["P"], r["M"]): r for r in sc}
    if (16, 10.0) in by and (32, 10.0) in by:
        a16, a32 = by[(16, 10.0)], by[(32, 10.0)]
        print(f"fake-model trend: clamp % P16/M10 {a16['clamp_pct']:.1f} vs P32/M10 {a32['clamp_pct']:.1f}; "
              f"lift max lead {a16['joints']['shoulder_lift']['lead_max_deg']:.1f} vs "
              f"{a32['joints']['shoulder_lift']['lead_max_deg']:.1f} deg")
    print("analyse ok ->", os.path.join(OUT, "analysis", "results.md"))


TESTS = collections.OrderedDict([
    ("constants", t_constants), ("float_guard", t_float_guard), ("cancel", t_cancel),
    ("scripted_virtual", t_scripted_virtual), ("ctrl_c", t_ctrl_c), ("exception", t_exception),
    ("current_abort", t_current_abort), ("temp_abort", t_temp_abort), ("ctrl_c_during_park", t_ctrl_c_during_park), ("early_ctrl_c", t_early_ctrl_c),
    ("preflight", t_preflight), ("dump", t_dump), ("scripted_realtime", t_scripted_realtime),
    ("teleop", t_teleop), ("analyse", t_analyse),
])

if __name__ == "__main__":
    names = sys.argv[1:] or list(TESTS)
    for n in names:
        TESTS[n]()
    print(f"\nALL {len(names)} TESTS PASSED in {time.perf_counter() - T_START:.0f} s; outputs in {OUT}")
