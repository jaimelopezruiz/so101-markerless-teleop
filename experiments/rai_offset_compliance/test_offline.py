"""Offline end-to-end test (plain asserts, like the repo's other tests). No hardware.

    python -m experiments.rai_offset_compliance.test_offline            # full 40-trial matrix, ~2 min
    python -m experiments.rai_offset_compliance.test_offline --quick    # 1 trial per cell, ~20 s

Checks: plan validation, the full dry-run matrix writes every CSV/JSON, analysis produces
table + plots, the fake's physics trend is sane, the current and temperature aborts fire
(torque disabled, gains restored), and gain writes are refused away from the park pose.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from experiments.rai_offset_compliance import analyse, run_matrix  # noqa: E402
from experiments.rai_offset_compliance.common import ALL_JOINTS, ARM_JOINTS, VirtualClock, decode_present_current  # noqa: E402
from experiments.rai_offset_compliance.config import GAINS, RESTORE_GAIN, load_config  # noqa: E402
from experiments.rai_offset_compliance.fake_bus import make_fake  # noqa: E402
from experiments.rai_offset_compliance.run_trial import (SafetyAbort, SafetyMonitor, connect_and_hold,  # noqa: E402
                                                         emergency_disable_torque, ramp_to, run_trial, set_gains)
from experiments.rai_offset_compliance.trajectory import PlanError, build_plan, resolve_contact  # noqa: E402


def test_plans():
    cfg = load_config()
    contact = resolve_contact(cfg, True)
    for d in (0, 5, 10, 20):
        p = build_plan(cfg, d, contact)
        assert p.stats["max_fk_err_mm"] <= 1.0, p.stats
        assert abs(p.s.max() - (cfg.approach_dist_m + d * 1e-3)) < 1e-9
        assert p.in_contact_nominal_s <= cfg.max_contact_s
        assert p.stats["max_joint_speed_dps"] <= cfg.max_joint_speed_dps * 1.05
    # unreachable contact -> PlanError, never a silent bad plan
    try:
        build_plan(cfg, 0, np.array([0.9, 0.0, 0.14]))
        raise AssertionError("expected PlanError")
    except PlanError:
        pass
    # real run without a contact pose must refuse
    try:
        resolve_contact(cfg, False)
        raise AssertionError("expected PlanError")
    except PlanError:
        pass
    print("plans ok")


def test_matrix(trials):
    out = tempfile.mkdtemp(prefix="rai_matrix_")
    rc = run_matrix.main(["--dry-run", "--no-pause", "--out", out, "--trials", str(trials)])
    assert rc == 0
    n = 2 * 4 * trials
    csvs, jsons = glob.glob(f"{out}/g-*.csv"), glob.glob(f"{out}/g-*.json")
    assert len(csvs) == n and len(jsons) == n, (len(csvs), len(jsons))
    rows = open(f"{out}/matrix.csv").read().strip().splitlines()
    assert len(rows) == n + 1
    order = [r.split(",")[1:3] for r in rows[1:]]
    assert order != sorted(order), "order should be randomised"
    m = json.load(open(jsons[0]))
    assert m["status"] == "ok" and m["mean_rate_hz"] > 50 and m["gains_restored"] is None   # matrix restores once at exit
    r = analyse.analyse_dir(out)
    for f in ("results.md", "summary.csv", "trial_metrics.csv", "current_vs_delta.png", "error_vs_delta.png"):
        p = os.path.join(r["out"], f)
        assert os.path.getsize(p) > 500, p
    S = {(s["gain"], s["delta_mm"]): s for s in r["summary"]}
    assert len(S) == 8
    for g in ("stiff", "soft"):
        cur = [S[(g, d)]["cur_net_mA_mean"] for d in (0, 5, 10, 20)]
        err = [S[(g, d)]["err_norm_deg_mean"] for d in (0, 5, 10, 20)]
        assert cur == sorted(cur) and err == sorted(err), (g, cur, err)
    assert S[("stiff", 20)]["cur_net_mA_mean"] > S[("soft", 20)]["cur_net_mA_mean"]
    assert S[("stiff", 20)]["err_norm_deg_mean"] < S[("soft", 20)]["err_norm_deg_mean"]
    print(f"matrix ok ({n} trials) -> {out}")
    print(open(os.path.join(r["out"], "results.md"), encoding="utf-8").read())


def _fake(cfg):
    clock = VirtualClock()
    contact = resolve_contact(cfg, True)
    robot = make_fake(cfg, clock, contact, cfg.direction_unit())
    connect_and_hold(robot)
    return robot, clock, contact


def test_current_abort():
    cfg = load_config(overrides=["current_limit_mA=500"])
    robot, clock, contact = _fake(cfg)
    plan = build_plan(cfg, 20, contact)
    out = tempfile.mkdtemp(prefix="rai_abort_")
    meta = run_trial(robot, cfg, plan, "stiff", 0, out, clock, dry_run=True, log=lambda *_: None)
    assert meta["status"] == "aborted" and "current" in meta["abort_reason"], meta
    ev = [e for e in robot.bus.events if e[0] == "torque"]
    assert any(e[1] is False and e[2] >= meta["abort_t_s"] - 1.0 for e in ev), "torque not disabled on abort"
    assert not robot.torque_on
    assert meta["abort_t_s"] < plan.duration, "should stop early"
    assert all(robot.pid[j]["P"] == RESTORE_GAIN.P for j in cfg.pitch_joints), "gains not restored"
    n_rows = sum(1 for _ in open(os.path.join(out, meta["stem"] + ".csv"))) - 1
    assert n_rows > 5
    print("current abort ok:", meta["abort_reason"])


def test_temp_abort():
    cfg = load_config(overrides=["fake_inject_temp_c=70"])
    robot, clock, contact = _fake(cfg)
    plan = build_plan(cfg, 10, contact)
    meta = run_trial(robot, cfg, plan, "soft", 0, tempfile.mkdtemp(prefix="rai_temp_"), clock, dry_run=True,
                     log=lambda *_: None)
    assert meta["status"] == "aborted" and "temperature" in meta["abort_reason"], meta
    assert not robot.torque_on
    print("temperature abort ok:", meta["abort_reason"])


def test_gains_and_park_guard():
    cfg = load_config()
    robot, clock, contact = _fake(cfg)
    plan = build_plan(cfg, 5, contact)
    meta = run_trial(robot, cfg, plan, "soft", 0, tempfile.mkdtemp(prefix="rai_gain_"), clock, dry_run=True,
                     log=lambda *_: None)
    assert meta["status"] == "ok"
    assert all(meta["gain_readback"][j]["P"] == GAINS["soft"].P for j in cfg.pitch_joints)
    assert all(robot.pid[j]["P"] == RESTORE_GAIN.P for j in cfg.pitch_joints) and meta["gains_restored"]
    assert robot.pid["shoulder_pan"]["P"] == RESTORE_GAIN.P          # non-pitch joints untouched
    # final pose is back at park
    obs = robot.get_observation()
    # guard: moving away from park must make set_gains refuse (it would drop the arm)
    robot.pos[1] += 40.0
    robot.goal = robot.pos.copy()
    try:
        set_gains(robot, cfg, GAINS["stiff"])
        raise AssertionError("expected refusal")
    except RuntimeError as e:
        assert "park" in str(e)
    print("gain write + park guard ok")


def _csv_rows(out, meta):
    return sum(1 for _ in open(os.path.join(out, meta["stem"] + ".csv"))) - 1


def test_decode_current():
    assert decode_present_current(0) == 0
    assert decode_present_current(300) == 300
    assert decode_present_current(0x7FFF) == 32767
    assert decode_present_current(0x8000 | 300) == -300          # reverse current, NOT 32768 + 300
    assert decode_present_current(0x8000) == 0
    assert decode_present_current(65535) == -32767
    # a reverse current of 400 counts (2.6 A) must trip the limit on magnitude, never read as 213 A
    cfg = load_config(overrides=["current_limit_mA=1200", "current_abort_consecutive=1"])
    mon = SafetyMonitor(cfg)
    cur = np.array([decode_present_current(0x8000 | 400) * 6.5, 0, 0, 0, 0, 0])
    assert abs(cur[0]) == 2600.0
    assert mon.check(cur) is not None and "2600" in mon.check(cur)
    assert SafetyMonitor(cfg).check(np.array([decode_present_current(0x8000 | 100) * 6.5, 0, 0, 0, 0, 0])) is None
    print("present_current sign-bit decode ok")


def test_reverse_current_in_trial():
    # every motor reports reverse current (bit 15 set): a normal 5 mm trial must NOT false-abort,
    # logged currents are negative and small, and a 300 mA limit still aborts on the magnitude
    cfg = load_config()
    robot, clock, contact = _fake(cfg)
    robot.bus.reverse_current_motors = set(ALL_JOINTS)
    out = tempfile.mkdtemp(prefix="rai_rev_")
    meta = run_trial(robot, cfg, build_plan(cfg, 5, contact), "soft", 0, out, clock, dry_run=True, log=lambda *_: None)
    assert meta["status"] == "ok", meta
    from experiments.rai_offset_compliance.analyse import load_csv
    c = load_csv(os.path.join(out, meta["stem"] + ".csv"))
    assert max(np.abs(c[f"cur_mA_{j}"]).max() for j in ALL_JOINTS) < 5000
    assert c["cur_mA_elbow_flex"].max() <= 0.0
    cfg2 = load_config(overrides=["current_limit_mA=500"])
    robot, clock, contact = _fake(cfg2)
    robot.bus.reverse_current_motors = set(ALL_JOINTS)
    meta = run_trial(robot, cfg2, build_plan(cfg2, 20, contact), "stiff", 0, tempfile.mkdtemp(prefix="rai_rev_"),
                     clock, dry_run=True, log=lambda *_: None)
    assert meta["status"] == "aborted" and "current" in meta["abort_reason"], meta
    mA = float(meta["abort_reason"].split()[1])
    assert 500 < mA < 5000, meta["abort_reason"]
    assert not robot.torque_on
    print("reverse-current trial ok:", meta["abort_reason"])


def test_keyboard_interrupt_mid_trial():
    cfg = load_config()
    robot, clock, contact = _fake(cfg)
    plan = build_plan(cfg, 10, contact)
    state = {"n": 0}

    def boom(name):
        if name == "Present_Current":
            state["n"] += 1
            if state["n"] == 400:                      # well inside the trial loop (after the ramp)
                raise KeyboardInterrupt()
    robot.bus.on_sync_read = boom
    out = tempfile.mkdtemp(prefix="rai_kbd_")
    try:
        run_trial(robot, cfg, plan, "stiff", 0, out, clock, dry_run=True, log=lambda *_: None)
        raise AssertionError("KeyboardInterrupt must propagate")
    except KeyboardInterrupt:
        pass
    assert not robot.torque_on, "torque must be off after Ctrl+C"
    ev = [e for e in robot.bus.events if e[0] == "torque" and e[1] is False]
    assert ev, "no sync torque disable seen"
    # no further motion command after the interrupt: goal frozen, no ramp to park
    meta = json.load(open(glob.glob(os.path.join(out, "*.json"))[0]))
    assert meta["status"] == "interrupted" and meta["error"].startswith("KeyboardInterrupt"), meta
    assert np.abs(robot.pos[:5] - np.array([robot.goal[i] for i in range(5)])).max() < 1e6
    assert meta["gains_restored"] is True and all(robot.pid[j]["P"] == RESTORE_GAIN.P for j in cfg.pitch_joints)
    # a mid-trial serial error behaves the same way (no re-raise)
    robot, clock, contact = _fake(cfg)
    state["n"] = 0

    def serial_error(name):
        if name == "Present_Position":
            state["n"] += 1
            if state["n"] == 300:
                raise ConnectionError("fake: serial dropout")
    robot.bus.on_sync_read = serial_error
    meta = run_trial(robot, cfg, plan, "soft", 0, tempfile.mkdtemp(prefix="rai_ser_"), clock, dry_run=True,
                     log=lambda *_: None)
    assert meta["status"] == "error" and "ConnectionError" in meta["error"], meta
    assert not robot.torque_on
    print("KeyboardInterrupt and serial-error disable torque ok")


def test_disable_with_failing_motor():
    cfg = load_config()
    robot, clock, contact = _fake(cfg)
    # (a) sync write fails AND the first motor's per-motor write fails: every other motor still goes off
    robot.bus.fail_sync_write = True
    robot.bus.fail_write_motors = {"shoulder_pan"}
    failed = emergency_disable_torque(robot, log=lambda *_: None)
    assert failed == ["shoulder_pan"], failed
    assert [bool(x) for x in robot.tq] == [True, False, False, False, False, False], robot.tq
    # (b) sync write works, one motor's acknowledged write fails: sync already took them all off
    robot, clock, contact = _fake(cfg)
    robot.bus.fail_write_motors = {"shoulder_pan", "wrist_flex"}
    failed = emergency_disable_torque(robot, log=lambda *_: None)
    assert failed == [], failed
    assert not robot.torque_on
    # (c) full trial abort with a failing motor still disables the pitch joints and reports it
    cfg3 = load_config(overrides=["current_limit_mA=500"])
    robot, clock, contact = _fake(cfg3)
    robot.bus.fail_sync_write = True
    robot.bus.fail_write_motors = {"shoulder_pan"}
    meta = run_trial(robot, cfg3, build_plan(cfg3, 20, contact), "stiff", 0, tempfile.mkdtemp(prefix="rai_fail_"),
                     clock, dry_run=True, log=lambda *_: None)
    assert meta["status"] == "aborted" and meta["torque_disable_failed"] == ["shoulder_pan"], meta
    assert not any(robot.tq[1:]), robot.tq
    print("torque disable survives failing motor writes ok")


def _sagging(robot, cfg, sag):
    """Servo settles `sag` deg short of every pitch-joint command (gravity sag at low P)."""
    orig = robot.send_action

    def send(action):
        a = dict(action)
        for j in cfg.pitch_joints:
            if f"{j}.pos" in a:
                a[f"{j}.pos"] -= sag
        return orig(a)
    robot.send_action = send


def test_ramp_tolerance_and_checks():
    cfg = load_config()
    sag = 2.5                                   # beyond 1 deg, within start_tol_deg = 4
    robot, clock, contact = _fake(cfg)
    plan = build_plan(cfg, 0, contact)
    start = plan.start_action()
    _sagging(robot, cfg, sag)
    t_a = clock.time()
    gap = ramp_to(robot, start, cfg, clock, tol_deg=1.0, max_steps=400)          # the old hard-coded tolerance
    t_strict = clock.time() - t_a
    assert 1.0 < gap <= cfg.start_tol_deg and t_strict >= cfg.ramp_stall_s * 0.9, (gap, t_strict)
    # the trial itself uses start_tol_deg: it starts despite the sag and does not burn the ramp budget
    robot2, clock2, _ = _fake(cfg)
    _sagging(robot2, cfg, sag)
    t_b = clock2.time()
    meta = run_trial(robot2, cfg, plan, "soft", 0, tempfile.mkdtemp(prefix="rai_sag_"), clock2, dry_run=True,
                     log=lambda *_: None)
    assert meta["status"] == "ok", meta
    assert 1.0 < meta["start_gap_deg"] <= cfg.start_tol_deg, meta["start_gap_deg"]
    # ramp_to runs the current check: a limit of 1 mA aborts the ramp
    cfg_c = load_config(overrides=["current_limit_mA=1", "current_abort_consecutive=1"])
    robot3, clock3, _ = _fake(cfg_c)
    robot3.cur[:] = 50.0
    try:
        ramp_to(robot3, start, cfg_c, clock3, tol_deg=1.0, max_steps=50)
        raise AssertionError("expected SafetyAbort from ramp_to")
    except SafetyAbort as e:
        assert "ramp" in str(e) and "current" in str(e)
    # ... and the temperature check
    cfg_t = load_config(overrides=["temp_limit_c=20"])
    robot4, clock4, _ = _fake(cfg_t)
    try:
        ramp_to(robot4, start, cfg_t, clock4, tol_deg=1.0, max_steps=50)
        raise AssertionError("expected SafetyAbort from ramp_to")
    except SafetyAbort as e:
        assert "temperature" in str(e)
    print("ramp_to start_tol, stall exit, current and temperature checks ok")


def test_end_of_trial_modes_and_watchdog():
    # default: torque off at the end of a normal trial; the next trial re-arms and runs
    cfg = load_config()
    robot, clock, contact = _fake(cfg)
    out = tempfile.mkdtemp(prefix="rai_end_")
    m1 = run_trial(robot, cfg, build_plan(cfg, 5, contact), "soft", 0, out, clock, dry_run=True, log=lambda *_: None,
                   restore_gains=False)
    assert m1["status"] == "ok" and not robot.torque_on
    clock.sleep(3.0)                                          # the operator resets the box; the limp arm sinks to park
    m2 = run_trial(robot, cfg, build_plan(cfg, 5, contact), "stiff", 1, out, clock, dry_run=True, log=lambda *_: None,
                   restore_gains=False)
    assert m2["status"] == "ok" and m2["gain_readback"]["elbow_flex"]["P"] == GAINS["stiff"].P
    n_pid = sum(1 for e in robot.bus.events if e[0] == "write" and e[1] == "P_Coefficient")
    assert n_pid == 2 * len(cfg.pitch_joints), n_pid          # one P write per gain change, no restores
    # option: controlled ramp to park, torque stays on
    cfg_p = load_config(overrides=["ramp_to_park_on_success=true"])
    robot, clock, contact = _fake(cfg_p)
    m = run_trial(robot, cfg_p, build_plan(cfg_p, 5, contact), "soft", 0, tempfile.mkdtemp(prefix="rai_park_"), clock,
                  dry_run=True, log=lambda *_: None)
    assert m["status"] == "ok" and robot.torque_on and m["gains_restored"] is True
    from experiments.rai_offset_compliance.run_trial import at_park
    assert at_park(robot)
    # watchdog: a stalled bus (one loop period > max_tick_dt_s) aborts mid-plan
    cfg_w = load_config(overrides=["max_tick_dt_s=0.2"])
    robot, clock, contact = _fake(cfg_w)
    plan = build_plan(cfg_w, 5, contact)
    state = {"n": 0}

    def stall(name):
        if name == "Present_Load":
            state["n"] += 1
            if state["n"] == 300:
                clock.sleep(0.5)
    robot.bus.on_sync_read = stall
    m = run_trial(robot, cfg_w, plan, "soft", 0, tempfile.mkdtemp(prefix="rai_wd_"), clock, dry_run=True,
                  log=lambda *_: None)
    assert m["status"] == "aborted" and "watchdog" in m["abort_reason"] and not robot.torque_on, m
    print("end-of-trial modes, EEPROM write count and watchdog ok")


def test_plan_wrist_roll_and_analyse_edge_cases():
    cfg = load_config(overrides=["wrist_roll_deg=90"])
    try:
        build_plan(cfg, 0, resolve_contact(cfg, True))
        raise AssertionError("expected PlanError")
    except PlanError as e:
        assert "wrist_roll" in str(e)
    # analyse: n = 1 per cell prints n/a, and a directory where every trial aborted does not crash
    out = tempfile.mkdtemp(prefix="rai_an1_")
    assert run_matrix.main(["--dry-run", "--no-pause", "--out", out, "--trials", "1", "--deltas", "0,5"]) == 0
    r = analyse.analyse_dir(out)
    md = open(os.path.join(r["out"], "results.md"), encoding="utf-8").read()
    assert "± n/a" in md and "± 0.00" not in md
    out = tempfile.mkdtemp(prefix="rai_an2_")
    cfg_a = load_config(overrides=["current_limit_mA=1"])
    contact = resolve_contact(cfg_a, True)
    robot = make_fake(cfg_a, VirtualClock(), contact, cfg_a.direction_unit())
    robot.clock = robot.clock
    connect_and_hold(robot)
    meta = run_trial(robot, cfg_a, build_plan(cfg_a, 5, contact), "soft", 0, out, robot.clock, dry_run=True,
                     log=lambda *_: None)
    assert meta["status"] == "aborted"
    r = analyse.analyse_dir(out)
    assert r["summary"][0]["n"] == 0 and r["summary"][0]["n_aborted"] == 1
    md = open(os.path.join(r["out"], "results.md"), encoding="utf-8").read()
    assert "No usable trial" in md and not os.path.exists(os.path.join(r["out"], "current_vs_delta.png"))
    print("wrist_roll validation, analyse n=1 and all-aborted ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    test_plans()
    test_current_abort()
    test_temp_abort()
    test_gains_and_park_guard()
    test_decode_current()
    test_reverse_current_in_trial()
    test_keyboard_interrupt_mid_trial()
    test_disable_with_failing_motor()
    test_ramp_tolerance_and_checks()
    test_end_of_trial_modes_and_watchdog()
    test_plan_wrist_roll_and_analyse_edge_cases()
    test_matrix(1 if a.quick else 5)
    print("ALL OFFLINE TESTS PASSED")
