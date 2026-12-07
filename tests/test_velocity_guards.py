"""Defensive guards on the T3 velocity controller (G4 review follow-ups).

Offline, deterministic, same stubs and simulated clock as tests/test_velocity.py
(imported for them). Run from the repo root:
    python -m tests.test_velocity_guards

Checks
  (a) non-finite dt (NaN, +/-inf) is a discontinuity: no integration, qdot_prev
      reset, theta_prev stays finite, the next normal tick re-ramps from rest
  (b) non-finite or out-of-range velocity parameters are rejected with ValueError
      by velocity_step and by MarkerlessTeleop.__init__ (velocity mode only)
  (c) NaN/Inf task targets hold the pose
  (d) configure() puts theta_prev, prev_dir, _last_xz, vel_diag and qdot_prev back
      to the constructor state, and changes nothing on a fresh instance
  (e) acceleration cap holds on every unclipped joint even on joint-limit-clip ticks
  (f) closed-loop arming settle stays well under the PLAN bound (regression ceiling)
  (g) the rate telemetry line, including the velocity limiter counts, actually runs
  (h) c6_velocity_caps pre-arming exclusion
  (i) kp * dt_max >= 2 (explicit-Euler stability bound) is rejected with ValueError
      by velocity_step and by MarkerlessTeleop.__init__; just under 2 stays legal
  (j) reset_to_park() / configure() clears the one-euro filter state, so the first
      frame after a reconnect maps exactly as on a fresh arm
"""
import contextlib
import importlib.util
import io
import time

import numpy as np

from tests import test_velocity as TV
from tests.test_velocity import (B, CLOCK, NOMINAL_DT, DT_MAX, SimpleNamespace, THETALIST_PARK, limits,
                                 new_arm, vel_kwargs, polar_xz, ee, park_on_target, FakeCamera,
                                 operator_path, ARM_LEN, SEED, _teleop_cls)


def raises_value_error(fn, what):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{what}: expected ValueError, none raised")


# --- (a) non-finite dt --------------------------------------------------------
def check_a():
    print("(a) non-finite dt")
    far = polar_xz(0.30, 20.0)
    kw = vel_kwargs()
    for bad in (float("nan"), np.float64("nan"), float("inf"), float("-inf")):
        arm = new_arm()
        for _ in range(20):                                   # get moving first
            arm.velocity_step(*far, NOMINAL_DT, **kw)
        assert np.abs(arm.qdot_prev).max() > 0.0
        theta_before = arm.theta_prev.copy()
        out = arm.velocity_step(*far, bad, **kw)
        assert arm.vel_diag["skipped"], bad
        assert np.array_equal(out, theta_before) and np.array_equal(arm.theta_prev, theta_before)
        assert np.all(np.isfinite(arm.theta_prev)), bad
        assert not np.any(arm.qdot_prev), "qdot_prev not reset on a non-finite dt (decided stall behaviour)"
        arm.velocity_step(*far, NOMINAL_DT, **kw)             # recovers, re-ramping from rest
        a_max = np.asarray(kw["v_max"]) / kw["accel_ramp_s"]
        assert not arm.vel_diag["skipped"] and np.all(np.isfinite(arm.theta_prev))
        assert np.all(np.abs(arm.qdot_prev) <= a_max * NOMINAL_DT + 1e-9)
    print("    NaN, np.float64 NaN, +inf, -inf: tick skipped, theta_prev unchanged and finite, "
          "qdot_prev zeroed, next tick re-ramps from rest")


# --- (b) parameter validation --------------------------------------------------
def check_b():
    print("(b) parameter validation")
    arm = new_arm()
    far = polar_xz(0.30, 20.0)
    nan, inf = float("nan"), float("inf")
    v = np.radians(np.asarray(B.VEL_MAX_DPS, dtype=float))
    bad_kw = {
        "kp<0": dict(kp=-1.0), "kp nan": dict(kp=nan), "kp inf": dict(kp=inf),
        "k0<0": dict(k0=-0.1), "k0 nan": dict(k0=nan),
        "null_cap<0": dict(null_cap=-0.1), "null_cap nan": dict(null_cap=nan),
        "null_cap inf": dict(null_cap=inf),
        "accel_ramp<0": dict(accel_ramp_s=-0.1), "accel_ramp=0": dict(accel_ramp_s=0.0),
        "accel_ramp nan": dict(accel_ramp_s=nan), "accel_ramp inf": dict(accel_ramp_s=inf),
        "dt_max<0": dict(dt_max=-0.1), "dt_max=0": dict(dt_max=0.0), "dt_max nan": dict(dt_max=nan),
        "v_max short": dict(v_max=v[:4]), "v_max long": dict(v_max=np.append(v, 1.0)),
        "v_max 2-D": dict(v_max=v[None, :]),
        "v_max nan": dict(v_max=np.where(np.arange(5) == 2, nan, v)),
        "v_max inf": dict(v_max=np.where(np.arange(5) == 2, inf, v)),
        "v_max<=null_cap": dict(v_max=np.where(np.arange(5) == 0, 0.5 * B.VEL_NULL_CAP_DPS * np.pi / 180, v)),
        "v_max<0": dict(v_max=-v), "lam=0": dict(lam=0.0), "lam nan": dict(lam=nan),
    }
    th0, qd0 = arm.theta_prev.copy(), arm.qdot_prev.copy()
    for name, over in bad_kw.items():
        raises_value_error(lambda: arm.velocity_step(*far, NOMINAL_DT, **vel_kwargs(**over)),
                           f"velocity_step {name}")
        # rejected before any state change, also on a tick that would have been skipped
        raises_value_error(lambda: arm.velocity_step(*far, None, **vel_kwargs(**over)),
                           f"velocity_step (dt=None) {name}")
        assert np.array_equal(arm.theta_prev, th0) and np.array_equal(arm.qdot_prev, qd0)
    # boundaries that must stay legal: kp=0 (open-loop test), k0=0, null_cap=0
    for over in (dict(kp=0.0), dict(k0=0.0), dict(null_cap=0.0)):
        a = new_arm()
        a.velocity_step(*far, NOMINAL_DT, **vel_kwargs(**over))
        assert not a.vel_diag["skipped"]
    print(f"    velocity_step rejected {len(bad_kw)} bad parameter sets (also on skipped ticks), "
          "state untouched; kp=0, k0=0, null_cap=0 still legal")

    Teleop, Cfg = _teleop_cls()
    bad_cfg = {
        "vel_kp<0": dict(vel_kp=-1.0), "vel_kp nan": dict(vel_kp=nan),
        "vel_k0<0": dict(vel_k0=-1.0), "vel_k0 inf": dict(vel_k0=inf),
        "vel_null_cap_dps<0": dict(vel_null_cap_dps=-1.0), "vel_null_cap_dps nan": dict(vel_null_cap_dps=nan),
        "vel_max_dps short": dict(vel_max_dps=[10.0, 80.0, 45.0, 60.0]),
        "vel_max_dps <= null cap": dict(vel_max_dps=[10.0, 80.0, 45.0, 60.0, 10.0]),
        "vel_max_dps nan": dict(vel_max_dps=[30.0, nan, 45.0, 60.0, 30.0]),
        "vel_max_dps negative": dict(vel_max_dps=[30.0, -80.0, 45.0, 60.0, 30.0]),
        "vel_accel_ramp_s=0": dict(vel_accel_ramp_s=0.0), "vel_accel_ramp_s<0": dict(vel_accel_ramp_s=-0.1),
        "vel_accel_ramp_s nan": dict(vel_accel_ramp_s=nan),
        "dt_max_factor<0": dict(dt_max_factor=-3.0), "dt_max_factor=0": dict(dt_max_factor=0.0),
        "dt_max_factor nan": dict(dt_max_factor=nan), "nominal_fps<0": dict(nominal_fps=-30.0),
    }
    for name, over in bad_cfg.items():
        raises_value_error(lambda: Teleop(Cfg(control_law="velocity", log_every_s=0, **over)),
                           f"MarkerlessTeleop {name}")
        Teleop(Cfg(control_law="position", log_every_s=0, **{k: v for k, v in over.items()
                                                             if k.startswith("vel_")}))
    Teleop(Cfg(control_law="velocity", log_every_s=0))        # defaults are valid
    Teleop(Cfg(control_law="velocity", log_every_s=0, vel_kp=0.0, vel_k0=0.0, vel_null_cap_dps=0.0))
    print(f"    MarkerlessTeleop(velocity) rejected {len(bad_cfg)} bad configs at construction; "
          "position mode accepts them (the fields are unused there); defaults and zero gains construct")


# --- (c) non-finite targets ----------------------------------------------------
def check_c():
    print("(c) NaN/Inf target")
    kw = vel_kwargs()
    for bad in (float("nan"), float("inf")):
        for xz in ((bad, 0.2), (0.3, bad)):
            arm = new_arm()
            far = polar_xz(0.30, 20.0)
            for _ in range(10):
                arm.velocity_step(*far, NOMINAL_DT, **kw)
            th = arm.theta_prev.copy()
            with np.errstate(invalid="ignore"):      # the NaN guard is what is under test
                arm.velocity_step(*xz, NOMINAL_DT, **kw)
            assert arm.vel_diag.get("nonfinite") and np.array_equal(arm.theta_prev, th)
            assert not np.any(arm.qdot_prev)
    print("    NaN/Inf in x or z: pose held, qdot_prev zeroed, flagged nonfinite")


# --- (d) configure() reset -----------------------------------------------------
def check_d():
    print("(d) configure() resets the per-session state")
    Teleop, Cfg = _teleop_cls()
    CLOCK.t = 1000.0
    for law in ("velocity", "position"):
        t = Teleop(Cfg(control_law=law, log_every_s=0))
        th0, dir0 = t.arm.theta_prev.copy(), t.arm.prev_dir.copy()
        t.configure()                                          # first connect: a no-op on the pose state
        assert np.array_equal(t.arm.theta_prev, th0) and np.array_equal(t.arm.prev_dir, dir0)
        # a session that moved the arm
        t.arm.theta_prev = th0 + 0.3
        t.arm.prev_dir = np.array([0.0, 1.0])
        t.arm.qdot_prev[:] = 0.2
        t.arm.vel_diag = {"skipped": False, "s_task": 0.5}
        t._last_xz = (0.2, 0.1)
        t._armed = True
        t._ready_count = 5
        t.configure()
        assert np.array_equal(t.arm.theta_prev, THETALIST_PARK), law
        assert np.array_equal(t.arm.prev_dir, dir0) and t._last_xz is None and t.arm.vel_diag == {}
        assert not np.any(t.arm.qdot_prev) and not t._armed and t._ready_count == 0
        # the reset arrays are copies, not aliases of the stored seeds
        t.arm.theta_prev[0] += 1.0
        t.arm.prev_dir[0] += 1.0
        t.configure()
        assert np.array_equal(t.arm.theta_prev, THETALIST_PARK) and np.array_equal(t.arm.prev_dir, dir0)
        # unarmed after a reconnect, get_action holds PARK (stub camera returns no frame)
        t.arm.theta_prev = th0 + 0.3
        t.configure()
        act = t.get_action()
        assert act == t.arm.to_action(THETALIST_PARK), (law, act)
    print("    both control laws: theta_prev -> PARK, prev_dir -> PARK direction, _last_xz None, "
          "vel_diag {}, qdot_prev 0; no-op on a fresh instance; get_action after reconnect holds PARK")


# --- (e) accel cap on unclipped joints during clip ticks -------------------------
def check_e():
    print("(e) acceleration cap on unclipped joints, including joint-limit-clip ticks")
    kw = vel_kwargs()
    a_max = np.asarray(kw["v_max"]) / kw["accel_ramp_s"]
    n_clip_ticks, n_joint_checks = 0, 0
    for r, ang in ((0.250, -80.0), (0.206, -40.0), (0.315, -80.0), (0.315, -40.0)):
        arm = new_arm()
        for _ in range(int(10 / NOMINAL_DT)):
            qd_prev = arm.qdot_prev.copy()
            arm.velocity_step(*polar_xz(r, ang), NOMINAL_DT, **kw)
            if arm.vel_diag["skipped"] or not arm.vel_diag["clipped"]:
                continue
            n_clip_ticks += 1
            at_limit = np.isclose(arm.theta_prev, limits[:, 0], atol=0, rtol=0) | \
                np.isclose(arm.theta_prev, limits[:, 1], atol=0, rtol=0)
            free = ~at_limit
            assert free.any(), "every joint clipped; nothing to check"
            assert np.all(np.abs(arm.qdot_prev - qd_prev)[free] <= (a_max * NOMINAL_DT)[free] + 1e-9)
            n_joint_checks += int(free.sum())
    assert n_clip_ticks > 0, "no clip tick reached; the targets no longer exercise the limit"
    print(f"    {n_clip_ticks} clip ticks, {n_joint_checks} unclipped-joint accel checks, all within a_max*dt")


# --- (f) closed-loop settle ceiling -----------------------------------------------
def check_f():
    print("(f) arming settle regression ceiling")
    th0 = park_on_target()
    p0 = ee(th0)
    arm = new_arm()
    arm.theta_prev = th0.copy()
    exc = 0.0
    for _ in range(int(20 / NOMINAL_DT)):
        arm.velocity_step(p0[0], p0[2], NOMINAL_DT, **vel_kwargs())
        exc = max(exc, float(np.linalg.norm(ee(arm.theta_prev) - p0)))
    print(f"    default params, on-target start: max EE excursion {exc * 1e3:.3f} mm (ceiling 1.0 mm; "
          "the PLAN bound is 7.78 mm)")
    assert exc < 1e-3, exc


# --- (g) telemetry line --------------------------------------------------------------
def check_g():
    print("(g) rate telemetry with log_every_s > 0")
    Teleop, Cfg = _teleop_cls()
    rng = np.random.default_rng(SEED)
    CLOCK.t = 1000.0
    t = Teleop(Cfg(control_law="velocity", log_every_s=0.5))
    t.arm.arm_length = ARM_LEN
    _, wrist_fn = operator_path(t.arm.park_xz, CLOCK.t, hold_s=1.0)
    t.perception = FakeCamera(wrist_fn, 20.0, CLOCK.t, 6.0, rng)
    t.configure()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        while CLOCK.t - 1000.0 < 6.0:
            t.get_action()
            CLOCK.t += NOMINAL_DT + rng.normal(0.0, 2e-3)
    lines = [l for l in buf.getvalue().splitlines() if l.startswith("[rate]")]
    assert t._armed and lines, "no telemetry printed"
    assert all("bound task/null/acc" in l for l in lines), lines[0]
    print(f"    {len(lines)} lines, e.g. {lines[-1]}")


# --- (h) c6 pre-arming exclusion ------------------------------------------------------
def check_h():
    print("(h) c6_velocity_caps pre-arming exclusion")
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "c6_velocity_caps", Path(TV.REPO_ROOT) / "experiments" / "c6_velocity_caps.py")
    c6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c6)
    rng = np.random.default_rng(1)
    prefix = np.tile([0.5, -60.0, 60.0, 40.0, 1.6], (25, 1))              # parked
    motion = prefix[-1] + np.cumsum(rng.uniform(0.2, 1.0, (60, 5)), axis=0)
    snap = np.vstack([prefix, motion + np.array([0, 70.0, -40.0, 0, 0])])  # first solve is a big jump
    ep0 = (0, snap, snap.copy())
    ep1 = (1, motion[:2].tolist() and np.vstack([motion[0], motion[0], motion[1:]]), None)  # 1-tick hold
    eps, dropped = c6.trim_prearming([ep0, ep1])
    assert dropped == {0: 25}, dropped
    assert len(eps[0][1]) == 60 and len(eps[1][1]) == len(ep1[1]), "short cadence hold must be kept"
    assert eps[0][2].shape[0] == 60
    v_all, s_all = c6.velocities(30.0, [ep0, ep1])
    v_arm, s_arm = c6.velocities(30.0, eps)
    assert s_all["hold_ticks"] > s_arm["hold_ticks"]
    assert v_all["per_tick_all"][:, 1].max() > 1000.0 > v_arm["per_tick_all"][:, 1].max(), \
        "the arming snap must be gone after trimming"
    # nothing to trim when there is no parked prefix
    same, none = c6.trim_prearming([ep1])
    assert none == {} and np.array_equal(same[0][1], ep1[1])
    print("    25 parked frames + snap dropped from episode 0, a 1-tick start hold in episode 1 kept; "
          f"hold ticks {s_all['hold_ticks']} -> {s_arm['hold_ticks']}, lift max "
          f"{v_all['per_tick_all'][:, 1].max():.0f} -> {v_arm['per_tick_all'][:, 1].max():.0f} deg/s")


# --- (i) kp * dt_max stability bound ---------------------------------------------------
def check_i():
    print("(i) kp * dt_max < 2 validation")
    far = polar_xz(0.30, 20.0)
    kp_edge = 2.0 / DT_MAX
    for kp in (kp_edge, 1.5 * kp_edge):
        arm = new_arm()
        th0 = arm.theta_prev.copy()
        raises_value_error(lambda: arm.velocity_step(*far, NOMINAL_DT, **vel_kwargs(kp=kp)),
                           f"velocity_step kp*dt_max={kp * DT_MAX:.3f}")
        assert np.array_equal(arm.theta_prev, th0)
    for kp in (0.0, 0.99 * kp_edge):                       # kp=0 (open loop) and just under the bound
        arm = new_arm()
        arm.velocity_step(*far, NOMINAL_DT, **vel_kwargs(kp=kp))
        assert not arm.vel_diag["skipped"]
    Teleop, Cfg = _teleop_cls()
    raises_value_error(lambda: Teleop(Cfg(control_law="velocity", log_every_s=0, vel_kp=kp_edge)),
                       "MarkerlessTeleop vel_kp at the bound")
    raises_value_error(lambda: Teleop(Cfg(control_law="velocity", log_every_s=0, vel_kp=10.0,
                                          dt_max_factor=6.0)),
                       "MarkerlessTeleop dt_max_factor pushing kp*dt_max to 2")
    Teleop(Cfg(control_law="position", log_every_s=0, vel_kp=kp_edge))   # unused in position mode
    print(f"    kp*dt_max = 2.0 and 3.0 rejected (dt_max {DT_MAX * 1e3:.1f} ms, kp {kp_edge:.1f} "
          f"and {1.5 * kp_edge:.1f}/s), also via vel_kp and via dt_max_factor; kp=0 and kp*dt_max=1.98 legal")


# --- (j) one-euro filter reset on reconnect ---------------------------------------------
def check_j():
    print("(j) reset_to_park clears the one-euro filter state")
    Teleop, Cfg = _teleop_cls()
    CLOCK.t = 1000.0
    for law in ("velocity", "position"):
        t = Teleop(Cfg(control_law=law, log_every_s=0))
        t.arm.arm_length = ARM_LEN
        sh = SimpleNamespace(x=0.0, y=0.0)
        for k in range(30):                                # feed a moving hand through the filter
            CLOCK.t += NOMINAL_DT
            t.arm.map_target(sh, SimpleNamespace(x=0.3 + 0.01 * k, y=0.2 - 0.005 * k))
        assert t.arm.prev_filtered is not None and t.arm.prev_time is not None
        assert t.arm.prev_raw is not None and np.any(t.arm.dx_filtered)
        t.configure()                                      # calls arm.reset_to_park()
        assert t.arm.prev_filtered is None and t.arm.prev_raw is None, law
        assert t.arm.dx_filtered is None and t.arm.prev_time is None, law
        # the first frame after the reset maps exactly as on a fresh arm
        fresh = new_arm()
        fresh.arm_length = ARM_LEN
        CLOCK.t += 5.0
        w = SimpleNamespace(x=0.1, y=0.4)
        assert t.arm.map_target(sh, w) == fresh.map_target(sh, w), law
    print("    both control laws: prev_filtered, prev_raw, dx_filtered, prev_time -> None after "
          "configure(); next frame maps as on a fresh arm")


def main():
    check_a()
    check_b()
    check_c()
    check_d()
    check_e()
    check_f()
    check_g()
    check_h()
    check_i()
    check_j()
    time.perf_counter = TV._REAL_PERF_COUNTER
    print("\nOK  velocity guard checks passed.")


if __name__ == "__main__":
    main()
