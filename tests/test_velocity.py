"""Velocity-level IK controller (PLAN T3, V4): offline verification.

No camera, no robot, no lerobot needed: lerobot and the perception thread are
replaced by minimal stubs, and time.perf_counter by a simulated clock, so every
run is deterministic. Plain assert-script like the rest of tests/.

Run from the repo root:
    python -m tests.test_velocity            # all checks
    python -m tests.test_velocity --plots    # also write docs/media/tests/t3_*.png
    python -m tests.test_velocity --ref HEAD # git ref the position path is compared to

Checks
  (a) converges to a static target with every joint inside its velocity cap, and
      each of the three limiters (task box, null norm, accel) demonstrably binds
  (b) irregular measured dt, including a stall beyond dt_max: the stall tick does
      not integrate and the next tick re-ramps under the accel cap
  (c) arming settle at PARK: EE excursion vs the PLAN bound (lambda/2)*||N*dtheta||
  (d) control_law=position output is bit-identical to the pre-V4 code (git ref)
      and to a plain RobotArm replay of the pre-V4 get_action logic
  (e) perception cadence: ~20 Hz free-running camera vs ~30 Hz jittered control;
      the velocity path removes hold-hold-step (jerk metric before/after)
"""
import argparse
import contextlib
import io
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MEDIA_DIR = REPO_ROOT / "docs" / "media" / "tests"
SEED = 20261206


# --- stubs: lerobot base classes + perception thread ------------------------
# Installed unconditionally so the test behaves the same with or without
# lerobot/cv2/mediapipe installed; the real integration is the hardware test's job.
def _install_stubs():
    lerobot = types.ModuleType("lerobot")
    tele = types.ModuleType("lerobot.teleoperators")
    cfg = types.ModuleType("lerobot.teleoperators.config")
    base = types.ModuleType("lerobot.teleoperators.teleoperator")

    @dataclass
    class TeleoperatorConfig:
        id: str | None = None
        calibration_dir: Path | None = None

        @classmethod
        def register_subclass(cls, name):
            return lambda sub: sub

    class Teleoperator:
        def __init__(self, config):
            self.config = config

    cfg.TeleoperatorConfig = TeleoperatorConfig
    base.Teleoperator = Teleoperator
    pt = types.ModuleType("perception.perception_thread")

    class PerceptionThread:            # never started; replaced by FakeCamera below
        def __init__(self, camera_index=0):
            self.error = None

        def latest(self):
            return None

    pt.PerceptionThread = PerceptionThread
    import perception                  # real package; only the thread module is stubbed
    sys.modules.update({"lerobot": lerobot, "lerobot.teleoperators": tele,
                        "lerobot.teleoperators.config": cfg,
                        "lerobot.teleoperators.teleoperator": base,
                        "perception.perception_thread": pt})
    perception.perception_thread = pt


class SimClock:
    """Stands in for time.perf_counter (both bridge and markerless call it via
    the time module, so one global patch reaches both)."""
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


_install_stubs()
CLOCK = SimClock()
_REAL_PERF_COUNTER = time.perf_counter
time.perf_counter = CLOCK

import bridge.bridge as B                                         # noqa: E402
from bridge.bridge import (RobotArm, M, Blist, limits, THETALIST_PARK,   # noqa: E402
                           THETALIST_NEUTRAL, WS_CENTER, WS_RMIN, MAP_RMAX,
                           EXT_MIN_FRAC, EXT_BREAK_FRAC, RADIUS_BREAK_FRAC)
from kinematics.core import FKinBody                              # noqa: E402
from kinematics.ik import dls_operator                            # noqa: E402

NOMINAL_DT = 1 / 30
DT_MAX = 2.0 * NOMINAL_DT            # default dt_max_factor=2 at 30 fps (T3 decision D3.1)
EPS = 1e-12


def vel_kwargs(**over):
    kw = dict(dt_max=DT_MAX, kp=B.VEL_KP, k0=B.VEL_K0,
              v_max=np.radians(np.asarray(B.VEL_MAX_DPS, dtype=float)),
              null_cap=float(np.radians(B.VEL_NULL_CAP_DPS)),
              accel_ramp_s=B.VEL_ACCEL_RAMP_S)
    kw.update(over)
    return kw


def new_arm():
    return RobotArm(M, Blist, limits, theta_park=THETALIST_PARK, theta_neutral=THETALIST_NEUTRAL)


def ee(theta):
    return FKinBody(M, Blist, theta)[:3, 3]


def run_static(arm, xz, dts, kw):
    """Steps velocity_step toward a fixed target, checking the limiter invariants
    on every tick. Returns per-tick diagnostics."""
    v_max, cap = np.asarray(kw["v_max"]), kw["null_cap"]
    a_max = v_max / kw["accel_ramp_s"]
    log = []
    for dt in dts:
        qd_prev = arm.qdot_prev.copy()
        th_prev = arm.theta_prev.copy()
        arm.velocity_step(*xz, dt, **kw)
        d = dict(arm.vel_diag)
        if d["skipped"]:
            assert np.array_equal(arm.theta_prev, th_prev), "skipped tick integrated"
            log.append(d)
            continue
        qd = arm.qdot_prev
        assert np.all(np.abs(qd) <= v_max + EPS), "joint over v_max"
        assert np.all(np.abs(d["qd_task"]) <= v_max - cap + EPS), "task term over its budget"
        assert np.linalg.norm(d["qd_null"]) <= cap + EPS, "null term over its cap"
        # A joint-limit clip (provisional seam) replaces qd with the realised
        # velocity, which can drop faster than a_max allows: count, don't assert.
        if not d["clipped"]:
            assert np.all(np.abs(qd - qd_prev) <= a_max * dt + 1e-9), "accel over a_max"
        assert np.all(arm.theta_prev >= limits[:, 0]) and np.all(arm.theta_prev <= limits[:, 1])
        d["qd"] = qd.copy()
        log.append(d)
    return log


def polar_xz(r, ang_deg):
    a = np.radians(ang_deg)
    return WS_CENTER + r * np.array([np.cos(a), np.sin(a)])


# --- (a) convergence + each limiter binds -----------------------------------
def check_a():
    print("(a) static targets, uniform dt = 1/30 s")
    arm = new_arm()
    park_xz = arm.park_xz.copy()
    far = polar_xz(0.30, 0.0)                     # forward, mid-reach
    log = run_static(arm, far, [NOMINAL_DT] * int(8 / NOMINAL_DT), vel_kwargs())
    s_task = np.array([d["s_task"] for d in log])
    s_null = np.array([d["s_null"] for d in log])
    s_acc = np.array([d["s_acc"] for d in log])
    err = np.array([d["err_m"] for d in log])
    n_clip = sum(d["clipped"] for d in log)
    t_1mm = np.argmax(err < 1e-3) * NOMINAL_DT if np.any(err < 1e-3) else np.inf
    print(f"    PARK -> r=0.30 m @ 0 deg: task bound {np.sum(s_task < 1)} ticks, "
          f"null bound {np.sum(s_null < 1)}, accel bound {np.sum(s_acc < 1)}; "
          f"err<1 mm after {t_1mm:.2f} s; final err {err[-1] * 1e3:.3f} mm, "
          f"final |qd|max {np.degrees(np.abs(log[-1]['qd']).max()):.3f} deg/s; "
          f"joint-limit clip on {n_clip} ticks")
    assert s_task.min() < 1.0, "task limiter never bound on a large step"
    assert s_null.min() < 1.0, "null limiter never bound leaving PARK"
    assert s_acc[0] < 1.0, "accel limiter did not bind on the first tick from rest"
    assert err[-1] < 1e-3, err[-1]
    assert np.degrees(np.abs(log[-1]["qd"]).max()) < 1.0

    # Direction fidelity of the uniform scale: the scaled task term is parallel
    # to the unscaled one (cosine 1), unlike a per-joint clip.
    arm2 = new_arm()
    arm2.velocity_step(*far, NOMINAL_DT, **vel_kwargs())
    d = arm2.vel_diag
    T = FKinBody(M, Blist, THETALIST_PARK)
    J_pinv, _ = dls_operator(Blist, THETALIST_PARK, position_only=True, lam=B.DLS_LAMBDA)
    raw = J_pinv @ (T[:3, :3].T @ (B.VEL_KP * (np.array([far[0], arm2.T_rest[1], far[1]]) - T[:3, 3])))
    cos = raw @ d["qd_task"] / (np.linalg.norm(raw) * np.linalg.norm(d["qd_task"]))
    clip = np.clip(raw, -(vel_kwargs()["v_max"] - vel_kwargs()["null_cap"]),
                   vel_kwargs()["v_max"] - vel_kwargs()["null_cap"])
    cos_clip = raw @ clip / (np.linalg.norm(raw) * np.linalg.norm(clip))
    print(f"    tick-1 task direction: uniform scale cos={cos:.12f} "
          f"(s={d['s_task']:.3f}); per-joint clip would give cos={cos_clip:.4f}")
    assert abs(cos - 1.0) < 1e-12

    # A sweep of targets across the mapped annulus, each from PARK.
    worst, clip_targets = 0.0, []
    for r in (WS_RMIN + 0.01, 0.206, 0.25, MAP_RMAX - 0.005):
        for ang in (-80.0, -40.0, 0.0, 40.0, 80.0):
            a = new_arm()
            lg = run_static(a, polar_xz(r, ang), [NOMINAL_DT] * int(10 / NOMINAL_DT), vel_kwargs())
            worst = max(worst, lg[-1]["err_m"])
            nc = sum(d["clipped"] for d in lg)
            if nc:
                clip_targets.append(f"r={r:.3f}@{ang:+.0f}:{nc}")
    print(f"    20-target sweep over the mapped annulus, 10 s each: worst final err "
          f"{worst * 1e3:.3f} mm, velocity caps respected on every tick")
    print(f"    targets whose path from PARK touched a joint limit (ticks clipped): "
          f"{', '.join(clip_targets) or 'none'}")
    assert worst < 1e-3, worst


# --- (b) irregular dt + stall -------------------------------------------------
def check_b():
    print("(b) irregular dt (U[20, 50] ms) with a 250 ms stall and a tick-0 None")
    rng = np.random.default_rng(SEED)
    dts = [None] + list(rng.uniform(0.020, 0.050, size=60)) + [0.250] + \
        list(rng.uniform(0.020, 0.050, size=300))
    arm = new_arm()
    kw = vel_kwargs()
    far = polar_xz(0.30, 20.0)
    log = run_static(arm, far, dts, kw)
    i_stall = 61
    assert log[0]["skipped"] and log[i_stall]["skipped"]
    assert not any(d["skipped"] for k, d in enumerate(log) if k not in (0, i_stall))
    first_after = log[i_stall + 1]
    a_max = np.asarray(kw["v_max"]) / kw["accel_ramp_s"]
    # The stall zeroed qdot_prev (provisional seam), so the next tick starts from rest.
    assert np.all(np.abs(first_after["qd"]) <= a_max * first_after["dt"] + 1e-9)
    pre = np.degrees(np.abs(log[i_stall - 1]["qd"]).max())
    post = np.degrees(np.abs(first_after["qd"]).max())
    print(f"    stall tick held theta; |qd|max {pre:.1f} deg/s before the stall -> "
          f"{post:.1f} deg/s on the first tick after (re-ramp from rest)")
    print(f"    final err {log[-1]['err_m'] * 1e3:.3f} mm after {sum(d for d in dts if d):.2f} s")
    assert log[-1]["err_m"] < 1e-3
    # The stall is exactly at dt_max's boundary semantics: dt == dt_max integrates.
    a2 = new_arm()
    a2.velocity_step(*far, DT_MAX, **kw)
    assert not a2.vel_diag["skipped"]
    a2.velocity_step(*far, DT_MAX * 1.0001, **kw)
    assert a2.vel_diag["skipped"]


# --- (c) null-space settle at arming ----------------------------------------
def park_on_target():
    """PARK with shoulder_pan nudged so the EE sits exactly at the held y
    (T_rest[1]). Real PARK is 1.27 mm off it (pan 0.57 deg), and that offset is
    TASK error the controller corrects on arming, not null-space leakage; it
    would otherwise dominate the excursion measured here."""
    arm = new_arm()
    th = THETALIST_PARK.copy()
    for _ in range(50):                  # Newton on pan for y(pan) = T_rest[1]
        y = ee(th)[1] - arm.T_rest[1]
        h = 1e-7
        th2 = th.copy()
        th2[0] += h
        th[0] -= y / ((ee(th2)[1] - ee(th)[1]) / h)
        if abs(y) < 1e-12:
            break
    return th


def check_c():
    print("(c) arming settle: EE excursion while the null term pulls toward NEUTRAL")
    lam = B.DLS_LAMBDA
    th0 = park_on_target()
    p0 = ee(th0)
    _, N = dls_operator(Blist, th0, position_only=True, lam=lam)
    residue = float(np.linalg.norm(N @ (THETALIST_NEUTRAL - th0)))
    bound = lam / 2 * residue
    print(f"    start = PARK with pan {np.degrees(THETALIST_PARK[0]):.2f} -> {np.degrees(th0[0]):.2f} deg "
          f"(EE on the held y; zero initial task error)")
    print(f"    ||N(theta_pref - theta_0)|| = {residue:.3f} rad -> bound "
          f"(lambda/2)*||N dtheta|| = {bound * 1e3:.2f} mm (gate_eps 35 mm)")
    rows = []
    for kp in (8.0, B.VEL_KP, 15.0):
        for cap_dps in (10.0, B.VEL_NULL_CAP_DPS, 15.0, 60.0):
            v_max = np.maximum(np.radians(np.asarray(B.VEL_MAX_DPS, dtype=float)),
                               np.radians(cap_dps) * 1.5)       # keep v_max > cap at 60
            kw = vel_kwargs(kp=kp, null_cap=float(np.radians(cap_dps)), v_max=v_max)
            arm = new_arm()
            arm.theta_prev = th0.copy()
            exc, t_settle, peak = 0.0, None, 0.0
            for k in range(int(20 / NOMINAL_DT)):
                arm.velocity_step(p0[0], p0[2], NOMINAL_DT, **kw)
                exc = max(exc, float(np.linalg.norm(ee(arm.theta_prev) - p0)))
                peak = max(peak, float(np.abs(arm.qdot_prev).max()))
                if t_settle is None and np.linalg.norm(arm.vel_diag["qd_null"]) < np.radians(0.5):
                    t_settle = (k + 1) * NOMINAL_DT
            rows.append((kp, cap_dps, exc, t_settle, np.degrees(peak)))
            assert exc <= bound, (kp, cap_dps, exc, bound)
    for kp, cap_dps, exc, ts, pk in rows:
        print(f"    kp={kp:4.1f}/s cap={cap_dps:4.1f} deg/s: excursion {exc * 1e3:.3f} mm, "
              f"peak joint speed {pk:5.1f} deg/s, null speed < 0.5 deg/s after {ts:.1f} s")

    # Open loop (kp=0): the damped N is full rank (eigenvalues lambda^2/(s^2+lambda^2)
    # > 0 on the range directions), so its only equilibrium is theta = theta_pref
    # and the EE keeps drifting. The bound above is a closed-loop statement.
    arm = new_arm()
    arm.theta_prev = th0.copy()
    kw = vel_kwargs(kp=0.0)
    traj = []
    for k in range(int(40 / NOMINAL_DT)):
        arm.velocity_step(p0[0], p0[2], NOMINAL_DT, **kw)
        traj.append(float(np.linalg.norm(ee(arm.theta_prev) - p0)))
    traj = np.array(traj)
    at = {s: traj[int(s / NOMINAL_DT) - 1] * 1e3 for s in (5, 10, 20, 40)}
    print("    kp=0 (open loop, for reference): drift " +
          ", ".join(f"{v:.1f} mm @ {s} s" for s, v in at.items()) +
          " -- not a settle, so the bound needs the task loop closed")

    # Real PARK, for the record: total EE motion on arming = the 1.27 mm y
    # correction plus the (much smaller) leakage above.
    arm = new_arm()
    p_park = ee(THETALIST_PARK)
    tot = 0.0
    for _ in range(int(20 / NOMINAL_DT)):
        arm.velocity_step(*arm.park_xz, NOMINAL_DT, **vel_kwargs())
        tot = max(tot, float(np.linalg.norm(ee(arm.theta_prev) - p_park)))
    print(f"    from the real PARK (y off by {abs(p_park[1] - arm.T_rest[1]) * 1e3:.2f} mm): "
          f"max EE displacement {tot * 1e3:.2f} mm over the settle")


# --- simulated teleop: fake camera, operator, control loop ---------------------
class FakeCamera:
    """Free-running camera on the sim clock: frame k is captured at t_k (jittered
    period around 1/cam_hz), whatever the consumer does. latest() returns the
    newest frame with t_k <= now, as PerceptionThread's publish slot would."""
    def __init__(self, wrist_fn, cam_hz, t0, duration, rng, shoulder=(0.0, 0.0)):
        n = int(duration * cam_hz * 1.5) + 10
        self.t = t0 + np.cumsum(rng.uniform(0.8, 1.2, size=n) / cam_hz)
        self.wrist_fn = wrist_fn
        self.shoulder = SimpleNamespace(x=shoulder[0], y=shoulder[1])
        self.error = None

    def latest(self):
        k = int(np.searchsorted(self.t, CLOCK.t, side="right")) - 1
        if k < 0:
            return None
        wx, wy = self.wrist_fn(self.t[k])
        return SimpleNamespace(shoulder=self.shoulder, wrist=SimpleNamespace(x=wx, y=wy),
                               visibility=0.99, frame_id=k, timestamp=self.t[k],
                               annotated_frame=None)


ARM_LEN = 0.7


def wrist_for(xz):
    """Inverse of RobotArm.map_target (shoulder at the origin): the wrist that
    maps to task-space point xz, up to the one-euro filter's lag."""
    d = np.asarray(xz) - WS_CENTER
    r = np.linalg.norm(d)
    u = d / r
    frac = (r - WS_RMIN) / (MAP_RMAX - WS_RMIN)
    ext = np.interp(frac, [0.0, RADIUS_BREAK_FRAC, 1.0], [0.0, EXT_BREAK_FRAC, 1.0])
    length = ARM_LEN * (EXT_MIN_FRAC + ext * (1.0 - EXT_MIN_FRAC))
    return length * u[0], -length * u[1]       # MediaPipe y is down


def operator_path(park_xz, t0, hold_s=1.5, move_s=8.0, freq=0.25):
    """Hold the ready pose (arms the gate), then a smooth reach-and-raise and back:
    radius 0.206 -> 0.29 m and angle -69 -> -15 deg, raised-cosine at `freq` Hz."""
    r0, a0 = np.linalg.norm(park_xz - WS_CENTER), np.degrees(np.arctan2(*(park_xz - WS_CENTER)[::-1]))

    def xz_at(t):
        s = t - t0 - hold_s
        if s <= 0:
            return park_xz
        w = 0.5 * (1 - np.cos(2 * np.pi * freq * min(s, move_s)))
        return polar_xz(r0 + w * (0.29 - r0), a0 + w * (-15.0 - a0))

    return xz_at, (lambda t: wrist_for(xz_at(t)))


def simulate(teleop_cls, cfg, cam_hz, seconds, seed, ctrl_jitter_ms=2.0, freq=0.25, hold_s=1.5):
    """Drives get_action() at ~30 Hz (jittered) against a free-running camera.
    Returns (t, actions (T,5) deg, armed flags, target xz per tick)."""
    rng = np.random.default_rng(seed)
    CLOCK.t = 1000.0
    teleop = teleop_cls(cfg)
    teleop.arm.arm_length = ARM_LEN
    xz_at, wrist_fn = operator_path(teleop.arm.park_xz, CLOCK.t, hold_s=hold_s, freq=freq)
    teleop.perception = FakeCamera(wrist_fn, cam_hz, CLOCK.t, seconds, rng)
    teleop.configure()
    keys = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos"]
    ts, acts, armed, tgt = [], [], [], []
    while CLOCK.t - 1000.0 < seconds:
        with contextlib.redirect_stdout(io.StringIO()):    # mute the gate's terminal feedback
            a = teleop.get_action()
        ts.append(CLOCK.t)
        acts.append([a[k] for k in keys])
        armed.append(teleop._armed)
        tgt.append(xz_at(CLOCK.t))
        CLOCK.t += NOMINAL_DT + rng.normal(0.0, ctrl_jitter_ms * 1e-3)
    return np.array(ts), np.array(acts), np.array(armed), np.array(tgt)


def jerk_metrics(t, q, mask):
    """Finite-difference velocity/accel/jerk of the commanded joint angles (deg)
    on the measured time base, over the masked (armed, moving) span."""
    t, q = t[mask], q[mask]
    v = np.diff(q, axis=0) / np.diff(t)[:, None]
    tm = 0.5 * (t[1:] + t[:-1])
    a = np.diff(v, axis=0) / np.diff(tm)[:, None]
    tm2 = 0.5 * (tm[1:] + tm[:-1])
    j = np.diff(a, axis=0) / np.diff(tm2)[:, None]
    moving = np.any(np.abs(np.diff(q, axis=0)) > 0, axis=1)
    return {"jerk_rms": float(np.sqrt(np.mean(j ** 2))),
            "accel_rms": float(np.sqrt(np.mean(a ** 2))),
            "vel_peak": float(np.abs(v).max()),
            "hold_frac": float(1.0 - moving.mean())}


def _teleop_cls():
    from lerobot_teleoperator_markerless.markerless import MarkerlessTeleop
    from lerobot_teleoperator_markerless.config import MarkerlessTeleopConfig
    return MarkerlessTeleop, MarkerlessTeleopConfig


# --- (d) position path unchanged ----------------------------------------------
def _head_teleop_cls(ref):
    """MarkerlessTeleop as of git `ref`, built against `ref`'s bridge.py, loaded
    in-process without touching the working tree."""
    def show(path):
        return subprocess.run(["git", "show", f"{ref}:{path}"], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout
    hb = types.ModuleType("bridge_at_ref")
    exec(compile(show("bridge/bridge.py"), f"{ref}:bridge/bridge.py", "exec"), hb.__dict__)
    saved = sys.modules["bridge.bridge"]
    sys.modules["bridge.bridge"] = hb
    try:
        hm = types.ModuleType("markerless_at_ref")
        exec(compile(show("lerobot_teleoperator_markerless/markerless.py"),
                     f"{ref}:markerless.py", "exec"), hm.__dict__)
    finally:
        sys.modules["bridge.bridge"] = saved
    return hm.MarkerlessTeleop


def _replay_pre_v4(cam_hz, seconds, seed, cfg):
    """Pre-V4 get_action semantics on a bare RobotArm: map every fresh frame,
    gate until armed, solve on fresh frames once armed, else hold theta_prev."""
    rng = np.random.default_rng(seed)
    CLOCK.t = 1000.0
    arm = new_arm()
    arm.arm_length = ARM_LEN
    _, wrist_fn = operator_path(arm.park_xz, CLOCK.t)
    cam = FakeCamera(wrist_fn, cam_hz, CLOCK.t, seconds, rng)
    last_id, armed, count, out = -1, False, 0, []
    while CLOCK.t - 1000.0 < seconds:
        snap = cam.latest()
        if snap is not None and snap.frame_id != last_id and snap.visibility >= cfg.vis_thresh:
            last_id = snap.frame_id
            x, z = arm.map_target(snap.shoulder, snap.wrist)
            if armed:
                arm.solve(x, z)
            else:
                if np.linalg.norm(np.array([x, z]) - arm.park_xz) <= cfg.gate_eps:
                    count += 1
                    armed = count >= cfg.gate_n_frames
                else:
                    count = 0
        out.append(np.degrees(arm.theta_prev))
        CLOCK.t += NOMINAL_DT + rng.normal(0.0, 2.0e-3)
    return np.array(out)


def check_d(ref):
    print(f"(d) control_law=position is unchanged")
    Teleop, Cfg = _teleop_cls()
    cfg = Cfg(control_law="position", log_every_s=0)
    _, act, armed, _ = simulate(Teleop, cfg, cam_hz=20.0, seconds=8.0, seed=SEED)
    assert armed.any(), "gate never armed in the simulation"
    ref_arm = _replay_pre_v4(20.0, 8.0, SEED, cfg)
    assert np.array_equal(act, ref_arm), np.abs(act - ref_arm).max()
    print(f"    vs bare-RobotArm replay of the pre-V4 logic: bit-identical over {len(act)} ticks")
    try:
        OldTeleop = _head_teleop_cls(ref)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"    vs git {ref}: SKIPPED (git unavailable: {e})")
        return
    _, act_old, _, _ = simulate(OldTeleop, cfg, cam_hz=20.0, seconds=8.0, seed=SEED)
    assert np.array_equal(act, act_old), np.abs(act - act_old).max()
    print(f"    vs MarkerlessTeleop + bridge at git {ref}: bit-identical over {len(act)} ticks")


# --- (e) perception cadence: before/after -------------------------------------
def check_e(plots):
    print("(e) cadence: free-running camera vs ~30 Hz control (2 ms jitter), 8 s of motion scored")
    Teleop, Cfg = _teleop_cls()
    print("    hold = seconds at the ready pose after arming before moving (12 s lets the")
    print("    velocity law's null settle finish first; 1.5 s moves during it)")
    results = {}
    for cam_hz, freq, hold in ((20.0, 0.25, 1.5), (15.0, 0.25, 1.5), (20.0, 0.125, 1.5),
                               (20.0, 0.25, 12.0)):
        print(f"    camera {cam_hz:g} Hz, operator path {freq} Hz, hold {hold:g} s:")
        for law in ("position", "velocity"):
            cfg = Cfg(control_law=law, log_every_s=0)
            t, q, armed, tgt = simulate(Teleop, cfg, cam_hz=cam_hz, seconds=hold + 8.5,
                                        seed=SEED + 1, freq=freq, hold_s=hold)
            # Score the moving span only (from the end of the hold).
            mask = (t - t[0]) >= hold + 0.4
            assert armed[mask].all()
            m = jerk_metrics(t, q[:, 1:4], mask)
            ee_xz = np.array([ee(np.radians(qq))[[0, 2]] for qq in q[mask]])
            m["track_rms_mm"] = float(np.sqrt(np.mean(np.sum((ee_xz - tgt[mask]) ** 2, axis=1))) * 1e3)
            results[(cam_hz, freq, hold, law)] = (m, t, q, armed)
            print(f"      {law:<8}: jerk RMS {m['jerk_rms']:10.0f} deg/s^3 | "
                  f"accel RMS {m['accel_rms']:7.0f} deg/s^2 | peak vel {m['vel_peak']:6.1f} deg/s | "
                  f"hold ticks {100 * m['hold_frac']:4.1f}% | EE-to-target RMS {m['track_rms_mm']:.1f} mm")
        mp, mv = results[(cam_hz, freq, hold, "position")][0], results[(cam_hz, freq, hold, "velocity")][0]
        print(f"      -> jerk RMS ratio position/velocity = {mp['jerk_rms'] / mv['jerk_rms']:.1f}x")
        assert mv["jerk_rms"] < mp["jerk_rms"], "velocity path is not smoother"
        assert mv["hold_frac"] < 0.05 < mp["hold_frac"], "hold-hold-step not removed"
    if plots:
        _plot_cadence(results)


def _plot_cadence(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"position": "#257de0", "velocity": "#f47230"}
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    names = ["shoulder_lift", "elbow_flex", "wrist_flex"]
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for law in ("position", "velocity"):
        _, t, q, armed = results[(20.0, 0.25, 12.0, law)]
        tt = t - t[0]
        win = (tt >= 13.0) & (tt <= 15.0)
        lo = np.minimum(lo, q[win, 1:4].min(0))
        hi = np.maximum(hi, q[win, 1:4].max(0))
        for j, ax in enumerate(axes):
            ax.plot(tt, q[:, j + 1], drawstyle="steps-post", linewidth=1.5,
                    color=colours[law], label=law)
    for j, ax in enumerate(axes):
        ax.set_ylim(lo[j] - 2.0, hi[j] + 2.0)
        ax.set_title(names[j], loc="left", fontsize=10)
        ax.set_ylabel("command (deg)", fontsize=9)
        ax.set_xlim(13.0, 15.0)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel("time (s), simulated: camera ~20 Hz, control ~30 Hz, 2 s window mid-reach "
                        "(12 s hold after arming)")
    fig.suptitle("Commanded joint angles, position vs velocity law (simulated)", fontsize=11)
    fig.tight_layout()
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    path = MEDIA_DIR / "t3_cadence_ab.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    figure: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plots", action="store_true", help="write figures to docs/media/tests/")
    ap.add_argument("--ref", default="HEAD", help="git ref holding the pre-V4 position path")
    args = ap.parse_args()
    print(f"provisional params: kp={B.VEL_KP}/s k0={B.VEL_K0}/s null_cap={B.VEL_NULL_CAP_DPS} deg/s "
          f"v_max={list(B.VEL_MAX_DPS)} deg/s accel_ramp={B.VEL_ACCEL_RAMP_S} s dt_max={DT_MAX * 1e3:.0f} ms\n")
    check_a()
    check_b()
    check_c()
    check_d(args.ref)
    check_e(args.plots)
    time.perf_counter = _REAL_PERF_COUNTER
    print("\nOK  velocity controller checks passed.")


if __name__ == "__main__":
    main()
