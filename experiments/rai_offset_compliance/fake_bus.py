"""Fake SO-101 follower for --dry-run and the offline tests.

Mimics the small slice of the lerobot API that run_trial uses:
  robot.connect(calibrate=False) / disconnect()
  robot.send_action({"<joint>.pos": deg}) / robot.get_observation()
  robot.bus.sync_read(name) / read(name, motor) / write(name, motor, value)
  robot.bus.disable_torque() / enable_torque() / torque_disabled()

Model (QUALITATIVE ONLY, constants are invented, not identified from hardware):
  * each joint: servo torque = clip(kp*P*err_steps - kd*D*vel, +-1000 permille) * tau_stall
  * Present_Current ~ |duty| * I_stall (unsigned, like lerobot returns it), Present_Load signed
  * a rigid-ish wall: spring-damper in task space along `direction`, penetration measured from
    the contact pose (+ fake_wall_offset_m), force mapped to joint torque by a numerical Jacobian
  * no gravity while torque is on (a limp joint sinks to PARK, first order), no friction/dead-zone, no backlash
Time is virtual: every bus call advances a VirtualClock by a latency, so the logger's
achievable rate in a dry run is ~100-150 Hz and 40 trials run in about a minute.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from experiments.rai_offset_compliance.common import (ALL_JOINTS, ARM_JOINTS, PARK_ACTION_GRIPPER0, bridge,
                                                      deg_to_urdf_rad, fk_xyz)
from experiments.rai_offset_compliance.config import CURRENT_LSB_MA, RESTORE_GAIN

STEPS_PER_DEG = 4096.0 / 360.0
INERTIA = np.array([0.02, 0.03, 0.015, 0.005, 0.002, 0.001])
TAU_STALL = 3.0           # N m at 1000 permille
I_STALL_MA = 1000.0
KP0 = 0.5                 # permille per (P * step)
KD0 = 0.004               # permille per (D * step/s)
SIM_DT = 0.0025
LATENCY_READ = 0.0020
LATENCY_WRITE = 0.0010


class FakeBus:
    def __init__(self, robot):
        self.r = robot
        self.events: list = []
        # fault injection (used by test_offline; all off by default)
        self.fail_write_motors: set = set()         # bus.write of Torque_Enable/Lock on these motors raises ConnectionError
        self.fail_sync_write: bool = False          # bus.sync_write raises ConnectionError
        self.reverse_current_motors: set = set()    # Present_Current comes back with bit 15 set (sign-magnitude)
        self.on_sync_read = None                    # callable(name) run at the top of every sync_read

    # -- registers -----------------------------------------------------
    def write(self, name, motor, value, **kw):
        self.r._advance()
        if name in ("Torque_Enable", "Lock") and motor in self.fail_write_motors:
            self.events.append(("write_failed", name, motor))
            raise ConnectionError(f"fake bus: write {name} on {motor} failed")
        if name == "Torque_Enable":
            self.r.tq[ALL_JOINTS.index(motor)] = bool(value)
            self.events.append(("torque_motor", motor, bool(value), self.r.clock.time()))
            self.r.clock.sleep(LATENCY_READ)
            return
        if name in ("P_Coefficient", "I_Coefficient", "D_Coefficient") and self.r.tq[ALL_JOINTS.index(motor)]:
            raise RuntimeError("fake bus: PID write with torque enabled (lerobot always disables first)")
        if name in ("P_Coefficient", "I_Coefficient", "D_Coefficient"):
            self.r.pid[motor][name[0]] = int(value)
            self.events.append(("write", name, motor, int(value)))
        else:
            self.events.append(("write", name, motor, value))
        self.r.clock.sleep(LATENCY_READ)

    def read(self, name, motor, **kw):
        self.r._advance()
        self.r.clock.sleep(LATENCY_READ)
        if name in ("P_Coefficient", "I_Coefficient", "D_Coefficient"):
            return self.r.pid[motor][name[0]]
        raise NotImplementedError(name)

    def sync_write(self, name, values, **kw):
        self.r._advance()
        if self.fail_sync_write:
            self.events.append(("sync_write_failed", name))
            raise ConnectionError("fake bus: sync_write failed")
        if name != "Torque_Enable":
            raise NotImplementedError(name)
        vals = values if isinstance(values, dict) else {m: values for m in ALL_JOINTS}
        for m, v in vals.items():
            self.r.tq[ALL_JOINTS.index(m)] = bool(v)
        self.events.append(("torque", False, self.r.clock.time()) if not any(vals.values()) else ("torque", True, self.r.clock.time()))
        self.r.clock.sleep(LATENCY_WRITE)

    def sync_read(self, name, motors=None, **kw):
        if self.on_sync_read is not None:
            self.on_sync_read(name)
        self.r._advance()
        self.r.clock.sleep(LATENCY_READ)
        self.r._advance()
        r = self.r
        if name == "Present_Position":
            return {m: float(r.pos[i]) for i, m in enumerate(ALL_JOINTS)}
        if name == "Present_Current":
            out = {m: int(max(0, round(r.cur[i] + r.rng.normal(0, 2)))) for i, m in enumerate(ALL_JOINTS)}
            for m in self.reverse_current_motors:
                out[m] = out[m] | 0x8000
            return out
        if name == "Torque_Enable":
            return {m: int(r.tq[i]) for i, m in enumerate(ALL_JOINTS)}
        if name == "Present_Load":
            return {m: int(round(r.load[i] + r.rng.normal(0, 3))) for i, m in enumerate(ALL_JOINTS)}
        if name == "Present_Temperature":
            T = r.cfg.fake_inject_temp_c if (r.cfg.fake_inject_temp_c is not None and r.clock.time() > 3.0) else 32
            return {m: int(T) for m in ALL_JOINTS}
        raise NotImplementedError(name)

    def disable_torque(self, motors=None, *a, **kw):
        self.r._advance()
        if motors is None:
            self.r.torque_on = False
        else:
            for m in ([motors] if isinstance(motors, str) else motors):
                self.r.tq[ALL_JOINTS.index(m)] = False
        self.events.append(("torque", False, self.r.clock.time()))

    def enable_torque(self, *a, **kw):
        self.r._advance()
        self.r.goal = self.r.pos.copy()
        self.r.torque_on = True
        self.events.append(("torque", True, self.r.clock.time()))

    @contextmanager
    def torque_disabled(self, *a, **kw):
        self.disable_torque()
        try:
            yield
        finally:
            self.enable_torque()


class FakeFollower:
    """Stands in for lerobot.robots.so_follower.SO101Follower."""

    def __init__(self, cfg, clock, contact_xyz, direction):
        self.cfg = cfg
        self.clock = clock
        self.rng = np.random.default_rng(cfg.fake_seed)
        park = PARK_ACTION_GRIPPER0
        self.pos = np.array([park[f"{j}.pos"] for j in ALL_JOINTS], float)   # deg
        self.vel = np.zeros(6)
        self.goal = self.pos.copy()
        self.tq = np.ones(6, bool)                      # per-motor torque enable
        self.pid = {j: {"P": RESTORE_GAIN.P, "I": RESTORE_GAIN.I, "D": RESTORE_GAIN.D} for j in ALL_JOINTS}
        self.cur = np.zeros(6)
        self.load = np.zeros(6)
        self.contact = np.asarray(contact_xyz, float) + cfg.fake_wall_offset_m * np.asarray(direction, float)
        self.dir = np.asarray(direction, float)
        self.k_wall = cfg.fake_wall_k_n_per_m
        self.c_wall = 20.0
        self.wall_force_n = 0.0
        self._t_sim = 0.0
        self.connected = False
        self.bus = FakeBus(self)
        self.n_send = 0

    # -- lerobot-like API ----------------------------------------------
    @property
    def torque_on(self) -> bool:
        """True while ANY motor still has torque (so `not robot.torque_on` means all are off)."""
        return bool(self.tq.any())

    @torque_on.setter
    def torque_on(self, v: bool) -> None:
        self.tq[:] = bool(v)

    def connect(self, calibrate: bool = True):
        self.connected = True
        self._t_sim = self.clock.time()
        # lerobot's configure() writes P=16, I=0, D=32 on connect
        with self.bus.torque_disabled():
            for j in ALL_JOINTS:
                self.pid[j] = {"P": RESTORE_GAIN.P, "I": RESTORE_GAIN.I, "D": RESTORE_GAIN.D}

    def disconnect(self):
        self.bus.disable_torque()
        self.connected = False

    def get_observation(self):
        return {f"{k}.pos": v for k, v in self.bus.sync_read("Present_Position").items()}

    def send_action(self, action):
        self._advance()
        for i, j in enumerate(ALL_JOINTS):
            k = f"{j}.pos"
            if k in action:
                self.goal[i] = action[k]
        self.clock.sleep(LATENCY_WRITE)
        self.n_send += 1
        return action

    # -- physics -------------------------------------------------------
    def _servo_duty(self):
        duty = np.zeros(6)
        for i, j in enumerate(ALL_JOINTS):
            p = self.pid[j]
            err = (self.goal[i] - self.pos[i]) * STEPS_PER_DEG
            vel = self.vel[i] * STEPS_PER_DEG
            duty[i] = np.clip(KP0 * p["P"] * err - KD0 * p["D"] * vel, -1000, 1000)
        return duty

    def _wall_torque(self):
        th = deg_to_urdf_rad(self.pos[:5])
        p = fk_xyz(th)
        pen = float((p - self.contact) @ self.dir)
        self.wall_force_n = 0.0
        if pen <= 0.0:
            return np.zeros(6)
        # numerical position Jacobian (3x5), only evaluated in contact
        J = np.zeros((3, 5))
        for k in range(5):
            dth = th.copy()
            dth[k] += 1e-5
            J[:, k] = (fk_xyz(dth) - p) / 1e-5
        vn = float(self.dir @ (J @ np.radians(self.vel[:5])))
        F = self.k_wall * pen + self.c_wall * max(0.0, vn)
        self.wall_force_n = F
        tau = np.zeros(6)
        tau[:5] = J.T @ (-F * self.dir)
        return tau

    def _advance(self):
        now = self.clock.time()
        while self._t_sim + SIM_DT <= now:
            self._step(SIM_DT)
            self._t_sim += SIM_DT

    def _step(self, dt):
        duty = self._servo_duty()
        duty[~self.tq] = 0.0
        tau = duty / 1000.0 * TAU_STALL + self._wall_torque() - 0.02 * np.radians(self.vel)
        tau[5] = 0.0
        acc = tau / INERTIA                               # rad/s^2
        self.vel += np.degrees(acc) * dt
        self.vel[5] = 0.0
        self.pos += self.vel * dt
        if not self.tq.all():
            # limp joints hold still on the fake (no gravity model), so park stays put
            self.vel[~self.tq] = 0.0
            # a limp arm sinks to the gravity rest pose, which the repo treats as PARK (first-order, tau 0.3 s)
            park = np.array([PARK_ACTION_GRIPPER0[f"{j}.pos"] for j in ALL_JOINTS])
            k = 1.0 - np.exp(-dt / 0.3)
            self.pos[~self.tq] += (park[~self.tq] - self.pos[~self.tq]) * k
        scale = self.cfg.fake_inject_current_scale
        self.cur = np.abs(duty) / 1000.0 * I_STALL_MA / CURRENT_LSB_MA * scale
        self.load = duty.copy()


def make_fake(cfg, clock, contact_xyz, direction) -> FakeFollower:
    return FakeFollower(cfg, clock, contact_xyz, direction)
