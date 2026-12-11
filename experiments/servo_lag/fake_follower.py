"""Fake SO-101 follower for the offline test of logged_run.py. No hardware, no lerobot.

Follows experiments/rai_offset_compliance/fake_bus.py's pattern (every bus call advances a clock by
a latency; torque, Lock and P/I/D are tracked per motor; P/I/D writes with torque on are refused),
and adds what logged_run needs:
  * send_action copies lerobot 0.5.1 SOFollower.send_action: with max_relative_target set it calls
    self.bus.sync_read("Present_Position") and clips goal to present +- M per motor, raising
    TypeError for a non-float M (robots/utils.py ensure_safe_goal_position), then writes the goal
    and RETURNS the clipped action;
  * connect() mimics configure(): torque off, P=16/I=0/D=32, Acceleration 254, gripper limits, torque on;
  * bus.connect / bus.disconnect(disable_torque) and bus.read(name, motor, normalize=..., num_retry=...)
    over a per-motor register file with lerobot's STS register names (unknown name -> KeyError);
  * a servo model taken from experiments/servo_lag/clamp_sim.py (ILLUSTRATIVE, not identified):
    duty = clip(3.05 P (goal - pos), +-970), speed = v_nl (|duty| - duty_g)/1000 sign(duty) above the
    dead band duty_g, which fades to 0 within 30 deg of PARK (the limp rest is the gravity equilibrium);
    Present_Load = duty, Present_Current = |duty| x 1 A full scale, sign in bit 15;
  * fault injection: on_sync_read(name) callback, inject_current_mA, inject_temp_c.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from experiments.rai_offset_compliance.common import ALL_JOINTS, PARK_ACTION_GRIPPER0
from experiments.rai_offset_compliance.config import CURRENT_LSB_MA

K_PER_P = 3.05                 # 0.1 % duty per deg per unit P (measured, servo-tracking-lag.md 2.2)
MAX_DUTY = 970.0
V_NL = 180.0                   # deg/s, mid of the 120/180/250 bracket
DUTY_G = np.array([0.0, 200.0, 120.0, 30.0, 0.0, 0.0])
I_FULL_MA = 1000.0
SIM_DT = 0.002
LATENCY_READ = 0.0011          # ~ the RAI loop's 4 bus ops in ~4.6 ms on the real arm
LATENCY_WRITE = 0.0008

REG_DEFAULTS = {
    "Model_Number": 777, "Firmware_Major_Version": 3, "Firmware_Minor_Version": 10,
    "Goal_Velocity": 0, "Acceleration": 0, "Maximum_Acceleration": 0, "Torque_Limit": 1000,
    "Max_Torque_Limit": 1000, "CW_Dead_Zone": 0, "CCW_Dead_Zone": 0, "Minimum_Startup_Force": 16,
    "P_Coefficient": 32, "D_Coefficient": 32, "I_Coefficient": 0, "Present_Voltage": 52,
    "Torque_Enable": 0, "Operating_Mode": 0, "Protection_Current": 500, "Overload_Torque": 80,
    "Max_Temperature_Limit": 70, "Present_Temperature": 31, "Lock": 1,
}


class FakeBus:
    def __init__(self, robot):
        self.r = robot
        self.events: list = []
        self.is_connected = False
        self.on_sync_read = None
        self.inject_current_mA: dict = {}
        self.inject_temp_c = None

    # -- connection (dump mode uses these directly) ---------------------
    def connect(self, handshake: bool = True):
        if self.is_connected:
            raise RuntimeError("already connected")
        self.is_connected = True
        self.events.append(("bus_connect", handshake))

    def disconnect(self, disable_torque: bool = True):
        if disable_torque:
            self.disable_torque()
        self.is_connected = False
        self.events.append(("bus_disconnect", disable_torque))

    # -- registers --------------------------------------------------------
    def _reg(self, name, motor):
        regs = self.r.regs[motor]
        if name not in regs:
            raise KeyError(f"Address for '{name}' not found in sts3215 control table.")
        if name == "Torque_Enable":
            return int(self.r.tq[ALL_JOINTS.index(motor)])
        return regs[name]

    def read(self, name, motor, *, normalize=True, num_retry=0):
        self._need()
        self.r._advance()
        self.r.clock.sleep(LATENCY_READ)
        return self._reg(name, motor)

    def write(self, name, motor, value, *, normalize=True, num_retry=0):
        self._need()
        self.r._advance()
        i = ALL_JOINTS.index(motor)
        if name == "Torque_Enable":
            self.r.tq[i] = bool(value)
        elif name in ("P_Coefficient", "I_Coefficient", "D_Coefficient") and self.r.tq[i]:
            raise RuntimeError("fake bus: PID write with torque enabled (lerobot always disables first)")
        else:
            if name not in self.r.regs[motor]:
                raise KeyError(name)
            self.r.regs[motor][name] = int(value)
        self.events.append(("write", name, motor, int(value), self.r.phase_tag))
        self.r.clock.sleep(LATENCY_WRITE)

    def sync_write(self, name, values, *, normalize=True, num_retry=0):
        self._need()
        self.r._advance()
        vals = values if isinstance(values, dict) else {m: values for m in ALL_JOINTS}
        if name == "Goal_Position":
            for m, v in vals.items():
                self.r.goal[ALL_JOINTS.index(m)] = float(v)
        elif name == "Torque_Enable":
            for m, v in vals.items():
                self.r.tq[ALL_JOINTS.index(m)] = bool(v)
            self.events.append(("sync_write", name, dict(vals), self.r.phase_tag))
        else:
            raise NotImplementedError(name)
        self.r.clock.sleep(LATENCY_WRITE)

    def sync_read(self, name, motors=None, *, normalize=True, num_retry=0):
        self._need()
        if self.on_sync_read is not None:
            self.on_sync_read(name)
        self.r._advance()
        self.r.clock.sleep(LATENCY_READ)
        self.r._advance()
        r = self.r
        if name == "Present_Position":
            return {m: float(r.pos[i]) for i, m in enumerate(ALL_JOINTS)}
        if name == "Present_Load":
            return {m: int(round(r.duty[i])) for i, m in enumerate(ALL_JOINTS)}
        if name == "Present_Current":
            out = {}
            for i, m in enumerate(ALL_JOINTS):
                ma = abs(r.duty[i]) / 1000.0 * I_FULL_MA
                ma = self.inject_current_mA.get(m, ma)
                cnt = int(round(abs(ma) / CURRENT_LSB_MA))
                out[m] = cnt | 0x8000 if r.duty[i] < 0 else cnt
            return out
        if name == "Present_Voltage":
            return {m: int(r.regs[m]["Present_Voltage"]) for m in ALL_JOINTS}
        if name == "Present_Temperature":
            t = self.inject_temp_c
            return {m: int(t if t is not None else r.regs[m]["Present_Temperature"]) for m in ALL_JOINTS}
        if name == "Torque_Enable":
            return {m: int(r.tq[i]) for i, m in enumerate(ALL_JOINTS)}
        raise NotImplementedError(name)

    def disable_torque(self, motors=None, num_retry=0):
        self.r._advance()
        self.r.tq[:] = False
        for m in ALL_JOINTS:
            self.r.regs[m]["Lock"] = 0
        self.events.append(("torque", False, self.r.phase_tag))

    def enable_torque(self, motors=None, num_retry=0):
        self.r._advance()
        self.r.tq[:] = True
        for m in ALL_JOINTS:
            self.r.regs[m]["Lock"] = 1
        self.events.append(("torque", True, self.r.phase_tag))

    @contextmanager
    def torque_disabled(self, motors=None):
        self.disable_torque(motors)
        try:
            yield
        finally:
            self.enable_torque(motors)

    def _need(self):
        if not self.is_connected:
            raise ConnectionError("fake bus: not connected")


class FakeFollower:
    """Stands in for lerobot.robots.so_follower.SO101Follower (use_degrees=True)."""

    def __init__(self, clock, max_relative_target=None, start_pos=None):
        self.clock = clock
        self.max_relative_target = max_relative_target
        park = PARK_ACTION_GRIPPER0
        self.pos = np.array(start_pos if start_pos is not None else [park[f"{j}.pos"] for j in ALL_JOINTS], float)
        self.goal = self.pos.copy()
        self.duty = np.zeros(6)
        self.tq = np.zeros(6, bool)               # powered up limp
        self.regs = {j: dict(REG_DEFAULTS) for j in ALL_JOINTS}
        self.regs["gripper"]["Max_Torque_Limit"] = 1000
        self.phase_tag = "pre"
        self._t_sim = clock.time()
        self.bus = FakeBus(self)
        self.n_send = 0

    def connect(self, calibrate: bool = True):
        self.bus.connect()
        self._t_sim = self.clock.time()
        self.phase_tag = "configure"
        with self.bus.torque_disabled():           # lerobot configure()
            for j in ALL_JOINTS:
                self.regs[j]["Acceleration"] = 254
                self.regs[j]["Maximum_Acceleration"] = 254
                self.bus.write("Operating_Mode", j, 0)
                self.bus.write("P_Coefficient", j, 16)
                self.bus.write("I_Coefficient", j, 0)
                self.bus.write("D_Coefficient", j, 32)
                if j == "gripper":
                    self.bus.write("Max_Torque_Limit", j, 500)
                    self.bus.write("Protection_Current", j, 250)
                    self.bus.write("Overload_Torque", j, 25)
        self.phase_tag = "run"

    def disconnect(self):
        self.bus.disconnect(True)

    def get_observation(self):
        return {f"{k}.pos": v for k, v in self.bus.sync_read("Present_Position").items()}

    def send_action(self, action):
        goal_pos = {k.removesuffix(".pos"): v for k, v in action.items() if k.endswith(".pos")}
        M = self.max_relative_target
        if M is not None:
            present = self.bus.sync_read("Present_Position")
            if isinstance(M, float):
                cap = dict.fromkeys(goal_pos, M)
            elif isinstance(M, dict):
                cap = M
            else:
                raise TypeError(M)
            safe = {}
            for k, g in goal_pos.items():
                d = min(max(g - present[k], -cap[k]), cap[k])
                safe[k] = present[k] + d
            goal_pos = safe
        self.bus.sync_write("Goal_Position", goal_pos)
        self.n_send += 1
        return {f"{m}.pos": v for m, v in goal_pos.items()}

    # -- physics ------------------------------------------------------------
    def _advance(self):
        now = self.clock.time()
        while self._t_sim + SIM_DT <= now:
            self._step(SIM_DT)
            self._t_sim += SIM_DT

    def _step(self, h):
        park = np.array([PARK_ACTION_GRIPPER0[f"{j}.pos"] for j in ALL_JOINTS])
        for i, j in enumerate(ALL_JOINTS):
            if not self.tq[i]:
                self.duty[i] = 0.0
                self.pos[i] += (park[i] - self.pos[i]) * (1.0 - np.exp(-h / 0.3))   # limp: sinks to PARK
                continue
            k = K_PER_P * self.regs[j]["P_Coefficient"]
            duty = float(np.clip(k * (self.goal[i] - self.pos[i]), -MAX_DUTY, MAX_DUTY))
            self.duty[i] = duty
            g = DUTY_G[i] * min(1.0, abs(self.pos[i] - park[i]) / 30.0)   # PARK = limp = gravity equilibrium
            drive = duty - g if duty > g else (duty + g if duty < -g else 0.0)
            self.pos[i] += V_NL * drive / 1000.0 * h
