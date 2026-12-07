"""Experiment configuration. Every value here is a DEFAULT, not a decision.

The open decisions are numbered in agent-reports/2026-12-06-rai-experiment.md.
Override any field with a JSON file (--config file.json) or --set key=value on
the command line. No YAML dependency on purpose (requirements.txt has numpy and
matplotlib only).

Honest framing: the 'gain' here is the STS3215 position-loop P coefficient set
on the three pitch joints. That is joint-level position control at different
proportional gains. It is NOT Cartesian impedance control.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Optional

# STS3215 register units (Feetech memory table; see API_NOTES.md).
CURRENT_LSB_MA = 6.5      # Present_Current: 6.5 mA per count; sign-magnitude, sign in bit 15 (see common.decode_present_current)
LOAD_LSB_PCT = 0.1        # Present_Load: 0.1 % per count, sign in bit 10 (lerobot decodes it)


@dataclass
class GainSetting:
    """Position-loop coefficients written to the STS3215 (registers 21-23, 1 byte, 0-254)."""
    P: int
    I: int = 0
    D: int = 32


# OPEN DECISION 1: which gains count as stiff / compliant.
# lerobot's SO follower writes P=16, I=0, D=32 on every connect (so_follower.py
# configure(), with the comment "Default is 32"). So 32 is the factory value,
# 16 is what Jaime's arm normally runs at. Proposal: stiff = 32, soft = 8, and
# 16 available as a named third level.
GAINS = {
    "stiff": GainSetting(P=32, I=0, D=32),
    "soft": GainSetting(P=8, I=0, D=32),
    "lerobot_default": GainSetting(P=16, I=0, D=32),
    "soft12": GainSetting(P=12, I=0, D=32),        # fallback soft level if P=8 cannot lift the arm
}

# What lerobot writes on connect; restored on exit.
RESTORE_GAIN = GainSetting(P=16, I=0, D=32)


@dataclass
class ExperimentConfig:
    # --- hardware / joints -------------------------------------------------
    pitch_joints: list = field(default_factory=lambda: ["shoulder_lift", "elbow_flex", "wrist_flex"])

    # --- task geometry (OPEN DECISIONS 2, 3) ---------------------------------
    # Contact pose = where the end effector JUST TOUCHES the fixed stop.
    # Give either contact_joints_deg (5 lerobot degrees read with torque off while
    # touching, see capture_pose.py) or contact_xyz_m (metres, URDF frame).
    # With neither set, only --dry-run is allowed (demo pose below).
    contact_joints_deg: Optional[list] = None
    contact_xyz_m: Optional[list] = None
    demo_contact_xyz_m: list = field(default_factory=lambda: [0.34, 0.0, 0.14])
    # Unit approach direction in the URDF frame (+x forward, +z up). Delta shifts the
    # final target ALONG this direction, into the stop.
    direction: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    approach_dist_m: float = 0.08      # start pose = contact - approach_dist * direction

    # --- trajectory ---------------------------------------------------------
    cart_speed_mps: float = 0.03       # Cartesian speed along the line
    ramp_in_m: float = 0.01            # speed ramps from 30 % to 100 % over this distance
    max_joint_speed_dps: float = 40.0  # per-joint speed limit; the path is slowed to respect it
    traj_rate_hz: float = 50.0         # waypoint rate (the logger and command loop run faster)
    path_step_m: float = 0.001         # IK sampling spacing along the line
    pre_hold_s: float = 1.0            # hold at the start pose (free-space baseline window)
    hold_s: float = 1.0                # hold at the shifted target (contact window)
    post_hold_s: float = 0.3
    max_contact_s: float = 3.0         # plan is rejected if nominal time in contact exceeds this
    ik_tol_m: float = 2e-4             # IKinBodyDLS linear tolerance (bridge.py uses 1e-2)
    fk_tol_m: float = 1e-3             # reject any waypoint whose FK is >1 mm off the line
    joint_margin_deg: float = 1.0      # stay this far inside URDF limits
    max_joint_jump_deg: float = 2.0    # between consecutive 1 mm IK samples (catches basin flips)
    theta_pref_deg: list = field(default_factory=lambda: [0, -37.7, 11.4, 19.2, 0])
    nullspace_gain: float = 0.3        # same as bridge.NULLSPACE_GAIN
    wrist_roll_deg: float = 0.0
    gripper_pos: float = 0.0           # lerobot gripper range 0-100; 0 = closed (pusher)

    # --- safety (OPEN DECISION 4: current limit) ------------------------------
    current_limit_mA: float = 1200.0   # per joint, unsigned Present_Current * 6.5 mA
    current_abort_consecutive: int = 2 # consecutive samples above the limit
    temp_limit_c: float = 55.0
    max_tracking_error_deg: float = 20.0
    start_tol_deg: float = 4.0         # after ramping to the start pose
    park_tol_deg: float = 1.5
    park_check_deg: float = 10.0       # max per-joint distance from PARK before a gain write (torque off ~1 s)
    ramp_step_deg: float = 3.0
    lock_orientation: bool = False     # True: hold the captured gripper orientation (full-pose IK), so every point
                                       # of the gripper, jaw tip included, moves along the commanded straight line
    ik_tol_rad: float = 2e-3           # orientation tolerance for the full-pose IK (lock_orientation)
    ramp_mode: str = "timed"          # 'timed': all joints follow one time schedule and arrive together; 'lead': old 3-deg-lead policy
    ramp_speed_dps: float = 30.0       # timed mode: speed of the joint with the largest move (others scale down)
    ramp_dt_s: float = 0.03
    temp_read_period_s: float = 0.5
    abort_action: str = "disable"      # 'disable' = torque off immediately (arm will drop)
    # On any exception or Ctrl+C the script disables torque at once (arm goes limp). This only
    # decides what happens after a trial that COMPLETED normally:
    #   False (default): torque is disabled at the end of the trial, the arm goes limp (support it).
    #   True: closed-loop ramp to the park pose with the usual current/temperature checks, torque stays on.
    ramp_to_park_on_success: bool = False
    max_tick_dt_s: float = 0.5         # watchdog: abort if one control-loop period exceeds this
    ramp_stall_s: float = 2.0          # ramp_to gives up if the gap shrinks < ramp_min_progress_deg for this long
    ramp_min_progress_deg: float = 0.2

    # --- analysis -------------------------------------------------------------
    analysis_window_frac: float = 0.5  # last fraction of the hold used as steady state

    # --- optional camera (OPEN DECISION 5): hook only, nothing implemented ------
    camera_hook: Optional[str] = None  # "package.module:callable", see run_trial.load_hook

    # --- dry-run fake servo (qualitative only, not calibrated) ----------------------
    fake_wall_k_n_per_m: float = 4000.0
    fake_wall_offset_m: float = 0.0    # true wall position error vs the contact pose
    fake_inject_current_scale: float = 1.0
    fake_inject_temp_c: Optional[float] = None
    fake_seed: int = 0

    def validate(self) -> None:
        d = self.direction_unit()
        assert abs(d @ d - 1.0) < 1e-9
        assert self.abort_action in ("disable",), "only 'disable' is implemented"
        assert self.hold_s <= 2.0 + 1e-9, "hold in contact is capped at ~2 s"
        assert self.max_tick_dt_s > 0 and self.ramp_stall_s > 0

    def direction_unit(self):
        import numpy as np
        d = np.asarray(self.direction, dtype=float)
        return d / np.linalg.norm(d)

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: Optional[str] = None, overrides: Optional[list] = None) -> ExperimentConfig:
    cfg = ExperimentConfig()
    names = {f.name for f in fields(cfg)}
    if path:
        with open(path) as fh:
            for k, v in json.load(fh).items():
                if k not in names:
                    raise KeyError(f"unknown config key {k!r}")
                setattr(cfg, k, v)
    for item in overrides or []:
        k, _, v = item.partition("=")
        if k not in names:
            raise KeyError(f"unknown config key {k!r}")
        setattr(cfg, k, json.loads(v))
    cfg.validate()
    return cfg
