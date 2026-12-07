from dataclasses import dataclass, field

from lerobot.teleoperators.config import TeleoperatorConfig

from bridge.bridge import (VEL_KP, VEL_K0, VEL_NULL_CAP_DPS, VEL_MAX_DPS,
                           VEL_ACCEL_RAMP_S)


@TeleoperatorConfig.register_subclass("markerless")
@dataclass
class MarkerlessTeleopConfig(TeleoperatorConfig):
    """Config for the markerless (single-webcam pose) teleoperator.

    Registered as choice ``"markerless"`` so lerobot's CLI can select it via
    ``--teleop.type=markerless``; ``config.type`` then returns ``"markerless"``.
    """

    # Webcam device index for the perception thread.
    camera_index: int = 0
    # Frames (median) collected when measuring the operator's arm length.
    n_calib_frames: int = 20
    # Minimum landmark visibility to trust a frame for calibration/driving.
    vis_thresh: float = 0.5
    # One-euro filter params handed to RobotArm (jitter-vs-lag tradeoff).
    min_cutoff: float = 1.0
    beta: float = 1.5
    # Ready-pose gate: teleop stays parked until the mapped target sits within
    # gate_eps metres of PARK's end-effector (x, z) for gate_n_frames
    # CONSECUTIVE frames. Kills the startup task-space lunge ("Jerk B").
    gate_eps: float = 0.035      # m; PLAN suggests 2-3 cm
    gate_n_frames: int = 8       # PLAN suggests 5-10

    # Control-rate telemetry. get_action() measures the wall-clock gap between
    # calls, which is the real control period: lerobot-record paces the loop, and
    # that rate is NOT the camera rate. The velocity controller integrates against
    # this measured dt rather than an assumed 1/fps.
    # Expected control rate, from whatever drives get_action (lerobot-record's
    # --dataset.fps, or DT in tests/teleop_live.py).
    nominal_fps: float = 30.0
    # A tick whose measured dt exceeds this multiple of nominal is a
    # discontinuity (first tick, a pause, a hiccup), not a control interval:
    # the velocity law skips it and re-ramps from rest. 2.0 (66.7 ms at 30 fps)
    # keeps the worst single step v_max * dt_max under lerobot's
    # max_relative_target of 10 deg with the set C caps (elbow 8.4 deg, lift
    # 8.0 deg). Ticks of 67-100 ms now count as stalls: check the "over" count
    # in the [rate] telemetry during the hardware A/B.
    dt_max_factor: float = 2.0
    # Seconds between throttled rate/dt log lines; 0 disables the telemetry.
    log_every_s: float = 2.0

    # --- control law (PLAN T3, A/B flag) -----------------------------------
    # "position": the pre-T3 path, iterate-to-convergence IK on each NEW frame
    #             (hold, hold, step). Kept as the instant rollback and the T6
    #             "before" arm of the matched pair.
    # "velocity": one damped J+ step per tick toward the latest target,
    #             integrated against the measured dt (RobotArm.velocity_step).
    # Select from the CLI with --teleop.control_law=velocity.
    control_law: str = "position"
    # Velocity-law parameters. Defaults live in bridge/bridge.py (VEL_*), and
    # the caps and ramp are decided, the gains still PROVISIONAL (see the notes
    # there and agent-tickets/decisions.md). Units as named: gains in
    # 1/s, speeds in deg/s (lerobot's unit; converted to rad/s at the call).
    vel_kp: float = VEL_KP
    vel_k0: float = VEL_K0
    vel_null_cap_dps: float = VEL_NULL_CAP_DPS
    vel_max_dps: list[float] = field(default_factory=lambda: list(VEL_MAX_DPS))
    vel_accel_ramp_s: float = VEL_ACCEL_RAMP_S
