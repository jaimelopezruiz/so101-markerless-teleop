"""Oracle end-effector trajectory in task space, solved to joint space.

Straight line from a start pose to the contact pose along `direction`, with the
final target shifted by delta further along `direction` (into the stop), then a
hold, then the reverse path. IK/FK are the repo's own (urdf.parser.findMnS via
bridge, IKinBodyDLS with position_only=True), the same call pattern as
bridge.RobotArm.solve but with a tight tolerance (ev=ik_tol_m, not 1e-2).

Retiming: IK is solved on a dense path (1 mm spacing). Each segment takes
max(ds / cart_speed, max|dtheta| / max_joint_speed), so the joint speed limit is
enforced by slowing the path, never by clipping. Waypoints are then sampled at
traj_rate_hz and every one is validated (FK error, joint limits, speed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from experiments.rai_offset_compliance.common import (  # noqa: E402
    ARM_JOINTS, bridge, deg_to_urdf_rad, fk_xyz, fk_xyz_from_deg, theta_to_action)
from experiments.rai_offset_compliance.config import ExperimentConfig
from kinematics.core import FKinBody
from kinematics.ik import IKinBodyDLS


class PlanError(Exception):
    pass


@dataclass
class Plan:
    t: np.ndarray            # (N,) s
    theta: np.ndarray        # (N,5) URDF rad
    deg: np.ndarray          # (N,5) lerobot deg
    s: np.ndarray            # (N,) progress along the line from start (m)
    start_xyz: np.ndarray
    contact_xyz: np.ndarray
    direction: np.ndarray
    delta_m: float
    approach_dist_m: float
    phases: dict             # name -> (t0, t1)
    t_contact_nominal: float
    in_contact_nominal_s: float
    gripper: float
    stats: dict

    def command_deg(self, t: float) -> np.ndarray:
        return np.array([np.interp(t, self.t, self.deg[:, j]) for j in range(5)])

    def command_s(self, t: float) -> float:
        return float(np.interp(t, self.t, self.s))

    def phase_at(self, t: float) -> str:
        for name, (a, b) in self.phases.items():
            if a <= t < b:
                return name
        return "end"

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    def start_action(self) -> dict:
        return theta_to_action(self.theta[0], self.gripper)

    def meta(self) -> dict:
        return {
            "start_xyz_m": self.start_xyz.tolist(),
            "contact_xyz_m": self.contact_xyz.tolist(),
            "direction": self.direction.tolist(),
            "delta_mm": self.delta_m * 1e3,
            "approach_dist_m": self.approach_dist_m,
            "phases": {k: list(v) for k, v in self.phases.items()},
            "t_contact_nominal_s": self.t_contact_nominal,
            "in_contact_nominal_s": self.in_contact_nominal_s,
            "duration_s": self.duration,
            "n_waypoints": int(len(self.t)),
            "start_joints_deg": self.deg[0].tolist(),
            "target_joints_deg": self.deg[int(np.argmax(self.s))].tolist(),
            "stats": self.stats,
        }


def resolve_contact(cfg: ExperimentConfig, dry_run: bool) -> np.ndarray:
    if cfg.contact_joints_deg is not None:
        return fk_xyz_from_deg(np.asarray(cfg.contact_joints_deg, float))
    if cfg.contact_xyz_m is not None:
        return np.asarray(cfg.contact_xyz_m, float)
    if dry_run:
        return np.asarray(cfg.demo_contact_xyz_m, float)
    raise PlanError("No contact pose set. Give contact_joints_deg (from capture_pose.py) or "
                    "contact_xyz_m in the config. Refusing to run a demo pose on the real arm.")


def _ik(T_sd, seed, cfg, theta_pref):
    if cfg.lock_orientation:
        # Full-pose target. Along a line in the arm's vertical plane the 3 pitch joints set x, z and the
        # gripper pitch exactly, pan sets yaw and roll is 0, so the pose is reachable without null space.
        th, ok = IKinBodyDLS(bridge.Blist, bridge.M, T_sd, seed, bridge.limits, eomg=cfg.ik_tol_rad,
                             ev=cfg.ik_tol_m, position_only=False, maxiters=300)
        return np.asarray(th, float), bool(ok)
    th, ok = IKinBodyDLS(bridge.Blist, bridge.M, T_sd, seed, bridge.limits, ev=cfg.ik_tol_m,
                         position_only=True, theta_pref=theta_pref, k0=cfg.nullspace_gain, maxiters=300)
    return np.asarray(th, float), bool(ok)


def build_plan(cfg: ExperimentConfig, delta_mm: float, contact_xyz, *, seed_theta=None) -> Plan:
    cfg.validate()
    if abs(cfg.wrist_roll_deg) > 1e-9:
        # The gripper frame sits 7.9 mm off the wrist_roll axis, so rolling moves the end-effector
        # point (11 mm at 90 deg, 16 mm at 180 deg per G2) while the IK here neither locks nor
        # accounts for the roll. Refuse instead of letting the FK check fail late.
        raise PlanError(f"wrist_roll_deg={cfg.wrist_roll_deg} is not supported: the IK does not hold roll fixed "
                        "and roll moves the gripper frame. Keep it at 0.")
    d = cfg.direction_unit()
    delta = delta_mm * 1e-3
    contact = np.asarray(contact_xyz, float)
    lock_seed = None
    if cfg.lock_orientation:
        if cfg.contact_joints_deg is None:
            raise PlanError("lock_orientation needs contact_joints_deg (the captured shape sets the orientation)")
        th_c = np.radians(np.asarray(cfg.contact_joints_deg, float))
        th_c[4] = math.radians(cfg.wrist_roll_deg)          # the plan runs at roll 0
        T_c = FKinBody(bridge.M, bridge.Blist, th_c)
        contact = T_c[:3, 3].copy()                         # contact point and orientation from the same pose
        lock_seed = th_c
    start = contact - cfg.approach_dist_m * d
    L = cfg.approach_dist_m + delta
    n = int(math.ceil(L / cfg.path_step_m)) + 1
    s_i = np.linspace(0.0, L, n)
    R_fixed = T_c[:3, :3] if cfg.lock_orientation else FKinBody(bridge.M, bridge.Blist, bridge.THETALIST_NEUTRAL)[:3, :3]
    theta_pref = np.radians(cfg.theta_pref_deg)
    lim = bridge.limits
    margin = math.radians(cfg.joint_margin_deg)

    def T_at(s):
        T = np.eye(4)
        T[:3, :3] = R_fixed
        T[:3, 3] = start + s * d
        return T

    # First point: try a few seeds, keep the first that converges inside the margins.
    rng = np.random.default_rng(0)
    seeds = [] if seed_theta is None else [np.asarray(seed_theta, float)]
    if lock_seed is not None:
        seeds.append(lock_seed)
    seeds += [bridge.THETALIST_NEUTRAL, bridge.THETALIST_PARK]
    seeds += [bridge.THETALIST_NEUTRAL + rng.normal(0, 0.3, 5) for _ in range(20)]
    th0 = None
    for sd in seeds:
        th, ok = _ik(T_at(0.0), np.clip(sd, lim[:, 0], lim[:, 1]), cfg, theta_pref)
        if ok and np.all(th > lim[:, 0] + margin) and np.all(th < lim[:, 1] - margin):
            th0 = th
            break
    if th0 is None:
        raise PlanError(f"IK failed for the start pose {start.round(4).tolist()} (unreachable?)")

    thetas = [th0]
    for i in range(1, n):
        th, ok = _ik(T_at(s_i[i]), thetas[-1], cfg, theta_pref)
        if not ok:
            raise PlanError(f"IK failed at s={s_i[i]*1e3:.1f} mm along the path")
        if np.max(np.abs(th - thetas[-1])) > math.radians(cfg.max_joint_jump_deg):
            raise PlanError(f"joint jump > {cfg.max_joint_jump_deg} deg at s={s_i[i]*1e3:.1f} mm "
                            "(IK branch flip); change the start pose or seed")
        thetas.append(th)
    thetas = np.array(thetas)
    # Roll is pinned to 0 (wrist_roll_deg is validated above). It moves the gripper frame only by the
    # small radial offset at roll 0, and the FK validation below rejects the plan if pinning it matters.
    thetas[:, 4] = math.radians(cfg.wrist_roll_deg)

    # ---- retime along the path (Cartesian speed + joint speed limit) ----
    w_max = math.radians(cfg.max_joint_speed_dps)
    ds = np.diff(s_i)
    s_mid = 0.5 * (s_i[1:] + s_i[:-1])
    v = cfg.cart_speed_mps * np.minimum(1.0, 0.3 + 0.7 * s_mid / max(cfg.ramp_in_m, 1e-9))
    dth = np.max(np.abs(np.diff(thetas, axis=0)), axis=1)
    dt_i = np.maximum(ds / v, dth / w_max)
    tcum = np.concatenate([[0.0], np.cumsum(dt_i)])
    T_app = float(tcum[-1])
    t_at_contact = float(np.interp(cfg.approach_dist_m, s_i, tcum))
    in_contact = 2.0 * (T_app - t_at_contact) + cfg.hold_s
    if in_contact > cfg.max_contact_s + 1e-9:
        raise PlanError(f"nominal time in contact {in_contact:.2f} s > max_contact_s={cfg.max_contact_s}. "
                        "Raise cart_speed_mps, lower hold_s or the delta.")

    T0 = cfg.pre_hold_s
    T1 = T0 + T_app
    T2 = T1 + cfg.hold_s
    T3 = T2 + T_app
    T4 = T3 + cfg.post_hold_s
    phases = {"pre_hold": (0.0, T0), "approach": (T0, T1), "hold": (T1, T2),
              "retreat": (T2, T3), "post": (T3, T4 + 1e-9)}

    t = np.arange(0.0, T4, 1.0 / cfg.traj_rate_hz)
    if T4 - t[-1] > 1e-6:                      # avoid a ~0 final dt (0/0 in the speed check)
        t = np.append(t, T4)
    else:
        t[-1] = T4
    s = np.empty_like(t)
    for k, tk in enumerate(t):
        if tk < T0:
            s[k] = 0.0
        elif tk < T1:
            s[k] = np.interp(tk - T0, tcum, s_i)
        elif tk < T2:
            s[k] = L
        elif tk < T3:
            s[k] = np.interp(T_app - (tk - T2), tcum, s_i)
        else:
            s[k] = 0.0
    theta_w = np.stack([np.interp(s, s_i, thetas[:, j]) for j in range(5)], axis=1)

    # ---- validation of every waypoint ----
    fk_err = np.array([np.linalg.norm(fk_xyz(theta_w[k]) - (start + s[k] * d)) for k in range(len(t))])
    if fk_err.max() > cfg.fk_tol_m:
        k = int(np.argmax(fk_err))
        raise PlanError(f"FK error {fk_err.max()*1e3:.2f} mm > {cfg.fk_tol_m*1e3:.2f} mm at waypoint {k} (t={t[k]:.2f}s)")
    if np.any(theta_w < lim[:, 0] + margin - 1e-12) or np.any(theta_w > lim[:, 1] - margin + 1e-12):
        raise PlanError("a waypoint violates the joint limits (with margin)")
    jspeed = np.degrees(np.max(np.abs(np.diff(theta_w, axis=0)), axis=1) / np.diff(t))
    if jspeed.max() > cfg.max_joint_speed_dps * 1.05:
        raise PlanError(f"joint speed {jspeed.max():.1f} deg/s exceeds limit {cfg.max_joint_speed_dps}")

    deg = np.stack([np.interp(s, s_i, np.degrees(thetas[:, j])) for j in range(5)], axis=1)
    deg = bridge.JOINT_SIGN * deg + bridge.JOINT_OFFSET
    stats = {"max_fk_err_mm": float(fk_err.max() * 1e3), "max_joint_speed_dps": float(jspeed.max()),
             "approach_time_s": T_app, "n_ik_points": int(n),
             "joint_range_deg": [np.degrees(thetas.min(axis=0)).round(2).tolist(),
                                 np.degrees(thetas.max(axis=0)).round(2).tolist()]}
    return Plan(t=t, theta=theta_w, deg=deg, s=s, start_xyz=start, contact_xyz=contact, direction=d,
                delta_m=delta, approach_dist_m=cfg.approach_dist_m, phases=phases,
                t_contact_nominal=T0 + t_at_contact, in_contact_nominal_s=in_contact,
                gripper=cfg.gripper_pos, stats=stats)


if __name__ == "__main__":
    import argparse
    import json

    from experiments.rai_offset_compliance.config import load_config

    ap = argparse.ArgumentParser(description="Build and print a plan (no hardware).")
    ap.add_argument("--delta-mm", type=float, default=0.0)
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true", help="allow the demo contact pose")
    a = ap.parse_args()
    c = load_config(a.config, a.set)
    p = build_plan(c, a.delta_mm, resolve_contact(c, a.dry_run))
    print(json.dumps(p.meta(), indent=2))
