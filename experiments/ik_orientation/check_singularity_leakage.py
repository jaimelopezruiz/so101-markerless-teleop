"""Numerical checks behind sections 2.4, 4.4 and the option (b) leakage note of
docs/research/ik-orientation-5dof.md. Imports kinematics/ and urdf/ read-only.

1. Singular values at the elbow-stretched configuration (elbow_flex = -73.82 deg):
   3x5 position Jacobian Jb[3:6], the 5x5 task [u_pitch, u_roll, Jb[3:6]] (pitch
   and roll held), and the full 6x5 Jb.
2. Damped-projector leakage for option (b): ||J1 N1 y|| relative to ||y|| and to
   ||N1 y|| at THETALIST_NEUTRAL, lam = 0.01, N1 from kinematics.ik.dls_operator.
3. Body pitch-axis row Jb[0:3, 1] at wrist_roll = 0, 45, 90 deg, and min sv of the
   5x5 arm-plane task at the Experiment 5 vertical pose and at (0, 30, 30, 30, 0) deg.

Run from the repo root:
    python3 -m experiments.ik_orientation.check_singularity_leakage
"""
from __future__ import annotations

import numpy as np

from kinematics.core import Adjoint, JacobianBody, TransInv
from kinematics.ik import dls_operator
from urdf.parser import findMnS

M, Slist, limits = findMnS()
Blist = np.array([Adjoint(TransInv(M)) @ Slist[:, i] for i in range(Slist.shape[1])]).T
NEUTRAL = np.radians([0.0, -37.7, 11.4, 19.2, 0.0])   # bridge.THETALIST_NEUTRAL (copied, not imported)


def arm_plane_task(Jb: np.ndarray) -> np.ndarray:
    u_p = Jb[0:3, 1] / np.linalg.norm(Jb[0:3, 1])
    u_r = -Jb[0:3, 4] / np.linalg.norm(Jb[0:3, 4])
    return np.vstack([np.vstack([u_p, u_r]) @ Jb[0:3, :], Jb[3:6, :]])


def svals(A: np.ndarray) -> np.ndarray:
    return np.linalg.svd(A, compute_uv=False)


def main() -> None:
    print("=== 1. Elbow-stretched configuration theta = (0, -10, -73.82, theta4, 20) deg ===")
    print(f"{'theta4':>7s} | {'min sv Jb[3:6] (3x5 pos)':>25s} | {'min sv 5x5 [pitch,roll,pos]':>28s} | {'min sv 6x5 Jb':>14s}")
    for th4 in (10.0, -40.0, 30.0, -5.05):
        th = np.radians([0.0, -10.0, -73.82, th4, 20.0])
        Jb = JacobianBody(Blist, th)
        print(f"{th4:7.2f} | {svals(Jb[3:6]).min():25.3e} | {svals(arm_plane_task(Jb)).min():28.3e} | {svals(Jb).min():14.3e}")
    th = np.radians([0.0, -10.0, -73.82, 10.0, 20.0])
    Jb = JacobianBody(Blist, th)
    print("  full singular values at theta4 = 10 deg:")
    print("    Jb[3:6] (3x5):", np.array2string(svals(Jb[3:6]), precision=4))
    print("    5x5 task     :", np.array2string(svals(arm_plane_task(Jb)), precision=6))
    print("    6x5 Jb       :", np.array2string(svals(Jb), precision=6))

    print("\n=== 2. Damped-projector leakage at THETALIST_NEUTRAL, lam = 0.01 ===")
    lam = 0.01
    Jb = JacobianBody(Blist, NEUTRAL)
    J1 = Jb[3:6]
    _, N1 = dls_operator(Blist, NEUTRAL, position_only=True, lam=lam)
    JN = J1 @ N1
    U, s, Vt = np.linalg.svd(JN)
    print(f"  spectral norm ||J1 N1|| = {s[0]:.5f}  (lam/2 = {lam / 2:.5f})")
    y = Vt[0]
    print(f"  y = top right-singular vector: ||J1 N1 y||/||y|| = {np.linalg.norm(JN @ y):.5f}, "
          f"||J1 N1 y||/||N1 y|| = {np.linalg.norm(JN @ y) / np.linalg.norm(N1 @ y):.4f}")
    _, s1, Vt1 = np.linalg.svd(J1)
    y1 = Vt1[0]
    print(f"  y = top right-singular vector of J1 (sigma_max(J1) = {s1[0]:.4f}): "
          f"||J1 N1 y||/||N1 y|| = {np.linalg.norm(JN @ y1) / np.linalg.norm(N1 @ y1):.4f}")
    rng = np.random.default_rng(20261207)
    Y = rng.standard_normal((20000, 5))
    r_y = np.linalg.norm(Y @ JN.T, axis=1) / np.linalg.norm(Y, axis=1)
    r_ny = np.linalg.norm(Y @ JN.T, axis=1) / np.linalg.norm(Y @ N1.T, axis=1)
    print(f"  20000 random y: max ||J1 N1 y||/||y|| = {r_y.max():.5f}, max ||J1 N1 y||/||N1 y|| = {r_ny.max():.4f}")

    print("\n=== 3. Body pitch-axis row Jb[0:3, 1] vs wrist_roll (other joints at NEUTRAL) ===")
    for roll in (0.0, 45.0, 90.0):
        th = NEUTRAL.copy()
        th[4] = np.radians(roll)
        print(f"  wrist_roll = {roll:5.1f} deg: Jb[0:3, 1] = {np.array2string(JacobianBody(Blist, th)[0:3, 1], precision=5)}")
    for name, deg in (("Exp 5 vertical pose (10, 10, 20, 60, 45)", [10, 10, 20, 60, 45]),
                      ("(0, 30, 30, 30, 0)", [0, 30, 30, 30, 0])):
        Jb = JacobianBody(Blist, np.radians(deg))
        print(f"  phi = 90 deg, {name}: min sv 5x5 arm-plane task = {svals(arm_plane_task(Jb)).min():.4f}, "
              f"J_omega sv = {np.array2string(svals(Jb[0:3]), precision=3)}")


if __name__ == "__main__":
    main()
