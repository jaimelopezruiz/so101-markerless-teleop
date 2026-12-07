"""Offline tests for the hand-landmark probe and depth-fit tooling (no camera).

Plain assert-script matching the repo's test style. Run from the repo root:
    python -m perception.test_hand_probe

Checks:
  1. HandDetector.extract_hands returns immutable copies decoupled from input
     objects (mutating the mock MediaPipe result does not affect extracted data).
  2. Geometry helpers: palm_length_px, palm_width_px, pinch_ratio on known
     2D coordinates.
  3. palm_frame_angles_deg on hand-made 3D landmark sets:
     - neutral upright palm facing camera (Right and Left hands) -> (0, 0) deg
     - pure pitch tilts (+30 deg toward camera, -25 deg away)
     - pure roll twists (+45 deg, -60 deg, +90 deg edge-on, 180 deg back-of-hand)
     - combined yaw + pitch + roll rotation (zero cross-talk)
     - degenerate collinear landmarks -> (nan, nan)
  4. hand_depth_fit.py on a synthetic CSV generated from a known inverse law
     Z = k_true / palm_len_px plus realistic pixel and angle noise:
     - recovers k_true within tight tolerance
     - reports accurate per-distance mean, std, wrist jitter, and angle jitter
     - skips non-distance labels cleanly and writes non-empty plots + summaries
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from perception.hand_detector import (
    HandDetector,
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    NUM_HAND_LANDMARKS,
    PINKY_MCP,
    THUMB_TIP,
    WRIST,
)
from perception.hand_depth_fit import parse_distance_cm, run_fit
from perception.hand_probe import (
    palm_frame_angles_deg,
    palm_length_px,
    palm_width_px,
    pinch_ratio,
    write_capture_csv,
)


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _make_world_hand(
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    handedness: str = "Right",
):
    """Builds a 21-point synthetic hand in MediaPipe world coordinates
    (+x right, +y down, +z away from camera) rotated by R_z(yaw) @ R_x(pitch) @ R_y(roll)
    in the camera-facing frame (X_c=+x, Y_c=-y, Z_c=-z)."""
    # Canonical upright palm facing camera in camera-facing coords (metres):
    #   wrist at (0, -0.05, 0), middle MCP at (0, +0.04, 0)  -> u_up = (0, 1, 0)
    #   Right hand facing camera: index on viewer's left (-X_c), pinky on viewer's right (+X_c)
    #   Left hand facing camera:  index on viewer's right (+X_c), pinky on viewer's left (-X_c)
    sign_x = -1.0 if handedness == "Right" else 1.0
    pts_cam = np.zeros((NUM_HAND_LANDMARKS, 3), dtype=float)
    pts_cam[WRIST] = [0.0, -0.05, 0.0]
    pts_cam[MIDDLE_MCP] = [0.0, 0.04, 0.0]
    pts_cam[INDEX_MCP] = [sign_x * 0.035, 0.035, 0.0]
    pts_cam[PINKY_MCP] = [-sign_x * 0.040, 0.025, 0.0]

    R = _rot_z(yaw_deg) @ _rot_x(pitch_deg) @ _rot_y(roll_deg)
    rot_cam = (R @ pts_cam.T).T

    # Convert back to MediaPipe world frame: x = X_c, y = -Y_c, z = -Z_c.
    return [SimpleNamespace(x=float(p[0]), y=float(-p[1]), z=float(-p[2])) for p in rot_cam]


def test_immutable_extraction() -> None:
    img_lms = [SimpleNamespace(x=0.01 * i, y=0.02 * i, z=-0.001 * i) for i in range(NUM_HAND_LANDMARKS)]
    wld_lms = [SimpleNamespace(x=0.005 * i, y=-0.005 * i, z=0.001 * i) for i in range(NUM_HAND_LANDMARKS)]
    cat = SimpleNamespace(category_name="Right", score=0.97)
    mock_result = SimpleNamespace(
        hand_landmarks=[img_lms],
        hand_world_landmarks=[wld_lms],
        handedness=[[cat]],
    )
    hands = HandDetector.extract_hands(mock_result)
    assert len(hands) == 1
    h = hands[0]
    assert h.handedness == "Right" and abs(h.score - 0.97) < 1e-12
    assert len(h.image_landmarks) == 21 and len(h.world_landmarks) == 21
    # Mutate original mock objects; extracted copies must remain untouched.
    img_lms[0].x = 999.0
    wld_lms[9].y = -999.0
    assert h.image_landmarks[0].x == 0.0
    assert abs(h.world_landmarks[9].y - (-0.045)) < 1e-12
    print("immutable extraction ok")


def test_2d_metrics() -> None:
    w, h = 640, 480
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(NUM_HAND_LANDMARKS)]
    # Wrist at (320, 360), middle MCP at (320, 260) -> palm_len = 100 px
    lms[WRIST] = SimpleNamespace(x=320 / w, y=360 / h, z=0.0)
    lms[MIDDLE_MCP] = SimpleNamespace(x=320 / w, y=260 / h, z=0.0)
    # Index MCP at (280, 260), pinky MCP at (360, 260) -> palm_wid = 80 px
    lms[INDEX_MCP] = SimpleNamespace(x=280 / w, y=260 / h, z=0.0)
    lms[PINKY_MCP] = SimpleNamespace(x=360 / w, y=260 / h, z=0.0)
    # Thumb tip at (250, 220), index tip at (280, 180) -> pinch = 50 px -> ratio 0.5
    lms[THUMB_TIP] = SimpleNamespace(x=250 / w, y=220 / h, z=0.0)
    lms[INDEX_TIP] = SimpleNamespace(x=280 / w, y=180 / h, z=0.0)

    assert abs(palm_length_px(lms, w, h) - 100.0) < 1e-9
    assert abs(palm_width_px(lms, w, h) - 80.0) < 1e-9
    assert abs(pinch_ratio(lms, w, h) - 0.5) < 1e-9
    print("2D palm & pinch metrics ok")


def test_palm_angles() -> None:
    cases = [
        ("Right neutral", 0.0, 0.0, 0.0, "Right"),
        ("Left neutral", 0.0, 0.0, 0.0, "Left"),
        ("Pitch +30 toward cam", 0.0, 30.0, 0.0, "Right"),
        ("Pitch -25 away from cam", 0.0, -25.0, 0.0, "Left"),
        ("Roll +45", 0.0, 0.0, 45.0, "Right"),
        ("Roll -60", 0.0, 0.0, -60.0, "Left"),
        ("Roll +90 edge-on", 0.0, 0.0, 90.0, "Right"),
        ("Combined yaw/pitch/roll R", 35.0, 22.0, -40.0, "Right"),
        ("Combined yaw/pitch/roll L", -50.0, -18.0, 65.0, "Left"),
    ]
    for name, yaw, pitch, roll, hand in cases:
        lms = _make_world_hand(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll, handedness=hand)
        got_roll, got_pitch = palm_frame_angles_deg(lms, handedness=hand)
        assert abs(got_roll - roll) < 1e-9, f"{name}: roll {got_roll} != {roll}"
        assert abs(got_pitch - pitch) < 1e-9, f"{name}: pitch {got_pitch} != {pitch}"

    # Back-of-hand (180 deg roll) -> |roll| == 180 deg, pitch == 0 deg.
    lms_back = _make_world_hand(roll_deg=180.0, handedness="Right")
    r_back, p_back = palm_frame_angles_deg(lms_back, handedness="Right")
    assert abs(abs(r_back) - 180.0) < 1e-9 and abs(p_back) < 1e-9, (r_back, p_back)

    # Degenerate collinear landmarks -> (nan, nan).
    degen = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(NUM_HAND_LANDMARKS)]
    r_d, p_d = palm_frame_angles_deg(degen, handedness="Right")
    assert math.isnan(r_d) and math.isnan(p_d)
    print(f"palm-angle unit tests ok ({len(cases) + 2} cases)")


def test_depth_fit_synthetic() -> None:
    assert parse_distance_cm("50") == 50.0
    assert parse_distance_cm("75 cm") == 75.0
    assert parse_distance_cm("30.5cm") == 30.5
    assert parse_distance_cm("pinch_open") is None

    rng = np.random.default_rng(20261206)
    k_true = 4800.0   # e.g. f = 533 px * L_palm = 9.0 cm -> 4800 px*cm
    k_wid_true = 4000.0
    distances = [30.0, 40.0, 50.0, 60.0, 75.0]
    n_per_dist = 60

    with tempfile.TemporaryDirectory(prefix="hand_probe_test_") as tmp:
        tmp_path = Path(tmp)
        cap_dir = tmp_path / "captures"
        out_dir = tmp_path / "out"

        for d_cm in distances:
            rows = []
            for i in range(n_per_dist):
                plen = k_true / d_cm + float(rng.normal(0.0, 0.8))
                pwid = k_wid_true / d_cm + float(rng.normal(0.0, 0.7))
                rows.append({
                    "timestamp_s": i / 30.0,
                    "frame_idx": i,
                    "label": f"{int(d_cm)}cm",
                    "width": 640,
                    "height": 480,
                    "handedness": "Right",
                    "score": 0.98,
                    "wrist_x_px": 320.0 + float(rng.normal(0.0, 1.2)),
                    "wrist_y_px": 260.0 + float(rng.normal(0.0, 1.5)),
                    "wrist_z_rel": 0.0,
                    "palm_len_px": plen,
                    "palm_wid_px": pwid,
                    "pinch_px": 0.45 * plen,
                    "pinch_norm": 0.45 + float(rng.normal(0.0, 0.01)),
                    "palm_roll_deg": 2.0 + float(rng.normal(0.0, 1.8)),
                    "palm_pitch_deg": -1.0 + float(rng.normal(0.0, 1.4)),
                    "world_wrist_x": 0.0,
                    "world_wrist_y": 0.05,
                    "world_wrist_z": 0.0,
                    "world_mid_mcp_x": 0.0,
                    "world_mid_mcp_y": -0.04,
                    "world_mid_mcp_z": 0.0,
                })
            write_capture_csv(cap_dir, f"{int(d_cm)}cm", rows)

        # Also drop a non-distance capture in the same folder; fit must skip it cleanly.
        write_capture_csv(cap_dir, "pinch_open", [rows[0]])

        summary = run_fit([cap_dir], out_dir=out_dir, plots=True)
        k_err_pct = abs(summary["k_px_cm"] - k_true) / k_true * 100.0
        assert k_err_pct < 0.5, f"recovered k={summary['k_px_cm']} too far from {k_true}"
        assert summary["skipped_non_distance_rows"] == 1
        assert len(summary["per_distance"]) == len(distances)
        assert summary["overall_rmse_cm"] < 1.5, summary["overall_rmse_cm"]

        # Verify expected noise scale: wrist 2D RMS ~ hypot(1.2, 1.5) = 1.92 px,
        # roll std ~ 1.8 deg, pitch std ~ 1.4 deg.
        w_rms = np.mean([r["wrist_2d_rms_px"] for r in summary["per_distance"]])
        r_std = np.mean([r["roll_std_deg"] for r in summary["per_distance"]])
        p_std = np.mean([r["pitch_std_deg"] for r in summary["per_distance"]])
        assert 1.3 < w_rms < 2.6, w_rms
        assert 1.2 < r_std < 2.5, r_std
        assert 0.9 < p_std < 2.0, p_std

        for key in ("summary_json", "summary_csv", "depth_fit_png", "static_jitter_png"):
            p = Path(summary[key])
            assert p.is_file() and p.stat().st_size > 100, f"missing/empty {p}"

        print(
            f"synthetic depth fit ok: k_true={k_true:.1f}, k_fit={summary['k_px_cm']:.2f} "
            f"(err {k_err_pct:.2f}%), RMSE={summary['overall_rmse_cm']:.2f} cm, "
            f"wrist_rms={w_rms:.2f} px, roll_std={r_std:.2f} deg, pitch_std={p_std:.2f} deg"
        )


def main() -> int:
    test_immutable_extraction()
    test_2d_metrics()
    test_palm_angles()
    test_depth_fit_synthetic()
    print("ALL HAND PROBE OFFLINE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
