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
     - anatomy checks with hand-placed points (unflipped image): right palm facing
       the camera has index MCP on image right -> roll 0; back of either hand
       -> roll 180; fingers toward camera -> pitch +; roll sign per hand;
       mirrored hand (x -> -x, label swapped) -> same pitch, negated roll
     - degenerate collinear landmarks -> (nan, nan)
  4. hand_depth_fit.py on a synthetic CSV generated from a known inverse law
     Z = k_true / palm_len_px plus realistic pixel and angle noise:
     - recovers k_true within tight tolerance
     - reports accurate per-distance mean, std, wrist jitter, and angle jitter
     - separates within-capture wrist jitter from between-capture re-placement
     - separates within-capture depth, roll and pitch jitter from between-capture
       re-placement offsets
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
    #   Unflipped image, palm facing camera, fingers up:
    #   Right hand: thumb and index on image right (+X_c), pinky on image left (-X_c)
    #   Left hand:  index on image left (-X_c), pinky on image right (+X_c)
    sign_x = 1.0 if handedness == "Right" else -1.0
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


def _world_from_cam(pts: dict) -> list:
    """21 MediaPipe-world landmarks from a {index: (X_c, Y_c, Z_c)} dict in the
    camera-facing frame (X_c image right, Y_c image up, Z_c toward camera)."""
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(NUM_HAND_LANDMARKS)]
    for idx, (xc, yc, zc) in pts.items():
        lms[idx] = SimpleNamespace(x=float(xc), y=float(-yc), z=float(-zc))
    return lms


def test_palm_angles_anatomy() -> None:
    """Hand-placed landmark sets written from hand anatomy, not from the
    rotation fixture, so a wrong across-palm sign in both code and fixture
    cannot pass unnoticed (the 2026-12-07 roll bug)."""
    # Right palm facing the camera, fingers up, unflipped image (the pose
    # Jaime held for the distance captures): thumb/index on image right.
    right_palm = {WRIST: (0.0, -0.05, 0.0), MIDDLE_MCP: (0.0, 0.04, 0.0),
                  INDEX_MCP: (0.035, 0.035, 0.0), PINKY_MCP: (-0.040, 0.025, 0.0)}
    # Back of the right hand toward the camera (180 deg forearm twist): index
    # on image left, pinky on image right.
    right_back = {WRIST: (0.0, -0.05, 0.0), MIDDLE_MCP: (0.0, 0.04, 0.0),
                  INDEX_MCP: (-0.035, 0.035, 0.0), PINKY_MCP: (0.040, 0.025, 0.0)}

    def mirror(pts: dict) -> dict:
        return {k: (-x, y, z) for k, (x, y, z) in pts.items()}

    left_palm = mirror(right_palm)   # left palm facing camera: index on image left
    left_back = mirror(right_back)

    for name, pts, hand in [("right palm", right_palm, "Right"), ("left palm", left_palm, "Left")]:
        r, p = palm_frame_angles_deg(_world_from_cam(pts), handedness=hand)
        assert abs(r) < 1e-9 and abs(p) < 1e-9, f"{name} facing camera: roll {r}, pitch {p}"
    for name, pts, hand in [("right back", right_back, "Right"), ("left back", left_back, "Left")]:
        r, p = palm_frame_angles_deg(_world_from_cam(pts), handedness=hand)
        assert abs(abs(r) - 180.0) < 1e-9 and abs(p) < 1e-9, f"{name} facing camera: roll {r}, pitch {p}"

    # Fingers tilted 30 deg toward the camera (middle MCP closer than wrist).
    t = math.radians(30.0)
    tilt = dict(right_palm)
    tilt[MIDDLE_MCP] = (0.0, -0.05 + 0.09 * math.cos(t), 0.09 * math.sin(t))
    tilt[INDEX_MCP] = (0.035, -0.05 + 0.085 * math.cos(t), 0.085 * math.sin(t))
    tilt[PINKY_MCP] = (-0.040, -0.05 + 0.075 * math.cos(t), 0.075 * math.sin(t))
    for name, pts, hand in [("right tilt", tilt, "Right"), ("left tilt", mirror(tilt), "Left")]:
        r, p = palm_frame_angles_deg(_world_from_cam(pts), handedness=hand)
        assert abs(p - 30.0) < 1e-9 and abs(r) < 1e-9, f"{name}: roll {r}, pitch {p}"

    # Forearm twist of 40 deg about the finger axis. Right hand with the thumb
    # side turned away from the camera: the palm normal swings to image right,
    # which is +roll for either hand by the documented R_y(roll) convention.
    a = math.radians(40.0)
    def twist(x: float) -> tuple[float, float]:
        return x * math.cos(a), -x * math.sin(a)
    tw = dict(right_palm)
    xi, zi = twist(0.035)
    xp, zp = twist(-0.040)
    tw[INDEX_MCP] = (xi, 0.035, zi)      # thumb side: farther from camera (zi < 0)
    tw[PINKY_MCP] = (xp, 0.025, zp)      # pinky side: closer to camera (zp > 0)
    assert zi < 0.0 < zp
    r, p = palm_frame_angles_deg(_world_from_cam(tw), handedness="Right")
    assert abs(r - 40.0) < 1e-9 and abs(p) < 1e-9, f"right twist: roll {r}, pitch {p}"
    # Mirrored (left hand, thumb side turned away): same pitch, roll negated,
    # because the documented roll sign is tied to image right, not to anatomy.
    r_m, p_m = palm_frame_angles_deg(_world_from_cam(mirror(tw)), handedness="Left")
    assert abs(r_m + 40.0) < 1e-9 and abs(p_m) < 1e-9, f"left twist: roll {r_m}, pitch {p_m}"

    # Labelling the right palm as "Left" reads it as the back of a left hand.
    r_wrong, _ = palm_frame_angles_deg(_world_from_cam(right_palm), handedness="Left")
    assert abs(abs(r_wrong) - 180.0) < 1e-9, r_wrong
    print("palm-angle anatomy checks ok (palm/back per hand, pitch tilt, twist sign, mirror, wrong label)")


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

        # Verify expected noise scale: wrist 2D jitter ~ hypot(1.2, 1.5) = 1.92 px
        # (one capture per distance, so within-capture jitter and pooled spread agree,
        # for depth and angles too), roll std ~ 1.8 deg, pitch std ~ 1.4 deg.
        w_rms = np.mean([r["wrist_2d_within_capture_jitter_px"] for r in summary["per_distance"]])
        w_spread = np.mean([r["wrist_2d_between_capture_spread_px"] for r in summary["per_distance"]])
        assert all(r["n_captures"] == 1 for r in summary["per_distance"])
        assert abs(w_rms - w_spread) < 1e-9, (w_rms, w_spread)
        for r in summary["per_distance"]:
            for q in ("z_est", "roll", "pitch"):
                unit = "cm" if q == "z_est" else "deg"
                wi = r[f"{q}_within_capture_jitter_{unit}"]
                bt = r[f"{q}_between_capture_spread_{unit}"]
                assert abs(wi - bt) < 1e-9, (q, wi, bt)
        r_std = np.mean([r["roll_between_capture_spread_deg"] for r in summary["per_distance"]])
        p_std = np.mean([r["pitch_between_capture_spread_deg"] for r in summary["per_distance"]])
        assert 1.3 < w_rms < 2.6, w_rms
        assert 1.2 < r_std < 2.5, r_std
        assert 0.9 < p_std < 2.0, p_std

        for key in ("summary_json", "summary_csv", "depth_fit_png", "static_jitter_png"):
            p = Path(summary[key])
            assert p.is_file() and p.stat().st_size > 100, f"missing/empty {p}"

        print(
            f"synthetic depth fit ok: k_true={k_true:.1f}, k_fit={summary['k_px_cm']:.2f} "
            f"(err {k_err_pct:.2f}%), RMSE={summary['overall_rmse_cm']:.2f} cm, "
            f"wrist_within={w_rms:.2f} px, roll_std={r_std:.2f} deg, pitch_std={p_std:.2f} deg"
        )


def test_wrist_within_vs_between() -> None:
    """Three captures at one distance with the hand re-placed between them:
    within-capture jitter must stay at the per-frame noise while the pooled
    between-capture spread picks up the re-placement offsets."""
    rng = np.random.default_rng(20261207)
    sx, sy = 1.2, 1.5
    offsets = [(0.0, 0.0), (30.0, 0.0), (0.0, 30.0)]
    with tempfile.TemporaryDirectory(prefix="hand_probe_jitter_") as tmp:
        cap_dir = Path(tmp) / "captures"
        # Labels differ only in spelling so the file names do not collide within one second.
        for label, (ox, oy) in zip(["50", "50cm", "50 cm"], offsets):
            rows = []
            for i in range(60):
                rows.append({
                    "timestamp_s": i / 30.0, "frame_idx": i, "label": label,
                    "width": 640, "height": 480, "handedness": "Right", "score": 0.98,
                    "wrist_x_px": 320.0 + ox + float(rng.normal(0.0, sx)),
                    "wrist_y_px": 260.0 + oy + float(rng.normal(0.0, sy)),
                    "wrist_z_rel": 0.0, "palm_len_px": 96.0, "palm_wid_px": 80.0,
                    "pinch_px": 40.0, "pinch_norm": 0.45,
                    "palm_roll_deg": 0.0, "palm_pitch_deg": 0.0,
                    "world_wrist_x": 0.0, "world_wrist_y": 0.05, "world_wrist_z": 0.0,
                    "world_mid_mcp_x": 0.0, "world_mid_mcp_y": -0.04, "world_mid_mcp_z": 0.0,
                })
            write_capture_csv(cap_dir, label, rows)
        summary = run_fit([cap_dir], out_dir=Path(tmp) / "out", plots=False)
        (r,) = summary["per_distance"]
        assert r["n_captures"] == 3 and r["n_frames"] == 180, r
        within = r["wrist_2d_within_capture_jitter_px"]
        between = r["wrist_2d_between_capture_spread_px"]
        assert 1.3 < within < 2.6, within
        assert between > 15.0, between
        print(f"wrist within/between ok: within={within:.2f} px, between={between:.2f} px")


def test_depth_angles_within_vs_between() -> None:
    """Three captures at one distance, each with small per-frame noise in palm
    length, roll and pitch, plus a different offset per capture (hand re-placed
    and re-oriented): the within-capture columns must stay at the per-frame
    noise while the pooled between-capture columns pick up the offsets."""
    rng = np.random.default_rng(20261211)
    s_len, s_roll, s_pitch = 0.8, 1.0, 1.5     # per-frame noise: px, deg, deg
    # Per-capture offsets: palm length (px), roll (deg), pitch (deg).
    offsets = [(0.0, 0.0, 0.0), (8.0, 10.0, 12.0), (-8.0, -10.0, -12.0)]
    with tempfile.TemporaryDirectory(prefix="hand_probe_angles_") as tmp:
        cap_dir = Path(tmp) / "captures"
        for label, (o_len, o_roll, o_pitch) in zip(["50", "50cm", "50 cm"], offsets):
            rows = []
            for i in range(60):
                plen = 96.0 + o_len + float(rng.normal(0.0, s_len))
                rows.append({
                    "timestamp_s": i / 30.0, "frame_idx": i, "label": label,
                    "width": 640, "height": 480, "handedness": "Right", "score": 0.98,
                    "wrist_x_px": 320.0, "wrist_y_px": 260.0,
                    "wrist_z_rel": 0.0, "palm_len_px": plen, "palm_wid_px": 80.0,
                    "pinch_px": 40.0, "pinch_norm": 0.45,
                    "palm_roll_deg": 2.0 + o_roll + float(rng.normal(0.0, s_roll)),
                    "palm_pitch_deg": -1.0 + o_pitch + float(rng.normal(0.0, s_pitch)),
                    "world_wrist_x": 0.0, "world_wrist_y": 0.05, "world_wrist_z": 0.0,
                    "world_mid_mcp_x": 0.0, "world_mid_mcp_y": -0.04, "world_mid_mcp_z": 0.0,
                })
            write_capture_csv(cap_dir, label, rows)
        summary = run_fit([cap_dir], out_dir=Path(tmp) / "out", plots=False)
        (r,) = summary["per_distance"]
        assert r["n_captures"] == 3 and r["n_frames"] == 180, r
        k = summary["k_px_cm"]
        # Depth: Z = k / l, so per-frame SD ~ k / l^2 * s_len = 50 / 96 * 0.8 ~ 0.42 cm,
        # while the +-8 px offsets move Z by about +-4 cm between captures.
        z_noise = k / 96.0 ** 2 * s_len
        z_within = r["z_est_within_capture_jitter_cm"]
        z_between = r["z_est_between_capture_spread_cm"]
        assert 0.7 * z_noise < z_within < 1.3 * z_noise, (z_within, z_noise)
        assert z_between > 2.5, z_between
        roll_within = r["roll_within_capture_jitter_deg"]
        roll_between = r["roll_between_capture_spread_deg"]
        pitch_within = r["pitch_within_capture_jitter_deg"]
        pitch_between = r["pitch_between_capture_spread_deg"]
        assert 0.7 * s_roll < roll_within < 1.3 * s_roll, roll_within
        assert 0.7 * s_pitch < pitch_within < 1.3 * s_pitch, pitch_within
        assert roll_between > 6.0, roll_between
        assert pitch_between > 7.0, pitch_between
        print(
            f"depth/angle within/between ok: z {z_within:.2f}/{z_between:.2f} cm, "
            f"roll {roll_within:.2f}/{roll_between:.2f} deg, pitch {pitch_within:.2f}/{pitch_between:.2f} deg"
        )


def main() -> int:
    test_immutable_extraction()
    test_2d_metrics()
    test_palm_angles()
    test_palm_angles_anatomy()
    test_depth_fit_synthetic()
    test_wrist_within_vs_between()
    test_depth_angles_within_vs_between()
    print("ALL HAND PROBE OFFLINE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
