"""Live hand-landmark probe and CSV logger (measurement only, no robot mapping).

Runs the webcam through HandDetector, displays landmarks plus live geometric
readouts (palm length/width in px, normalised thumb-index pinch, palm-frame
roll and pitch in deg), and lets the operator log a window of frames to CSV
with a label typed in the terminal (for example a tape-measured distance in cm).

Run from the repo root:
    python -m perception.hand_probe --camera 0 --out docs/media/hand_probe/captures

Keys in the OpenCV window:
    l   save the last `--duration` seconds (default 1.0 s) from the rolling
        buffer, then prompt in the terminal for a label
    r   record the NEXT `--record-duration` seconds live (default: `--duration`),
        then prompt in the terminal for a label
    q   quit

Probe schema 2 (2026-12-11, D8.8 measurement 1): every row also carries all
21 image landmarks and all 21 world landmarks, a wall-clock timestamp, the
session tag, camera index and focus readback, the hand's index in the frame
and the number of hands. The 22 schema 1 columns come first, unchanged, so
older readers (perception/hand_depth_fit.py, experiments/t7_analysis/probe_io.py)
read schema 2 files as before. See CSV_COLUMNS below and
docs/hand-probe-protocol-v2.md for the capture runbook and label grammar.

Options added with schema 2: --session TAG (written to every row),
--record-duration S (length of an [r] recording; default --duration),
--backend, --autofocus-off, --focus, --settings (focus requests shared with
perception/camera_calib.py; nothing is changed unless asked).
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
import math
from pathlib import Path
import re
import time

import numpy as np

# Landmark indices (kept aligned with perception.hand_detector so geometry
# helpers stay importable offline without triggering mediapipe or cv2).
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
PINKY_MCP = 17
NUM_LANDMARKS = 21
PROBE_SCHEMA = 2

# Columns written before 2026-12-11 (probe schema 1). They stay first and in
# this order in schema 2 files.
LEGACY_CSV_COLUMNS = [
    "timestamp_s",
    "frame_idx",
    "label",
    "width",
    "height",
    "handedness",
    "score",
    "wrist_x_px",
    "wrist_y_px",
    "wrist_z_rel",
    "palm_len_px",
    "palm_wid_px",
    "pinch_px",
    "pinch_norm",
    "palm_roll_deg",
    "palm_pitch_deg",
    "world_wrist_x",
    "world_wrist_y",
    "world_wrist_z",
    "world_mid_mcp_x",
    "world_mid_mcp_y",
    "world_mid_mcp_z",
]

# Schema 2 appends, per row (one row per detected hand per frame):
#   wall_time_unix_s   time.time() read right after cap.read() returned, the
#                      same instant as timestamp_s (perf_counter seconds since
#                      the probe started); for syncing with other logs
#   session            free text from --session ("" if not given)
#   camera_index       OpenCV camera index the probe opened
#   cam_autofocus_get, cam_focus_get
#                      VideoCapture.get readback of CAP_PROP_AUTOFOCUS and
#                      CAP_PROP_FOCUS at start-up (0 can mean "not supported")
#   hand_idx, n_hands  this hand's index in the frame, hands detected in it
#   probe_schema       2. Files without this column are schema 1. All schema 2
#                      files use the fixed roll convention (2026-12-07 fix).
#   img{i}_x_px, img{i}_y_px, img{i}_z_rel  (i = 00..20, MediaPipe landmark index)
#                      image landmarks: x, y in pixels of the row's width x
#                      height; z as MediaPipe reports it (relative to the
#                      wrist, not metric; see perception/hand_detector.py)
#   world{i}_x_m, world{i}_y_m, world{i}_z_m
#                      world landmarks in metres (MediaPipe hand_world_landmarks;
#                      axes as in palm_frame_angles_deg)
# The handedness score is the existing `score` column (top handedness category
# score, HandDetector.extract_hands). `width` and `height` are the capture
# resolution of each frame. Frames with no hand detected write no row: gaps in
# frame_idx are tracking dropouts.
META_CSV_COLUMNS = [
    "wall_time_unix_s",
    "session",
    "camera_index",
    "cam_autofocus_get",
    "cam_focus_get",
    "hand_idx",
    "n_hands",
    "probe_schema",
]
IMAGE_LANDMARK_COLUMNS = [f"img{i:02d}_{a}" for i in range(NUM_LANDMARKS) for a in ("x_px", "y_px", "z_rel")]
WORLD_LANDMARK_COLUMNS = [f"world{i:02d}_{a}_m" for i in range(NUM_LANDMARKS) for a in ("x", "y", "z")]
CSV_COLUMNS = LEGACY_CSV_COLUMNS + META_CSV_COLUMNS + IMAGE_LANDMARK_COLUMNS + WORLD_LANDMARK_COLUMNS


# ---------------------------------------------------------------------------
# Pure geometry helpers (no camera, no mediapipe; unit-tested offline)
# ---------------------------------------------------------------------------

def _px_pt(lm, width: int, height: int) -> np.ndarray:
    return np.array([float(lm.x) * width, float(lm.y) * height], dtype=float)


def _vec3(lm) -> np.ndarray:
    return np.array([float(lm.x), float(lm.y), float(lm.z)], dtype=float)


def palm_length_px(image_landmarks, width: int, height: int) -> float:
    """2D pixel distance from wrist (0) to middle MCP (9)."""
    p0 = _px_pt(image_landmarks[WRIST], width, height)
    p9 = _px_pt(image_landmarks[MIDDLE_MCP], width, height)
    return float(np.linalg.norm(p9 - p0))


def palm_width_px(image_landmarks, width: int, height: int) -> float:
    """2D pixel distance from index MCP (5) to pinky MCP (17)."""
    p5 = _px_pt(image_landmarks[INDEX_MCP], width, height)
    p17 = _px_pt(image_landmarks[PINKY_MCP], width, height)
    return float(np.linalg.norm(p17 - p5))


def pinch_distance_px(image_landmarks, width: int, height: int) -> float:
    """2D pixel distance from thumb tip (4) to index tip (8)."""
    p4 = _px_pt(image_landmarks[THUMB_TIP], width, height)
    p8 = _px_pt(image_landmarks[INDEX_TIP], width, height)
    return float(np.linalg.norm(p8 - p4))


def pinch_ratio(image_landmarks, width: int, height: int) -> float:
    """Thumb-tip (4) to index-tip (8) pixel distance divided by palm length (0-9)."""
    plen = palm_length_px(image_landmarks, width, height)
    if plen <= 1e-9:
        return float("nan")
    return pinch_distance_px(image_landmarks, width, height) / plen


def palm_frame_angles_deg(world_landmarks, handedness: str = "Right") -> tuple[float, float]:
    """Computes palm-frame ``(roll_deg, pitch_deg)`` from 3D landmarks 0, 5, 9, 17.

    Coordinate convention:
        MediaPipe ``hand_world_landmarks`` are metric (metres, hand-centred)
        with +x right in image, +y down in image, +z away from camera.
        (The MediaPipe docs give units and origin but not the axis directions.
        +y and +z were checked against the 2026-12-07 captures: middle MCP
        above the wrist reads negative world y, and fingers tilted toward the
        camera read negative world z. +x is assumed to follow the image x axis.)
        We first convert to a right-handed camera-facing reference frame:
            X_c = +x  (image right)
            Y_c = -y  (image up)
            Z_c = -z  (out of image, toward the camera)

    Palm orthonormal basis ``R = [u_x, u_up, u_n]`` built from points 0, 5, 9, 17:
        1. ``u_up`` = unit(p9 - p0): wrist (0) toward middle MCP (9).
           Upright hand has ``u_up = (0, 1, 0)``.
        2. Raw across-palm vector:
           - ``p5 - p17`` (pinky MCP -> index MCP) for a ``"Right"`` hand,
           - ``p17 - p5`` (index MCP -> pinky MCP) for a ``"Left"`` hand,
           so that for EITHER hand held upright with palm facing the camera,
           ``u_x`` points to image right ``(+1, 0, 0)``. On an unflipped image a
           right palm facing the camera has the thumb and index on image right
           and the pinky on image left; a left palm is the mirror of that.
           Gram-Schmidt orthogonalises ``u_x`` against ``u_up``.
        3. ``u_n = u_x x u_up``: palm normal pointing OUT of the palm.
           For an upright palm facing the camera, ``u_n = (0, 0, +1)`` and
           ``R = I``.

    Euler extraction (intrinsic Z-X-Y: ``R = R_z(yaw) @ R_x(pitch) @ R_y(roll)``):
        - ``pitch_deg`` = atan2(R[2, 1], hypot(R[0, 1], R[1, 1])) in [-90, +90]:
          tilt of the finger axis ``u_up`` out of the image plane.
          0 deg = fingers parallel to image plane;
          +deg = fingers tilted toward the camera;
          -deg = fingers tilted away from the camera.
        - ``roll_deg`` = atan2(-R[2, 0], R[2, 2]) in (-180, +180]:
          forearm twist around the palm longitudinal axis ``u_up``
          (right-handed about ``u_up``: +deg turns the palm normal toward
          image right, for either hand).
          0 deg = palm flat facing camera;
          +-90 deg = palm edge-on to camera;
          +-180 deg = back of hand facing camera.
          (At |pitch| = 90 deg, roll hits gimbal lock.)

    Returns ``(nan, nan)`` if the palm landmarks are degenerate (collinear).
    """
    def to_cam(lm) -> np.ndarray:
        v = _vec3(lm)
        return np.array([v[0], -v[1], -v[2]], dtype=float)

    p0 = to_cam(world_landmarks[WRIST])
    p5 = to_cam(world_landmarks[INDEX_MCP])
    p9 = to_cam(world_landmarks[MIDDLE_MCP])
    p17 = to_cam(world_landmarks[PINKY_MCP])

    v_up = p9 - p0
    n_up = float(np.linalg.norm(v_up))
    if n_up < 1e-9:
        return float("nan"), float("nan")
    u_up = v_up / n_up

    # Choose across-palm direction so palm-facing-camera gives u_x = +X_c for both hands:
    # a right palm facing the camera has index MCP (5) on image right, pinky MCP (17) on image left.
    is_left = str(handedness).strip().lower().startswith("l")
    v_across = (p17 - p5) if is_left else (p5 - p17)
    v_x = v_across - float(np.dot(v_across, u_up)) * u_up
    n_x = float(np.linalg.norm(v_x))
    if n_x < 1e-9:
        return float("nan"), float("nan")
    u_x = v_x / n_x

    u_n = np.cross(u_x, u_up)
    # Columns of R are [u_x, u_up, u_n].
    # R[0,1]=u_up[0], R[1,1]=u_up[1], R[2,1]=u_up[2], R[2,0]=u_x[2], R[2,2]=u_n[2].
    pitch_rad = math.atan2(u_up[2], math.hypot(u_up[0], u_up[1]))
    roll_rad = math.atan2(-u_x[2], u_n[2])
    return math.degrees(roll_rad), math.degrees(pitch_rad)


def measure_hand(hand, width: int, height: int) -> dict[str, float | str]:
    """Computes all probe readouts for one ``HandDetection``."""
    img = hand.image_landmarks
    wld = hand.world_landmarks
    plen = palm_length_px(img, width, height)
    pwid = palm_width_px(img, width, height)
    pinch_px = pinch_distance_px(img, width, height)
    p_norm = pinch_px / plen if plen > 1e-9 else float("nan")
    roll_deg, pitch_deg = palm_frame_angles_deg(wld, handedness=hand.handedness)
    w_img = img[WRIST]
    w_wld = wld[WRIST]
    m_wld = wld[MIDDLE_MCP]
    return {
        "handedness": hand.handedness,
        "score": float(hand.score),
        "wrist_x_px": float(w_img.x) * width,
        "wrist_y_px": float(w_img.y) * height,
        "wrist_z_rel": float(w_img.z),
        "palm_len_px": plen,
        "palm_wid_px": pwid,
        "pinch_px": pinch_px,
        "pinch_norm": p_norm,
        "palm_roll_deg": roll_deg,
        "palm_pitch_deg": pitch_deg,
        "world_wrist_x": float(w_wld.x),
        "world_wrist_y": float(w_wld.y),
        "world_wrist_z": float(w_wld.z),
        "world_mid_mcp_x": float(m_wld.x),
        "world_mid_mcp_y": float(m_wld.y),
        "world_mid_mcp_z": float(m_wld.z),
    }


def landmark_columns(hand, width: int, height: int) -> dict[str, float]:
    """All 21 image landmarks (x, y in px, z as reported) and all 21 world
    landmarks (metres) of one ``HandDetection``, keyed by schema 2 column names."""
    img = hand.image_landmarks
    wld = hand.world_landmarks
    if len(img) != NUM_LANDMARKS or len(wld) != NUM_LANDMARKS:
        raise ValueError(f"expected {NUM_LANDMARKS} image and world landmarks, got {len(img)} and {len(wld)}")
    out: dict[str, float] = {}
    for i in range(NUM_LANDMARKS):
        out[f"img{i:02d}_x_px"] = float(img[i].x) * width
        out[f"img{i:02d}_y_px"] = float(img[i].y) * height
        out[f"img{i:02d}_z_rel"] = float(img[i].z)
    for i in range(NUM_LANDMARKS):
        out[f"world{i:02d}_x_m"] = float(wld[i].x)
        out[f"world{i:02d}_y_m"] = float(wld[i].y)
        out[f"world{i:02d}_z_m"] = float(wld[i].z)
    return out


def landmarks_from_row(row: dict) -> tuple[np.ndarray, np.ndarray]:
    """Reads one schema 2 CSV row (csv.DictReader dict) back into
    ``(image (21, 3) [x_px, y_px, z_rel], world (21, 3) [m])``."""
    img = np.array([[float(row[f"img{i:02d}_{a}"]) for a in ("x_px", "y_px", "z_rel")]
                    for i in range(NUM_LANDMARKS)], dtype=float)
    wld = np.array([[float(row[f"world{i:02d}_{a}_m"]) for a in ("x", "y", "z")]
                    for i in range(NUM_LANDMARKS)], dtype=float)
    return img, wld


def make_row(hand, width: int, height: int, *, timestamp_s: float, frame_idx: int,
             wall_time_unix_s: float, session: str = "", camera_index: int = -1,
             hand_idx: int = 0, n_hands: int = 1, cam_meta: dict | None = None) -> dict:
    """One schema 2 CSV row for one detected hand (label filled in at save time)."""
    cam_meta = cam_meta or {}
    return {
        "timestamp_s": round(timestamp_s, 6),
        "frame_idx": frame_idx,
        "label": "",
        "width": width,
        "height": height,
        **measure_hand(hand, width, height),
        "wall_time_unix_s": round(wall_time_unix_s, 6),
        "session": session,
        "camera_index": camera_index,
        "cam_autofocus_get": cam_meta.get("autofocus_get", ""),
        "cam_focus_get": cam_meta.get("focus_get", ""),
        "hand_idx": hand_idx,
        "n_hands": n_hands,
        "probe_schema": PROBE_SCHEMA,
        **landmark_columns(hand, width, height),
    }


# Capture label grammar (docs/hand-probe-protocol-v2.md section 9). A label that
# is only a number (optionally "cm") is a flat distance capture, the one form
# hand_depth_fit.py and probe_io.py treat as a distance; every other label
# starts with a word. Tokens after the first are separated by "_".
_DIST_LABEL = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(cm)?\s*$", re.IGNORECASE)
_NUM = r"(-?[0-9]+(?:\.[0-9]+)?)"
_LABEL_TOKENS = [
    ("rep", re.compile(r"rep([0-9]+)")),
    ("pitch_meas_deg", re.compile(r"measp" + _NUM)),
    ("roll_meas_deg", re.compile(r"measr" + _NUM)),
    ("across_meas_deg", re.compile(r"measx" + _NUM)),
    ("meas_deg", re.compile(r"meas" + _NUM)),
    ("from_cm", re.compile(r"from" + _NUM)),
    ("to_cm", re.compile(r"to" + _NUM)),
    ("gap_mm", re.compile(r"gap" + _NUM)),
    ("distance_cm", re.compile(r"d" + _NUM)),
    ("pitch_target_deg", re.compile(r"p" + _NUM)),
    ("roll_target_deg", re.compile(r"r" + _NUM)),
]
_SPEEDS = ("slow", "med", "fast")


def parse_capture_label(label: str) -> dict:
    """Parses a capture label into its fields. Unknown tokens go to ``tags``.

    Examples: ``"50"`` -> kind distance, distance_cm 50; ``"tilt_p30_meas31_d50"``
    -> kind tilt, pitch_target_deg 30, pitch_meas_deg 31, distance_cm 50;
    ``"pinch_trans_fast_d30"`` -> kind pinch, tags [trans], speed fast.
    A bare ``meas`` value is attached to the one targeted axis (p or r); with
    both targets present use ``measp`` and ``measr``.
    """
    s = str(label).strip()
    m = _DIST_LABEL.match(s)
    if m:
        return {"label": s, "kind": "distance", "distance_cm": float(m.group(1)), "tags": []}
    tokens = [t for t in s.split("_") if t]
    out: dict = {"label": s, "kind": tokens[0].lower() if tokens else "", "tags": []}
    for tok in tokens[1:]:
        t = tok.lower()
        if t in _SPEEDS:
            out["speed"] = t
            continue
        for key, pat in _LABEL_TOKENS:
            mm = pat.fullmatch(t)
            if mm:
                out[key] = int(mm.group(1)) if key == "rep" else float(mm.group(1))
                break
        else:
            out["tags"].append(t)
    if "meas_deg" in out:
        has_p = "pitch_target_deg" in out
        has_r = "roll_target_deg" in out
        if has_p and not has_r:
            out.setdefault("pitch_meas_deg", out["meas_deg"])
        elif has_r and not has_p:
            out.setdefault("roll_meas_deg", out["meas_deg"])
    return out


def _safe_filename_part(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("_")
    return cleaned or "unlabelled"


def write_capture_csv(out_dir: Path, label: str, rows: list[dict]) -> Path:
    """Writes captured rows to ``<out_dir>/hand_probe_<label>_<timestamp>.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"hand_probe_{_safe_filename_part(label)}_{stamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            out_row = dict(row)
            out_row["label"] = label
            writer.writerow(out_row)
    return path


# ---------------------------------------------------------------------------
# Live webcam probe
# ---------------------------------------------------------------------------

def _draw_overlay(bgr: np.ndarray, fps: float, measurements: list[dict],
                  status_text: str, duration_s: float,
                  record_duration_s: float | None = None) -> np.ndarray:
    import cv2

    h, w = bgr.shape[:2]
    rec_s = duration_s if record_duration_s is None else record_duration_s
    lines = [
        (f"FPS {fps:4.1f} | {w}x{h} | [l] log last {duration_s:g}s  [r] record next {rec_s:g}s  [q] quit",
         (255, 255, 255)),
    ]
    if status_text:
        lines.append((status_text, (0, 215, 255)))
    if not measurements:
        lines.append(("No hand detected", (0, 165, 255)))
    for idx, m in enumerate(measurements):
        lines.append((
            f"H{idx} {m['handedness']:5s} ({m['score']:.2f}) | "
            f"palm L={m['palm_len_px']:5.1f}px W={m['palm_wid_px']:5.1f}px | "
            f"pinch/L={m['pinch_norm']:.2f}",
            (0, 255, 0),
        ))
        lines.append((
            f"   roll={m['palm_roll_deg']:+6.1f} deg  pitch={m['palm_pitch_deg']:+6.1f} deg | "
            f"wrist=({m['wrist_x_px']:5.1f}, {m['wrist_y_px']:5.1f})px",
            (200, 255, 200),
        ))

    # Translucent dark banner behind text for legibility.
    banner_h = 14 + 24 * len(lines)
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, min(h, banner_h)), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, bgr, 0.45, 0.0, bgr)

    for i, (text, color) in enumerate(lines):
        cv2.putText(
            bgr, text, (10, 24 + 24 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
        )
    return bgr


def _prompt_and_save(out_dir: Path, rows: list[dict]) -> str:
    if not rows:
        print("Capture had 0 detected hand samples; nothing saved.")
        return "Empty capture (no hand detected)"
    try:
        label = input(
            f"\nCaptured {len(rows)} hand samples. Type label (e.g. 50 for 50 cm, Enter to discard): "
        ).strip()
    except EOFError:
        return "Input closed; capture discarded"
    if not label:
        print("Discarded.")
        return "Capture discarded"
    path = write_capture_csv(out_dir, label, rows)
    print(f"Saved {len(rows)} rows to {path}")
    return f"Saved {len(rows)} rows ({label})"


def run_probe(
    camera_index: int = 0,
    out_dir: Path = Path("docs/media/hand_probe/captures"),
    duration_s: float = 1.0,
    width: int | None = None,
    height: int | None = None,
    num_hands: int = 2,
    model_path: Path | None = None,
    *,
    session: str = "",
    record_duration_s: float | None = None,
    backend: str = "any",
    autofocus_off: bool = False,
    focus: float | None = None,
    settings_dialog: bool = False,
) -> None:
    import cv2
    from perception.camera_calib import apply_focus_controls, open_camera
    from perception.hand_detector import HandDetector, MODEL_PATH, draw_hand_landmarks_on_image

    window = "Hand Landmark Probe"
    rec_duration_s = duration_s if record_duration_s is None else float(record_duration_s)
    cap = open_camera(camera_index, width, height, backend)
    cam_meta = apply_focus_controls(cap, autofocus_off, focus, settings_dialog)
    print(f"Camera {camera_index} ({backend}): get width x height = "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}; "
          f"focus controls: {cam_meta}; session {session!r}; [l] {duration_s:g} s, [r] {rec_duration_s:g} s; "
          f"writing to {out_dir}")

    detector = HandDetector(
        mode="video",
        model_path=model_path or MODEL_PATH,
        num_hands=num_hands,
    )

    # Rolling buffer holding slightly more than duration_s of recent samples.
    ring: deque[dict] = deque()
    rec_active = False
    rec_end_t = 0.0
    rec_rows: list[dict] = []
    status_text = ""

    t_start = time.perf_counter()
    fps_t0 = t_start
    fps_frames = 0
    fps = 0.0
    frame_idx = 0
    last_ts_ms = -1

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Failed to read frame from webcam (disconnected?).")

            now = time.perf_counter()
            wall = time.time()
            elapsed = now - t_start
            ts_ms = int(elapsed * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            h, w = frame.shape[:2]
            # Feed unflipped RGB frame so handedness matches the subject's actual hands.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(rgb, ts_ms)
            hands = detector.extract_hands(result)
            annotated = draw_hand_landmarks_on_image(rgb, result)

            measurements: list[dict] = []
            for hand_idx, hand in enumerate(hands):
                row = make_row(hand, w, h, timestamp_s=elapsed, frame_idx=frame_idx,
                               wall_time_unix_s=wall, session=session,
                               camera_index=camera_index, hand_idx=hand_idx,
                               n_hands=len(hands), cam_meta=cam_meta)
                measurements.append(row)
                ring.append(row)
                if rec_active:
                    rec_rows.append(row)

            # Prune rolling buffer older than duration_s.
            cutoff = elapsed - duration_s
            while ring and ring[0]["timestamp_s"] < cutoff:
                ring.popleft()

            fps_frames += 1
            dt_fps = now - fps_t0
            if dt_fps >= 0.5:
                fps = fps_frames / dt_fps
                fps_frames = 0
                fps_t0 = now

            if rec_active:
                rem = max(0.0, rec_end_t - now)
                status_text = f"RECORDING ({rem:.2f}s left, {len(rec_rows)} samples)"

            bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            _draw_overlay(bgr, fps, measurements, status_text, duration_s, rec_duration_s)
            cv2.imshow(window, bgr)

            if rec_active and now >= rec_end_t:
                rec_active = False
                status_text = _prompt_and_save(out_dir, rec_rows)
                rec_rows = []

            key = cv2.waitKey(1) & 0xFF
            if key == ord("l") and not rec_active:
                snapshot = list(ring)
                status_text = _prompt_and_save(out_dir, snapshot)
            elif key == ord("r") and not rec_active:
                rec_active = True
                rec_rows = []
                rec_end_t = time.perf_counter() + rec_duration_s
            elif key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

            frame_idx += 1
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Live MediaPipe hand-landmark probe and CSV logger.",
    )
    ap.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    ap.add_argument("--out", type=Path, default=Path("docs/media/hand_probe/captures"),
                    help="directory where logged CSV files are written")
    ap.add_argument("--duration", type=float, default=1.0,
                    help="seconds of data logged per capture keypress (default: 1.0)")
    ap.add_argument("--width", type=int, default=None, help="optional capture width in px")
    ap.add_argument("--height", type=int, default=None, help="optional capture height in px")
    ap.add_argument("--num-hands", type=int, default=2, help="max hands to track (default: 2)")
    ap.add_argument("--model", type=Path, default=None, help="override path to hand_landmarker.task")
    ap.add_argument("--session", default="", help="session tag written to every row (e.g. 2026-12-12_v2)")
    ap.add_argument("--record-duration", type=float, default=None,
                    help="seconds recorded by [r] (default: --duration); e.g. 5 for pinch transitions")
    ap.add_argument("--backend", choices=("any", "dshow", "msmf"), default="any",
                    help="OpenCV capture backend (default any, as before)")
    ap.add_argument("--autofocus-off", action="store_true", help="request CAP_PROP_AUTOFOCUS = 0")
    ap.add_argument("--focus", type=float, default=None, help="request CAP_PROP_FOCUS = value")
    ap.add_argument("--settings", action="store_true", help="open the driver dialog (DSHOW backend only)")
    args = ap.parse_args(argv)
    run_probe(
        camera_index=args.camera,
        out_dir=args.out,
        duration_s=args.duration,
        width=args.width,
        height=args.height,
        num_hands=args.num_hands,
        model_path=args.model,
        session=args.session,
        record_duration_s=args.record_duration,
        backend=args.backend,
        autofocus_off=args.autofocus_off,
        focus=args.focus,
        settings_dialog=args.settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
