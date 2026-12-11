"""Shared CSV loader for the T7 offline analyses (standalone, numpy only).

Reads the hand-probe captures written by perception/hand_probe.py. Does not
import perception/ or bridge/, so it runs without mediapipe or the repo venv.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAPTURE_DIR = ROOT / "docs" / "media" / "hand_probe" / "captures"

NUMERIC = [
    "timestamp_s", "frame_idx", "width", "height", "score", "wrist_x_px",
    "wrist_y_px", "wrist_z_rel", "palm_len_px", "palm_wid_px", "pinch_px",
    "pinch_norm", "palm_roll_deg", "palm_pitch_deg", "world_wrist_x",
    "world_wrist_y", "world_wrist_z", "world_mid_mcp_x", "world_mid_mcp_y",
    "world_mid_mcp_z",
]

_DIST = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:cm)?\s*$", re.IGNORECASE)


_STAMP = re.compile(r"_(\d{8})_\d{6}$")
ROLL_FIX_DATE = 20261208   # roll-convention fix landed overnight 2026-12-07/08


def _is_prefix_capture(path: Path) -> bool:
    """True if the capture predates the roll fix, judged by the hand_probe
    filename stamp (..._YYYYMMDD_HHMMSS.csv). Unknown names are treated as
    post-fix (no shift)."""
    m = _STAMP.search(Path(path).stem)
    return bool(m) and int(m.group(1)) < ROLL_FIX_DATE


def load_capture(path: Path) -> dict:
    """Returns {'path', 'label', 'distance_cm' (or None), 'handedness', and one
    numpy array per numeric column}. Rows not labelled Right are dropped."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("handedness", "Right") == "Right"]
    label = rows[0]["label"] if rows else ""
    m = _DIST.match(label)
    cap = {
        "path": path,
        "name": path.stem,
        "label": label,
        "distance_cm": float(m.group(1)) if m else None,
        "n": len(rows),
    }
    for col in NUMERIC:
        cap[col] = np.array([float(r[col]) for r in rows], dtype=float)
    # Palm roll as stored in the 2026-12-07 CSVs predates the roll-convention fix
    # in perception/hand_probe.py (across-palm sign was swapped per handedness;
    # agent-reports/2026-12-07-hand-probe-fixes.md). The fix maps every stored
    # value to roll + 180 deg, wrapped to (-180, 180]; pitch is unchanged. Use
    # palm_roll_deg_corrected wherever roll matters. Only captures written
    # before the fix (filename date stamp up to 20261207) need the shift; later
    # captures (2026-12-11 onward, and any probe_schema 2 file) are already
    # corrected and pass through unchanged.
    if _is_prefix_capture(path):
        r = np.mod(cap["palm_roll_deg"] + 180.0 + 180.0, 360.0) - 180.0
        r[r == -180.0] = 180.0
    else:
        r = cap["palm_roll_deg"].copy()
    cap["palm_roll_deg_corrected"] = r
    # Hand-local 3D wrist -> middle-MCP vector from MediaPipe world landmarks
    # (metres; x right, y down, z away from camera per hand_probe.py's docstring).
    v = np.stack([
        cap["world_mid_mcp_x"] - cap["world_wrist_x"],
        cap["world_mid_mcp_y"] - cap["world_wrist_y"],
        cap["world_mid_mcp_z"] - cap["world_wrist_z"],
    ], axis=1)
    cap["world_len_m"] = np.linalg.norm(v, axis=1)
    cap["world_inplane_m"] = np.linalg.norm(v[:, :2], axis=1)
    # Foreshortening factor of the palm-length segment, from the 3D shape.
    cap["foreshorten_len"] = cap["world_inplane_m"] / cap["world_len_m"]
    return cap


def load_all(capture_dir: Path = CAPTURE_DIR) -> list[dict]:
    return [load_capture(p) for p in sorted(Path(capture_dir).glob("*.csv"))]
