"""Checkerboard camera intrinsics and ruler palm measurements (D8.8 measurement 2).

Measurement only: nothing here maps the hand to the robot.

Calibration follows the OpenCV Python calibration tutorial
(https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html, opened
2026-12-11): object points on a planar grid scaled by the measured square size,
cv.findChessboardCorners on a grey image, cv.cornerSubPix with window (11, 11),
zero zone (-1, -1) and criteria (TERM_CRITERIA_EPS + TERM_CRITERIA_MAX_ITER, 30,
0.001), then cv.calibrateCamera with no flags (five distortion coefficients
k1, k2, p1, p2, k3). The tutorial asks for at least 10 pattern views. From the
OpenCV calib3d reference (https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html):
calibrateCamera "Returns the overall RMS re-projection error"; patternSize is
the "Number of inner corners per a chessboard row and column"; the detector
"requires white space (like a square-thick border, the wider the better)
around the board".

Deviation from the tutorial, for small squares only: the cornerSubPix half
window (11 px in the tutorial) is reduced to half the smallest adjacent-corner
spacing when that spacing is under 22 px, so the search window stops halfway
to the neighbouring corner. The half window used per view is stored in the JSON.

Error figures written to the JSON:
  rms_reprojection_error_px  calibrateCamera's return value (RMS over all corners)
  tutorial_mean_error_px     the tutorial's figure: mean over views of
                             norm_L2(detected - reprojected) / number of corners
  per_view_rms_px            RMS per accepted view, to spot one bad view

Subcommands, run from the repo root:
  board   python -m perception.camera_calib board --out docs/media/hand_probe/calib/checkerboard_9x6_22mm.pdf
  live    python -m perception.camera_calib live --camera 2 --width 640 --height 480 --square-mm 22.0
  images  python -m perception.camera_calib images docs/media/hand_probe/calib/views_<stamp> --square-mm 22.0
  palm    python -m perception.camera_calib palm --length-mm 96 95 96 --width-mm 80 81 80

Keys in the live window: SPACE or a accepts the current view (only when the
whole board is detected), u removes the last view, c calibrates with the views
so far (needs --min-views, default 10) and writes the JSON, q quits.

Autofocus: autofocus changes the effective focal length, so calibration and
captures should run with the same fixed focus. --autofocus-off asks the driver
via CAP_PROP_AUTOFOCUS = 0, --focus sets CAP_PROP_FOCUS, --settings opens the
driver's dialog (OpenCV: CAP_PROP_SETTINGS is "only supported by DSHOW backend
currently", so use it with --backend dshow). OpenCV's VideoCapture.set returns
"true if the property is supported by backend" and "Even if it returns true
this doesn't ensure that the property value has been accepted by the capture
device"; get returns 0 for an unsupported property. The tools print and store
what set returned and what get reads back; neither proves focus is locked.
Whether the Logitech webcam on Jaime's laptop honours these is UNVERIFIED.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

import numpy as np

DEFAULT_COLS = 9          # inner corners per row
DEFAULT_ROWS = 6          # inner corners per column
DEFAULT_BOARD_SQUARE_MM = 22.0
DEFAULT_OUT = Path("docs/media/hand_probe/calib")
SUBPIX_WIN = 11           # tutorial value (half window, px)
SUBPIX_CRITERIA_ITERS = 30
SUBPIX_CRITERIA_EPS = 0.001
TUTORIAL_URL = "https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html"
A4_LANDSCAPE_MM = (297.0, 210.0)


# ---------------------------------------------------------------------------
# Pure helpers (numpy only)
# ---------------------------------------------------------------------------

def object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    """Planar grid of inner corners, (cols * rows, 3) float32, in mm, as in the
    tutorial: objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square."""
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return objp * np.float32(square_mm)


def board_image(cols: int, rows: int, square_px: int, margin_px: int) -> np.ndarray:
    """Checkerboard with (cols + 1) x (rows + 1) squares and a white margin,
    uint8 grey. The top-left square is black. The first inner corner sits at
    pixel-edge coordinate (margin_px + square_px, margin_px + square_px)."""
    nx, ny = cols + 1, rows + 1
    img = np.full((ny * square_px + 2 * margin_px, nx * square_px + 2 * margin_px), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                y0 = margin_px + j * square_px
                x0 = margin_px + i * square_px
                img[y0:y0 + square_px, x0:x0 + square_px] = 0
    return img


def min_corner_spacing_px(corners: np.ndarray, cols: int, rows: int) -> float:
    """Smallest distance between horizontally or vertically adjacent corners."""
    c = np.asarray(corners, dtype=float).reshape(rows, cols, 2)
    d = []
    if cols > 1:
        d.append(np.linalg.norm(np.diff(c, axis=1), axis=2).min())
    if rows > 1:
        d.append(np.linalg.norm(np.diff(c, axis=0), axis=2).min())
    return float(min(d)) if d else float("inf")


def subpix_half_window(corners: np.ndarray, cols: int, rows: int, default: int = SUBPIX_WIN) -> int:
    """Tutorial half window (11), reduced to half the smallest adjacent-corner
    spacing when that spacing is under 2 x the window, never below 3."""
    spacing = min_corner_spacing_px(corners, cols, rows)
    if spacing >= 2.0 * default:
        return default
    return max(3, int(spacing / 2.0))


def reprojection_stats(image_points: list[np.ndarray], projected: list[np.ndarray]) -> dict:
    """Per-view RMS and the tutorial's mean error (L2 norm / number of corners)."""
    per_view = []
    tut = []
    sq_all = []
    for ip, pp in zip(image_points, projected):
        d = np.asarray(ip, dtype=float).reshape(-1, 2) - np.asarray(pp, dtype=float).reshape(-1, 2)
        sq = np.sum(d ** 2, axis=1)
        sq_all.append(sq)
        per_view.append(float(np.sqrt(np.mean(sq))))
        tut.append(float(np.sqrt(np.sum(sq)) / len(sq)))
    allsq = np.concatenate(sq_all) if sq_all else np.array([np.nan])
    return {
        "per_view_rms_px": per_view,
        "tutorial_mean_error_px": float(np.mean(tut)) if tut else float("nan"),
        "rms_check_px": float(np.sqrt(np.mean(allsq))),
    }


# ---------------------------------------------------------------------------
# OpenCV steps (cv2 imported lazily so the module imports without it)
# ---------------------------------------------------------------------------

def find_corners(gray: np.ndarray, cols: int, rows: int, fast_check: bool = False):
    """cv.findChessboardCorners with the default flags (adaptive threshold +
    normalise image), plus CALIB_CB_FAST_CHECK for the live preview."""
    import cv2
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast_check:
        flags += cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    return bool(found), corners


def refine_corners(gray: np.ndarray, corners: np.ndarray, cols: int, rows: int) -> tuple[np.ndarray, int]:
    """cv.cornerSubPix as in the tutorial; returns (refined corners, half window used)."""
    import cv2
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                SUBPIX_CRITERIA_ITERS, SUBPIX_CRITERIA_EPS)
    win = subpix_half_window(corners, cols, rows)
    return cv2.cornerSubPix(gray, corners.copy(), (win, win), (-1, -1), criteria), win


def calibrate(image_points: list[np.ndarray], image_size: tuple[int, int],
              cols: int, rows: int, square_mm: float,
              subpix_windows: list[int] | None = None,
              fix_k3: bool = True) -> dict:
    """cv.calibrateCamera on refined corners of every view; image_size is (w, h).
    By default fixes k3 = 0 (cv2.CALIB_FIX_K3, D8.9) because k3 is unstable on
    standard webcam lenses."""
    import cv2
    if len(image_points) < 3:
        raise ValueError("Need at least 3 views to calibrate (the tutorial asks for 10).")
    objp = object_points(cols, rows, square_mm)
    obj_list = [objp for _ in image_points]
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_list, image_points, tuple(image_size), None, None, flags=flags,
    )
    projected = [cv2.projectPoints(objp, rvecs[i], tvecs[i], K, dist)[0] for i in range(len(image_points))]
    stats = reprojection_stats(image_points, projected)
    w, h = int(image_size[0]), int(image_size[1])
    flag_note = "CALIB_FIX_K3" if fix_k3 else "no flags"
    return {
        "tool": "perception/camera_calib.py",
        "method": f"OpenCV tutorial {TUTORIAL_URL}: findChessboardCorners, cornerSubPix, calibrateCamera ({flag_note})",
        "date": datetime.now().isoformat(timespec="seconds"),
        "opencv_version": cv2.__version__,
        "resolution": [w, h],
        "pattern_inner_corners": [int(cols), int(rows)],
        "square_size_mm": float(square_mm),
        "n_views": len(image_points),
        "fix_k3": bool(fix_k3),
        "rms_reprojection_error_px": float(rms),
        "tutorial_mean_error_px": stats["tutorial_mean_error_px"],
        "per_view_rms_px": stats["per_view_rms_px"],
        "subpix_half_window_px": list(subpix_windows) if subpix_windows is not None else None,
        "camera_matrix": np.asarray(K, dtype=float).tolist(),
        "fx_px": float(K[0, 0]),
        "fy_px": float(K[1, 1]),
        "cx_px": float(K[0, 2]),
        "cy_px": float(K[1, 2]),
        "dist_coeffs": np.asarray(dist, dtype=float).ravel().tolist(),
        "dist_model": "OpenCV order k1, k2, p1, p2, k3",
        "units": "camera_matrix in px; extrinsics (not stored) in mm",
    }


def calibrate_from_images(paths: list[Path], cols: int, rows: int, square_mm: float,
                          fix_k3: bool = True) -> tuple[dict, list[str], list[str]]:
    """Calibrates from saved images. Returns (result, used, rejected) file names.
    All images must share one resolution."""
    import cv2
    used: list[str] = []
    rejected: list[str] = []
    pts: list[np.ndarray] = []
    wins: list[int] = []
    size = None
    for p in sorted(paths):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            rejected.append(p.name)
            continue
        hw = (img.shape[1], img.shape[0])
        if size is None:
            size = hw
        elif hw != size:
            raise ValueError(f"{p.name} is {hw[0]}x{hw[1]}, others are {size[0]}x{size[1]}")
        found, corners = find_corners(img, cols, rows)
        if not found:
            rejected.append(p.name)
            continue
        refined, win = refine_corners(img, corners, cols, rows)
        pts.append(refined)
        wins.append(win)
        used.append(p.name)
    if size is None or not pts:
        raise ValueError("No usable checkerboard views found.")
    result = calibrate(pts, size, cols, rows, square_mm, wins, fix_k3=fix_k3)
    result["views"] = used
    result["rejected_views"] = rejected
    return result, used, rejected


def format_result(r: dict) -> str:
    lines = [
        f"Resolution {r['resolution'][0]}x{r['resolution'][1]}, {r['n_views']} views, "
        f"pattern {r['pattern_inner_corners'][0]}x{r['pattern_inner_corners'][1]} inner corners, "
        f"square {r['square_size_mm']:.3f} mm",
        f"RMS re-projection error (calibrateCamera): {r['rms_reprojection_error_px']:.4f} px",
        f"Tutorial mean error (L2 / corners, mean over views): {r['tutorial_mean_error_px']:.4f} px",
        f"fx {r['fx_px']:.2f}  fy {r['fy_px']:.2f}  cx {r['cx_px']:.2f}  cy {r['cy_px']:.2f} (px)",
        "dist (k1 k2 p1 p2 k3): " + " ".join(f"{v:+.5f}" for v in r["dist_coeffs"]),
        "per-view RMS (px): " + " ".join(f"{v:.3f}" for v in r["per_view_rms_px"]),
    ]
    return "\n".join(lines)


def write_json(data: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Camera helpers (shared with perception/hand_probe.py)
# ---------------------------------------------------------------------------

BACKENDS = ("any", "dshow", "msmf")


def open_camera(index: int, width: int | None = None, height: int | None = None, backend: str = "any"):
    """cv.VideoCapture(index, api). backend 'any' is what cv.VideoCapture(index)
    uses by default."""
    import cv2
    api = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[backend]
    cap = cv2.VideoCapture(int(index), api)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam (camera index {index}, backend {backend}).")
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    return cap


def apply_focus_controls(cap, autofocus_off: bool = False, focus: float | None = None,
                         settings_dialog: bool = False) -> dict:
    """Optional focus requests; returns what set() returned and what get() reads
    back. Nothing is changed unless asked."""
    import cv2
    info: dict = {"autofocus_off_requested": bool(autofocus_off), "focus_requested": focus}
    if settings_dialog:
        info["settings_dialog_set_returned"] = bool(cap.set(cv2.CAP_PROP_SETTINGS, 0))
    if autofocus_off:
        info["autofocus_set_returned"] = bool(cap.set(cv2.CAP_PROP_AUTOFOCUS, 0))
    if focus is not None:
        info["focus_set_returned"] = bool(cap.set(cv2.CAP_PROP_FOCUS, float(focus)))
    info["autofocus_get"] = float(cap.get(cv2.CAP_PROP_AUTOFOCUS))
    info["focus_get"] = float(cap.get(cv2.CAP_PROP_FOCUS))
    return info


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def write_board_pdf(out: Path, cols: int = DEFAULT_COLS, rows: int = DEFAULT_ROWS,
                    square_mm: float = DEFAULT_BOARD_SQUARE_MM) -> Path:
    """Vector A4 landscape PDF with exact square size (print at 100 %, then
    measure the printed squares anyway)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    pw, ph = A4_LANDSCAPE_MM
    bw, bh = (cols + 1) * square_mm, (rows + 1) * square_mm
    mx, my = (pw - bw) / 2.0, (ph - bh) / 2.0
    if min(mx, my) < square_mm:
        raise ValueError(
            f"A {cols + 1}x{rows + 1}-square board of {square_mm} mm leaves a {min(mx, my):.1f} mm margin on A4; "
            "the detector wants at least a square-thick white border. Use smaller squares.")
    fig = plt.figure(figsize=(pw / 25.4, ph / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, pw)
    ax.set_ylim(ph, 0)
    ax.axis("off")
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                ax.add_patch(Rectangle((mx + i * square_mm, my + j * square_mm), square_mm, square_mm,
                                       facecolor="black", edgecolor="none"))
    ax.text(mx, ph - 6.0,
            f"{cols}x{rows} inner corners, {square_mm:g} mm squares. Print at 100 % (actual size); "
            f"measure {cols + 1} squares with a ruler and pass the measured square size.",
            fontsize=7, va="bottom")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def write_palm_json(length_mm: list[float], width_mm: list[float], out_dir: Path,
                    hand: str = "Right", note: str = "") -> Path:
    if not length_mm or not width_mm:
        raise ValueError("Give at least one length and one width reading.")
    if any((not math.isfinite(v)) or v <= 0 for v in list(length_mm) + list(width_mm)):
        raise ValueError("Readings must be positive millimetres.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = {
        "tool": "perception/camera_calib.py palm",
        "date": datetime.now().isoformat(timespec="seconds"),
        "hand": hand,
        "palm_length_mm": float(statistics.fmean(length_mm)),
        "palm_length_readings_mm": [float(v) for v in length_mm],
        "palm_length_definition": "wrist crease to middle-finger MCP joint (counterpart of MediaPipe landmarks 0 to 9)",
        "palm_width_mm": float(statistics.fmean(width_mm)),
        "palm_width_readings_mm": [float(v) for v in width_mm],
        "palm_width_definition": "index MCP joint to pinky MCP joint (counterpart of MediaPipe landmarks 5 to 17)",
        "note": note,
    }
    return write_json(data, out_dir / f"palm_{hand}_{stamp}.json")


def run_live(camera: int, width: int | None, height: int | None, cols: int, rows: int,
             square_mm: float, min_views: int, out_dir: Path, backend: str = "any",
             autofocus_off: bool = False, focus: float | None = None,
             settings_dialog: bool = False, save_views: bool = True) -> None:
    import cv2

    window = "Checkerboard calibration"
    cap = open_camera(camera, width, height, backend)
    cam_info = apply_focus_controls(cap, autofocus_off, focus, settings_dialog)
    print(f"Camera {camera} ({backend}): get width x height = "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}; "
          f"focus controls: {cam_info}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    views_dir = out_dir / f"views_{stamp}"
    accepted: list[np.ndarray] = []
    wins: list[int] = []
    view_names: list[str] = []
    size = None
    status = ""
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Failed to read frame from webcam (disconnected?).")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hw = (gray.shape[1], gray.shape[0])
            if size is None:
                size = hw
            elif hw != size:
                raise RuntimeError(f"Resolution changed from {size} to {hw} during capture.")
            found, corners = find_corners(gray, cols, rows, fast_check=True)
            vis = frame.copy()
            for c in accepted:   # coverage of earlier views
                for x, y in c.reshape(-1, 2):
                    cv2.circle(vis, (int(round(x)), int(round(y))), 2, (255, 160, 0), -1)
            if found:
                cv2.drawChessboardCorners(vis, (cols, rows), corners, found)
            lines = [
                f"{hw[0]}x{hw[1]} | views {len(accepted)}/{min_views} | board {'FOUND' if found else 'not found'}",
                "[space/a] accept  [u] undo  [c] calibrate+save  [q] quit",
                "Vary tilt (up to ~45 deg), distance and position; cover the corners of the image.",
            ]
            if status:
                lines.append(status)
            for i, t in enumerate(lines):
                cv2.putText(vis, t, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0) if i == 0 and found else (0, 215, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord(" "), ord("a")):
                if found:
                    refined, win = refine_corners(gray, corners, cols, rows)
                    accepted.append(refined)
                    wins.append(win)
                    name = f"view_{len(accepted):02d}.png"
                    if save_views:
                        views_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(views_dir / name), frame)
                    view_names.append(name)
                    status = f"Accepted view {len(accepted)}"
                else:
                    status = "Not accepted: board not fully detected"
            elif key == ord("u") and accepted:
                accepted.pop()
                wins.pop()
                removed = view_names.pop()
                status = f"Removed {removed} from the calibration (the PNG stays on disk)"
            elif key == ord("c"):
                if len(accepted) < min_views:
                    status = f"Need {min_views} views, have {len(accepted)}"
                    continue
                result = calibrate(accepted, size, cols, rows, square_mm, wins)
                result["camera"] = {"index": camera, "backend": backend, **cam_info}
                result["views"] = list(view_names)
                result["views_dir"] = str(views_dir) if save_views else None
                path = write_json(result, out_dir / f"camera_calib_{size[0]}x{size[1]}_"
                                                    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
                print(format_result(result))
                print(f"Saved {path}")
                status = f"RMS {result['rms_reprojection_error_px']:.3f} px, saved {path.name}"
            elif key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Checkerboard intrinsics and palm measurements (measurement only).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def pattern_args(p, square_required: bool) -> None:
        p.add_argument("--cols", type=int, default=DEFAULT_COLS, help="inner corners per row (default 9)")
        p.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="inner corners per column (default 6)")
        if square_required:
            p.add_argument("--square-mm", type=float, required=True,
                           help="printed square size in mm, measured with a ruler")
        else:
            p.add_argument("--square-mm", type=float, default=DEFAULT_BOARD_SQUARE_MM)

    pb = sub.add_parser("board", help="write a printable A4 checkerboard PDF")
    pattern_args(pb, square_required=False)
    pb.add_argument("--out", type=Path, default=DEFAULT_OUT / "checkerboard_9x6_22mm.pdf")

    pl = sub.add_parser("live", help="interactive capture and calibration")
    pattern_args(pl, square_required=True)
    pl.add_argument("--camera", type=int, default=0)
    pl.add_argument("--width", type=int, default=None)
    pl.add_argument("--height", type=int, default=None)
    pl.add_argument("--backend", choices=BACKENDS, default="any")
    pl.add_argument("--min-views", type=int, default=10, help="views needed before [c] (tutorial: at least 10)")
    pl.add_argument("--out", type=Path, default=DEFAULT_OUT)
    pl.add_argument("--autofocus-off", action="store_true", help="request CAP_PROP_AUTOFOCUS = 0")
    pl.add_argument("--focus", type=float, default=None, help="request CAP_PROP_FOCUS = value")
    pl.add_argument("--settings", action="store_true", help="open the driver dialog (DSHOW only)")
    pl.add_argument("--no-save-views", action="store_true", help="do not save accepted frames as PNG")

    pi = sub.add_parser("images", help="calibrate from a folder of saved views")
    pattern_args(pi, square_required=True)
    pi.add_argument("folder", type=Path)
    pi.add_argument("--out", type=Path, default=None, help="JSON path (default: <folder>/../camera_calib_<WxH>_images.json)")

    pp = sub.add_parser("palm", help="record ruler-measured palm length and width")
    pp.add_argument("--length-mm", type=float, nargs="+", required=True, help="wrist crease to middle MCP, one or more readings")
    pp.add_argument("--width-mm", type=float, nargs="+", required=True, help="index MCP to pinky MCP, one or more readings")
    pp.add_argument("--hand", choices=("Right", "Left"), default="Right")
    pp.add_argument("--note", default="", help="how and where the points were taken")
    pp.add_argument("--out", type=Path, default=DEFAULT_OUT)

    args = ap.parse_args(argv)
    if args.cmd == "board":
        path = write_board_pdf(args.out, args.cols, args.rows, args.square_mm)
        print(f"Wrote {path}. Print at 100 % (actual size), glue flat to stiff card, then measure the squares.")
    elif args.cmd == "live":
        run_live(args.camera, args.width, args.height, args.cols, args.rows, args.square_mm,
                 args.min_views, args.out, args.backend, args.autofocus_off, args.focus,
                 args.settings, save_views=not args.no_save_views)
    elif args.cmd == "images":
        paths = [p for p in args.folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
        result, used, rejected = calibrate_from_images(paths, args.cols, args.rows, args.square_mm)
        result["views_dir"] = str(args.folder)
        out = args.out or (args.folder.parent / f"camera_calib_{result['resolution'][0]}x{result['resolution'][1]}_images.json")
        write_json(result, out)
        print(format_result(result))
        print(f"Used {len(used)} views, rejected {len(rejected)}: {rejected}")
        print(f"Saved {out}")
    elif args.cmd == "palm":
        path = write_palm_json(args.length_mm, args.width_mm, args.out, args.hand, args.note)
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
