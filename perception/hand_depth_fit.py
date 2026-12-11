"""Offline inverse-depth fit and static-jitter analysis for hand_probe CSVs.

Reads CSV files logged by perception/hand_probe.py at tape-measured distances
(e.g. 30, 40, 50, 60, 75 cm, palm facing the camera), fits the pinhole inverse
model:

    Z_cm = k / palm_len_px

where k = f_px * L_palm_cm is the single scale constant, then reports per-
distance mean and standard deviation of the depth estimate plus static jitter
of the wrist landmark and palm-frame angles. Writes plots and summaries to
docs/media/hand_probe/ by default.

Wrist columns per distance:
    wrist_2d_within_capture_jitter_px   mean over captures of the per-capture
                                        2D SD (hypot of x and y SD): static jitter.
    wrist_2d_between_capture_spread_px  2D SD of all frames pooled across the
                                        captures at that distance; includes the
                                        jitter but is dominated by re-placing
                                        the hand between captures.

The depth estimate and palm angles follow the same split per distance:
    z_est_within_capture_jitter_cm      mean over captures of the per-capture SD
    z_est_between_capture_spread_cm     SD of all frames pooled across captures
    roll_within_capture_jitter_deg      mean over captures of the per-capture
                                        circular SD
    roll_between_capture_spread_deg     circular SD of all frames pooled
    pitch_within_capture_jitter_deg     as roll
    pitch_between_capture_spread_deg    as roll
The pooled keys were called z_est_std_cm, roll_std_deg and pitch_std_deg
before 2026-12-11; the values are computed the same way.

Run from the repo root:
    python -m perception.hand_depth_fit docs/media/hand_probe/captures
    python -m perception.hand_depth_fit file1.csv file2.csv --out docs/media/hand_probe
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

import numpy as np

DEFAULT_OUT = Path("docs/media/hand_probe")
_DIST_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(cm)?\s*$", re.IGNORECASE)


def parse_distance_cm(label: str) -> float | None:
    """Parses a numeric distance in cm from a capture label (e.g. '50', '50cm',
    '50.0 cm'). Returns None for non-distance labels such as 'pinch_open'."""
    m = _DIST_RE.match(str(label))
    if not m:
        return None
    val = float(m.group(1))
    return val if val > 0.0 else None


def _circular_stats_deg(angles_deg: np.ndarray) -> tuple[float, float]:
    """Mean and sample std (ddof=1) of angles in degrees, unwrapped around the
    circular mean so values near +-180 deg do not suffer wraparound bias."""
    vals = angles_deg[np.isfinite(angles_deg)]
    if vals.size == 0:
        return float("nan"), float("nan")
    rad = np.radians(vals)
    mean_rad = math.atan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad))))
    # Shortest signed angular residual in (-pi, pi].
    diff_deg = np.degrees(np.arctan2(np.sin(rad - mean_rad), np.cos(rad - mean_rad)))
    std_deg = float(np.std(diff_deg, ddof=1)) if vals.size > 1 else float("nan")
    return math.degrees(mean_rad), std_deg


def _safe_std(vals: np.ndarray) -> float:
    vals = vals[np.isfinite(vals)]
    return float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan")


def _safe_mean(vals: np.ndarray) -> float:
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size > 0 else float("nan")


def collect_csv_paths(inputs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for p in inputs:
        if p.is_dir():
            paths.extend(sorted(p.glob("*.csv")))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {p}")
    return paths


def load_rows(paths: list[Path], handedness: str | None = None) -> tuple[list[dict], int]:
    """Loads rows with numeric distance labels from the given CSV files.
    Returns (valid_rows, skipped_non_distance_count)."""
    rows: list[dict] = []
    skipped = 0
    want_h = handedness.strip().lower() if handedness else None
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for raw in reader:
                dist = parse_distance_cm(raw.get("label", ""))
                if dist is None:
                    skipped += 1
                    continue
                if want_h and str(raw.get("handedness", "")).strip().lower() != want_h:
                    continue
                try:
                    plen = float(raw["palm_len_px"])
                except (KeyError, ValueError):
                    continue
                if not math.isfinite(plen) or plen <= 0.0:
                    continue
                rows.append({
                    "distance_cm": dist,
                    "palm_len_px": plen,
                    "palm_wid_px": float(raw.get("palm_wid_px", "nan")),
                    "wrist_x_px": float(raw.get("wrist_x_px", "nan")),
                    "wrist_y_px": float(raw.get("wrist_y_px", "nan")),
                    "pinch_norm": float(raw.get("pinch_norm", "nan")),
                    "palm_roll_deg": float(raw.get("palm_roll_deg", "nan")),
                    "palm_pitch_deg": float(raw.get("palm_pitch_deg", "nan")),
                    "score": float(raw.get("score", "nan")),
                    "source": path.name,
                })
    return rows, skipped


def fit_inverse_model(distances_cm: np.ndarray, size_px: np.ndarray) -> float:
    """Fits ``Z_cm = k / size_px`` by ordinary least squares in depth (cm):

        k = sum(Z_i / l_i) / sum(1 / l_i^2)

    Minimises sum((Z_i - k / l_i)^2) directly in centimetres.
    """
    z = np.asarray(distances_cm, dtype=float)
    l = np.asarray(size_px, dtype=float)
    valid = np.isfinite(z) & np.isfinite(l) & (z > 0.0) & (l > 0.0)
    if not np.any(valid):
        raise ValueError("No valid positive (distance, size_px) samples to fit.")
    inv_l = 1.0 / l[valid]
    k = float(np.dot(z[valid], inv_l) / np.dot(inv_l, inv_l))
    return k


def analyse_rows(rows: list[dict], metric: str = "palm_len_px") -> dict:
    """Fits the inverse depth model and computes per-distance summary metrics."""
    if not rows:
        raise ValueError("No valid distance-labelled rows to analyse.")
    if metric not in ("palm_len_px", "palm_wid_px"):
        raise ValueError(f"Unsupported metric {metric!r}; expected 'palm_len_px' or 'palm_wid_px'")

    z_all = np.array([r["distance_cm"] for r in rows], dtype=float)
    s_all = np.array([r[metric] for r in rows], dtype=float)
    k = fit_inverse_model(z_all, s_all)

    # Also fit palm width (or length) as a secondary reference if finite.
    other_metric = "palm_wid_px" if metric == "palm_len_px" else "palm_len_px"
    o_all = np.array([r[other_metric] for r in rows], dtype=float)
    k_other = fit_inverse_model(z_all, o_all) if np.any(np.isfinite(o_all) & (o_all > 0)) else float("nan")

    z_est_all = k / s_all
    overall_rmse = float(np.sqrt(np.mean((z_est_all - z_all) ** 2)))
    overall_mae = float(np.mean(np.abs(z_est_all - z_all)))

    per_distance: list[dict] = []
    for d_cm in sorted({r["distance_cm"] for r in rows}):
        sub = [r for r in rows if r["distance_cm"] == d_cm]
        plen = np.array([r["palm_len_px"] for r in sub], dtype=float)
        pwid = np.array([r["palm_wid_px"] for r in sub], dtype=float)
        wx = np.array([r["wrist_x_px"] for r in sub], dtype=float)
        wy = np.array([r["wrist_y_px"] for r in sub], dtype=float)
        roll = np.array([r["palm_roll_deg"] for r in sub], dtype=float)
        pitch = np.array([r["palm_pitch_deg"] for r in sub], dtype=float)
        pinch = np.array([r["pinch_norm"] for r in sub], dtype=float)

        size_sub = plen if metric == "palm_len_px" else pwid
        z_est = k / size_sub
        z_mean = _safe_mean(z_est)
        z_std = _safe_std(z_est)
        z_rmse = float(np.sqrt(np.mean((z_est - d_cm) ** 2)))

        # Pooled over every capture at this distance: between-capture spread.
        wx_std = _safe_std(wx)
        wy_std = _safe_std(wy)
        w2d_spread = float(math.hypot(wx_std, wy_std)) if (math.isfinite(wx_std) and math.isfinite(wy_std)) else float("nan")
        # Per capture (source CSV), then averaged: within-capture static jitter.
        # Captures with fewer than two finite frames give NaN and are left out.
        per_cap_jitter: list[float] = []
        per_cap_z: list[float] = []
        per_cap_roll: list[float] = []
        per_cap_pitch: list[float] = []
        for src in sorted({r["source"] for r in sub}):
            in_cap = np.array([r["source"] == src for r in sub], dtype=bool)
            cx = _safe_std(wx[in_cap])
            cy = _safe_std(wy[in_cap])
            if math.isfinite(cx) and math.isfinite(cy):
                per_cap_jitter.append(math.hypot(cx, cy))
            per_cap_z.append(_safe_std(z_est[in_cap]))
            per_cap_roll.append(_circular_stats_deg(roll[in_cap])[1])
            per_cap_pitch.append(_circular_stats_deg(pitch[in_cap])[1])
        w2d_within = float(np.mean(per_cap_jitter)) if per_cap_jitter else float("nan")
        z_within = _safe_mean(np.array(per_cap_z, dtype=float))
        roll_within = _safe_mean(np.array(per_cap_roll, dtype=float))
        pitch_within = _safe_mean(np.array(per_cap_pitch, dtype=float))
        # Pooled over every capture at this distance: between-capture spread.
        roll_mean, roll_std = _circular_stats_deg(roll)
        pitch_mean, pitch_std = _circular_stats_deg(pitch)

        per_distance.append({
            "distance_cm": float(d_cm),
            "n_frames": len(sub),
            "n_captures": len({r["source"] for r in sub}),
            "palm_len_mean_px": _safe_mean(plen),
            "palm_len_std_px": _safe_std(plen),
            "palm_wid_mean_px": _safe_mean(pwid),
            "palm_wid_std_px": _safe_std(pwid),
            "z_est_mean_cm": z_mean,
            "z_est_between_capture_spread_cm": z_std,
            "z_est_within_capture_jitter_cm": z_within,
            "z_bias_cm": z_mean - float(d_cm),
            "z_rmse_cm": z_rmse,
            "wrist_x_pooled_std_px": wx_std,
            "wrist_y_pooled_std_px": wy_std,
            "wrist_2d_between_capture_spread_px": w2d_spread,
            "wrist_2d_within_capture_jitter_px": w2d_within,
            "roll_mean_deg": roll_mean,
            "roll_between_capture_spread_deg": roll_std,
            "roll_within_capture_jitter_deg": roll_within,
            "pitch_mean_deg": pitch_mean,
            "pitch_between_capture_spread_deg": pitch_std,
            "pitch_within_capture_jitter_deg": pitch_within,
            "pinch_norm_mean": _safe_mean(pinch),
            "pinch_norm_std": _safe_std(pinch),
        })

    return {
        "metric": metric,
        "k_px_cm": k,
        "other_metric": other_metric,
        "k_other_px_cm": k_other,
        "n_total_frames": len(rows),
        "overall_rmse_cm": overall_rmse,
        "overall_mae_cm": overall_mae,
        "per_distance": per_distance,
    }


def plot_results(summary: dict, rows: list[dict], out_dir: Path) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    metric = summary["metric"]
    k = summary["k_px_cm"]
    pd_rows = summary["per_distance"]

    d_true = np.array([r["distance_cm"] for r in pd_rows], dtype=float)
    z_mean = np.array([r["z_est_mean_cm"] for r in pd_rows], dtype=float)
    z_std = np.array([r["z_est_between_capture_spread_cm"] for r in pd_rows], dtype=float)
    s_mean = np.array([r["palm_len_mean_px" if metric == "palm_len_px" else "palm_wid_mean_px"] for r in pd_rows], dtype=float)
    s_std = np.array([r["palm_len_std_px" if metric == "palm_len_px" else "palm_wid_std_px"] for r in pd_rows], dtype=float)

    # --- Figure 1: inverse fit + estimated vs true distance ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=140)
    z_grid = np.linspace(max(10.0, d_true.min() * 0.85), d_true.max() * 1.1, 200)

    raw_d = np.array([r["distance_cm"] for r in rows], dtype=float)
    raw_s = np.array([r[metric] for r in rows], dtype=float)
    ax1.scatter(raw_d, raw_s, s=8, alpha=0.25, color="#0072B2", label="frames")
    ax1.errorbar(d_true, s_mean, yerr=np.where(np.isfinite(s_std), s_std, 0.0),
                 fmt="o", color="#0072B2", capsize=3, label="mean +/- std")
    ax1.plot(z_grid, k / z_grid, "-", color="#D55E00", linewidth=1.8,
             label=f"fit: {metric} = {k:.1f} / Z")
    ax1.set_xlabel("measured distance Z (cm)")
    ax1.set_ylabel(f"{metric} (px)")
    ax1.set_title("Apparent palm size vs distance", fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend(frameon=False, fontsize=8)

    ax2.plot([z_grid[0], z_grid[-1]], [z_grid[0], z_grid[-1]], "--", color="#666666",
             linewidth=1.2, label="ideal Z_est = Z_true")
    ax2.errorbar(d_true, z_mean, yerr=np.where(np.isfinite(z_std), z_std, 0.0),
                 fmt="o", color="#009E73", capsize=3,
                 label=f"Z_est = {k:.1f} / {metric} (RMSE {summary['overall_rmse_cm']:.2f} cm)")
    ax2.set_xlabel("measured distance Z_true (cm)")
    ax2.set_ylabel("estimated distance Z_est (cm)")
    ax2.set_title("Inverse-model depth estimate", fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fit_path = out_dir / "depth_fit.png"
    fig.savefig(fit_path)
    plt.close(fig)

    # --- Figure 2: static jitter vs distance ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=140)
    ax1.plot(d_true, [r["z_est_within_capture_jitter_cm"] for r in pd_rows], "o-", color="#009E73",
             label="within-capture jitter (mean per-capture SD)")
    ax1.plot(d_true, [r["z_est_between_capture_spread_cm"] for r in pd_rows], "o-", color="#0072B2",
             label="between-capture spread (pooled SD)")
    ax1.set_xlabel("distance (cm)")
    ax1.set_ylabel("depth estimate SD (cm)")
    ax1.set_title("Depth: jitter vs re-placement", fontsize=10)
    ax1.grid(alpha=0.3)
    z_vals = np.array([r["z_est_between_capture_spread_cm"] for r in pd_rows]
                      + [r["z_est_within_capture_jitter_cm"] for r in pd_rows], dtype=float)
    if np.any(np.isfinite(z_vals)):
        ax1.set_ylim(0.0, 1.6 * float(np.nanmax(z_vals)))  # headroom so the legend clears the data
    ax1.legend(frameon=False, fontsize=7, loc="upper left")

    ax2.plot(d_true, [r["wrist_2d_within_capture_jitter_px"] for r in pd_rows], "o-", color="#009E73",
             label="2D within-capture jitter (mean per-capture SD)")
    ax2.plot(d_true, [r["wrist_2d_between_capture_spread_px"] for r in pd_rows], "o-", color="#0072B2",
             label="2D between-capture spread (pooled SD)")
    ax2.plot(d_true, [r["wrist_x_pooled_std_px"] for r in pd_rows], "s--", color="#56B4E9", label="x pooled SD")
    ax2.plot(d_true, [r["wrist_y_pooled_std_px"] for r in pd_rows], "^--", color="#CC79A7", label="y pooled SD")
    ax2.set_xlabel("distance (cm)")
    ax2.set_ylabel("wrist position SD (px)")
    ax2.set_title("Wrist: jitter vs re-placement", fontsize=10)
    ax2.grid(alpha=0.3)
    w_vals = np.array([r["wrist_2d_between_capture_spread_px"] for r in pd_rows], dtype=float)
    if np.any(np.isfinite(w_vals)):
        ax2.set_ylim(0.0, 1.6 * float(np.nanmax(w_vals)))  # headroom so the legend clears the data
    ax2.legend(frameon=False, fontsize=7, loc="upper left")

    ax3.plot(d_true, [r["roll_within_capture_jitter_deg"] for r in pd_rows], "o-", color="#D55E00",
             label="roll within-capture jitter")
    ax3.plot(d_true, [r["roll_between_capture_spread_deg"] for r in pd_rows], "o--", color="#D55E00",
             label="roll between-capture spread")
    ax3.plot(d_true, [r["pitch_within_capture_jitter_deg"] for r in pd_rows], "s-", color="#E69F00",
             label="pitch within-capture jitter")
    ax3.plot(d_true, [r["pitch_between_capture_spread_deg"] for r in pd_rows], "s--", color="#E69F00",
             label="pitch between-capture spread")
    ax3.set_xlabel("distance (cm)")
    ax3.set_ylabel("angle SD (deg)")
    ax3.set_title("Palm angles: jitter vs re-placement", fontsize=10)
    ax3.grid(alpha=0.3)
    a_vals = np.array([r[key] for r in pd_rows for key in (
        "roll_within_capture_jitter_deg", "roll_between_capture_spread_deg",
        "pitch_within_capture_jitter_deg", "pitch_between_capture_spread_deg")], dtype=float)
    if np.any(np.isfinite(a_vals)):
        ax3.set_ylim(0.0, 1.6 * float(np.nanmax(a_vals)))  # headroom so the legend clears the data
    ax3.legend(frameon=False, fontsize=7, loc="upper left")

    fig.tight_layout()
    jitter_path = out_dir / "static_jitter.png"
    fig.savefig(jitter_path)
    plt.close(fig)
    return fit_path, jitter_path


def write_summaries(summary: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "depth_fit_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = out_dir / "depth_fit_summary.csv"
    pd_rows = summary["per_distance"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pd_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pd_rows)
    return json_path, csv_path


def format_report(summary: dict) -> str:
    def fmt(v: float, prec: int = 2) -> str:
        return "n/a" if not math.isfinite(v) else f"{v:.{prec}f}"

    header = (
        f"{'Z_true':>6} {'n':>4} | {'palmL(px)':>14} | {'Z_est(cm)':>14} {'bias':>7} {'z_within':>8} | "
        f"{'wrist_within':>12} {'wrist_between':>13} | {'roll_within':>11} {'roll_between':>12} | "
        f"{'pitch_within':>12} {'pitch_between':>13}"
    )
    lines = [
        f"Inverse depth model: Z_cm = {summary['k_px_cm']:.2f} / {summary['metric']} "
        f"({summary['n_total_frames']} frames; overall RMSE {summary['overall_rmse_cm']:.2f} cm, "
        f"MAE {summary['overall_mae_cm']:.2f} cm)",
        f"Reference secondary constant ({summary['other_metric']}): k = {fmt(summary['k_other_px_cm'], 2)} px*cm",
        "",
        header,
        "-" * len(header),
    ]
    for r in summary["per_distance"]:
        pl = f"{fmt(r['palm_len_mean_px'], 1)}+/-{fmt(r['palm_len_std_px'], 1)}"
        ze = f"{fmt(r['z_est_mean_cm'], 2)}+/-{fmt(r['z_est_between_capture_spread_cm'], 2)}"
        lines.append(
            f"{r['distance_cm']:6.1f} {r['n_frames']:4d} | {pl:>14} | {ze:>14} {r['z_bias_cm']:+7.2f} "
            f"{fmt(r['z_est_within_capture_jitter_cm'], 2):>6}cm | "
            f"{fmt(r['wrist_2d_within_capture_jitter_px'], 2):>10}px "
            f"{fmt(r['wrist_2d_between_capture_spread_px'], 2):>11}px | "
            f"{fmt(r['roll_within_capture_jitter_deg'], 2):>8}deg "
            f"{fmt(r['roll_between_capture_spread_deg'], 2):>9}deg | "
            f"{fmt(r['pitch_within_capture_jitter_deg'], 2):>9}deg "
            f"{fmt(r['pitch_between_capture_spread_deg'], 2):>10}deg"
        )
    lines += [
        "",
        "*_within: mean over captures of the per-capture SD (static jitter); z_within is",
        "the depth estimate, wrist_within the 2D wrist SD, roll/pitch circular SDs.",
        "*_between and the +/- in palmL and Z_est: SD of all frames pooled across",
        "captures at that distance (includes re-placing the hand between captures).",
    ]
    return "\n".join(lines)


def run_fit(
    inputs: list[Path],
    out_dir: Path = DEFAULT_OUT,
    *,
    handedness: str | None = None,
    metric: str = "palm_len_px",
    plots: bool = True,
) -> dict:
    paths = collect_csv_paths(inputs)
    if not paths:
        raise SystemExit("No CSV files found in inputs.")
    rows, skipped = load_rows(paths, handedness=handedness)
    if not rows:
        raise SystemExit(f"No valid numeric-distance rows found across {len(paths)} CSV files (skipped {skipped}).")
    summary = analyse_rows(rows, metric=metric)
    summary["n_csv_files"] = len(paths)
    summary["skipped_non_distance_rows"] = skipped
    json_path, csv_path = write_summaries(summary, out_dir)
    summary["summary_json"] = str(json_path)
    summary["summary_csv"] = str(csv_path)
    if plots:
        fit_png, jitter_png = plot_results(summary, rows, out_dir)
        summary["depth_fit_png"] = str(fit_png)
        summary["static_jitter_png"] = str(jitter_png)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fit inverse depth vs palm length from hand_probe CSVs and plot static jitter.",
    )
    ap.add_argument("inputs", nargs="+", type=Path, help="CSV files or directories containing hand_probe CSVs")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory for plots and summaries")
    ap.add_argument("--handedness", choices=("Left", "Right"), default=None,
                    help="optional filter for one hand label")
    ap.add_argument("--metric", choices=("palm_len_px", "palm_wid_px"), default="palm_len_px",
                    help="palm size metric for the inverse model (default: palm_len_px)")
    ap.add_argument("--no-plots", action="store_true", help="skip PNG generation")
    args = ap.parse_args(argv)
    summary = run_fit(args.inputs, args.out, handedness=args.handedness,
                      metric=args.metric, plots=not args.no_plots)
    print(format_report(summary))
    print(f"\nSaved summaries to {summary['summary_json']} and {summary['summary_csv']}")
    if not args.no_plots:
        print(f"Saved plots to {summary['depth_fit_png']} and {summary['static_jitter_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
