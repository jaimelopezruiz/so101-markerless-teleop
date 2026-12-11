"""Offline analysis of hand-probe v2 session (21 image + 21 world landmarks, calibrated camera).

Evaluates the 4 open T7 decisions directly from a v2 session folder:
  - Q3  (Depth method): inv2:len, min(len,wid), D3 (3D-corrected len/wid blend),
                        and PnP (fixed rigid palm template SQPNP/Iterative, planar IPPE,
                        per-frame world_landmarks SQPNP) across flat (LOCO/LODO),
                        pitch, roll, diagonal tilts, pinch, and moving captures.
  - Q10 (Pinch):        2D/palm_len, 2D/max(len, k*wid), 3D world thumb-index distance (mm)
                        across static open/closed (30/50/70 cm), partial gaps (10/20/40 mm),
                        tilts (false-close check), and slow/med/fast transitions.
  - Q11 (Pinch-depth):  depth shift between pinch_open, pinch_closed, and during transitions.
  - Q12 (Filtering):    One Euro (min_cutoff, beta) lag, overshoot, static noise, and
                        frame dropouts on real moving depth steps and lateral sweeps.

Run from repo root:
    python -m experiments.t7_analysis.analyze_v2_session docs/media/hand_probe/session_20261211
"""
from __future__ import annotations

import csv
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PALM_5 = (0, 5, 9, 13, 17)
PALM_4 = (0, 5, 9, 17)
THUMB_TIP = 4
INDEX_TIP = 8


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def img_pts(row: dict, ids) -> np.ndarray:
    return np.array([[float(row[f"img{i:02d}_x_px"]), float(row[f"img{i:02d}_y_px"])] for i in ids], dtype=np.float64)


def wld_pts(row: dict, ids) -> np.ndarray:
    return np.array([[float(row[f"world{i:02d}_x_m"]), float(row[f"world{i:02d}_y_m"]),
                      float(row[f"world{i:02d}_z_m"])] for i in ids], dtype=np.float64)


def build_rigid_palm_template(flat_rows: list[dict], ruler_len_mm: float, ruler_wid_mm: float):
    """Build canonical 3D rigid palm template (mm) from flat-capture world landmarks aligned
    to a palm frame, plus a strictly planar 4-point template for IPPE."""
    aligned_5 = []
    for r in flat_rows:
        pts = wld_pts(r, PALM_5) * 1000.0  # mm
        p0, p5, p9, p13, p17 = pts
        v_up = p9 - p0
        u_up = v_up / np.linalg.norm(v_up)
        v_x = p5 - p17
        v_x = v_x - np.dot(v_x, u_up) * u_up
        u_x = v_x / np.linalg.norm(v_x)
        u_n = np.cross(u_x, u_up)
        R = np.column_stack([u_x, u_up, u_n])  # local -> world
        local = (pts - p0) @ R                 # origin at wrist 0
        aligned_5.append(local)
    mean_5 = np.mean(aligned_5, axis=0)
    mp_len = float(np.linalg.norm(mean_5[2] - mean_5[0]))
    mp_wid = float(np.linalg.norm(mean_5[1] - mean_5[4]))
    # Scale uniformly by ruler length (or per-axis check)
    scale_len = ruler_len_mm / mp_len
    tmpl_5_mp = mean_5.copy()
    tmpl_5_ruler = mean_5 * scale_len
    # Planar 4-point template (0, 5, 9, 17) with z=0 using ruler dimensions
    tmpl_4_planar = mean_5[[0, 1, 2, 4]].copy()
    tmpl_4_planar[:, 2] = 0.0
    tmpl_4_planar[:, 1] *= ruler_len_mm / mp_len
    tmpl_4_planar[:, 0] *= ruler_wid_mm / mp_wid
    return tmpl_5_mp, tmpl_5_ruler, tmpl_4_planar, mp_len, mp_wid


def pnp_z_cm(obj_mm: np.ndarray, pts_2d: np.ndarray, K: np.ndarray, dist: np.ndarray,
             method: str = "sqpnp") -> float:
    if method == "sqpnp":
        ok, rvec, tvec = cv2.solvePnP(obj_mm, pts_2d, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        return float(tvec[2, 0]) / 10.0 if ok and tvec[2, 0] > 0 else float("nan")
    if method == "epnp_iter":
        ok, rvec, tvec = cv2.solvePnP(obj_mm, pts_2d, K, dist, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return float("nan")
        ok, rvec, tvec = cv2.solvePnP(obj_mm, pts_2d, K, dist, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
        return float(tvec[2, 0]) / 10.0 if ok and tvec[2, 0] > 0 else float("nan")
    if method == "ippe":
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj_mm, pts_2d, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if n <= 0:
            return float("nan")
        # Pick positive-Z solution with lowest reprojection error
        best_z = float("nan")
        best_e = float("inf")
        for tv, e in zip(tvecs, errs):
            z = float(tv[2, 0])
            ev = float(e[0])
            if z > 0 and ev < best_e:
                best_e = ev
                best_z = z / 10.0
        return best_z
    raise ValueError(method)


def fit_linear_inv(signals: np.ndarray, z_true: np.ndarray) -> tuple[float, float]:
    """Fit Z = a / s + b by least squares."""
    X = np.column_stack([1.0 / signals, np.ones_like(signals)])
    a, b = np.linalg.lstsq(X, z_true, rcond=None)[0]
    return float(a), float(b)


def fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([x, np.ones_like(x)])
    a, b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(a), float(b)


def extract_row_features(r: dict, K: np.ndarray, dist: np.ndarray,
                         tmpl_5_ruler: np.ndarray, tmpl_4_planar: np.ndarray) -> dict:
    plen = float(r["palm_len_px"])
    pwid = float(r["palm_wid_px"])
    pinch_px = float(r["pinch_px"])
    pinch_norm = float(r["pinch_norm"])

    # 3D world landmarks
    w_palm = wld_pts(r, PALM_5) * 1000.0  # mm
    w_len_v = w_palm[2] - w_palm[0]
    w_wid_v = w_palm[1] - w_palm[4]
    w_len_3d = float(np.linalg.norm(w_len_v))
    w_wid_3d = float(np.linalg.norm(w_wid_v))
    cos_len = float(math.hypot(w_len_v[0], w_len_v[1]) / max(w_len_3d, 1e-6))
    cos_wid = float(math.hypot(w_wid_v[0], w_wid_v[1]) / max(w_wid_3d, 1e-6))

    # 3D pinch distance (mm)
    w4, w8 = wld_pts(r, (THUMB_TIP, INDEX_TIP)) * 1000.0
    pinch_3d_mm = float(np.linalg.norm(w8 - w4))

    # PnP depths (raw cm from camera center)
    p2_5 = img_pts(r, PALM_5)
    p2_4 = img_pts(r, PALM_4)
    z_pnp_sq = pnp_z_cm(tmpl_5_ruler, p2_5, K, dist, "sqpnp")
    z_pnp_it = pnp_z_cm(tmpl_5_ruler, p2_5, K, dist, "epnp_iter")
    z_pnp_ippe = pnp_z_cm(tmpl_4_planar, p2_4, K, dist, "ippe")
    # Per-frame world landmarks (centered at wrist)
    z_pnp_frame = pnp_z_cm(w_palm - w_palm[0], p2_5, K, dist, "sqpnp")

    return {
        "t": float(r["timestamp_s"]),
        "frame_idx": int(r["frame_idx"]),
        "score": float(r["score"]),
        "wrist_x": float(r["wrist_x_px"]),
        "wrist_y": float(r["wrist_y_px"]),
        "plen": plen,
        "pwid": pwid,
        "cos_len": cos_len,
        "cos_wid": cos_wid,
        "len_corr": plen / max(cos_len, 0.25),
        "wid_corr": pwid / max(cos_wid, 0.25),
        "z_pnp_sq": z_pnp_sq,
        "z_pnp_it": z_pnp_it,
        "z_pnp_ippe": z_pnp_ippe,
        "z_pnp_frame": z_pnp_frame,
        "pinch_px": pinch_px,
        "pinch_norm": pinch_norm,
        "pinch_3d_mm": pinch_3d_mm,
        "roll": float(r["palm_roll_deg"]),
        "pitch": float(r["palm_pitch_deg"]),
    }


def one_euro_1d(t: np.ndarray, x: np.ndarray, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> np.ndarray:
    def alpha(fc, dt):
        tau = 1.0 / (2.0 * math.pi * fc)
        return 1.0 / (1.0 + tau / dt)

    y = np.empty_like(x)
    y[0] = x[0]
    dx_f = 0.0
    for i in range(1, len(x)):
        dt = max(float(t[i] - t[i - 1]), 1e-3)
        dx = (x[i] - x[i - 1]) / dt
        ad = alpha(d_cutoff, dt)
        dx_f = ad * dx + (1.0 - ad) * dx_f
        fc = min_cutoff + beta * abs(dx_f)
        a = alpha(fc, dt)
        y[i] = a * x[i] + (1.0 - a) * y[i - 1]
    return y


def main(session_dir: Path) -> None:
    calib_files = sorted((session_dir / "calib").glob("camera_calib_*.json"))
    palm_files = sorted(session_dir.glob("palm_*.json"))
    assert calib_files, f"No calibration JSON in {session_dir / 'calib'}"
    assert palm_files, f"No palm JSON in {session_dir}"
    calib = json.loads(calib_files[-1].read_text(encoding="utf-8"))
    palm = json.loads(palm_files[-1].read_text(encoding="utf-8"))

    K = np.array(calib["camera_matrix"], dtype=np.float64)
    dist = np.array(calib["dist_coeffs"], dtype=np.float64)
    ruler_len_mm = float(palm["palm_length_mm"])
    ruler_wid_mm = float(palm["palm_width_mm"])
    ratio_lw = ruler_len_mm / ruler_wid_mm

    print(f"Session: {session_dir.name}")
    print(f"Calib: fx={K[0,0]:.2f} fy={K[1,1]:.2f} cx={K[0,2]:.2f} cy={K[1,2]:.2f} RMS={calib['rms_reprojection_error_px']:.4f} px")
    print(f"Palm ruler: len={ruler_len_mm:.2f} mm, wid={ruler_wid_mm:.2f} mm, ratio={ratio_lw:.3f}")

    # Load all captures
    cap_paths = sorted((session_dir / "captures").glob("*.csv"))
    captures = []
    flat_rows_all = []
    for p in cap_paths:
        rows = load_csv(p)
        if not rows:
            continue
        lbl = rows[0]["label"].strip()
        is_flat = False
        z_true = None
        try:
            z_true = float(lbl)
            is_flat = True
            flat_rows_all.extend(rows)
        except ValueError:
            pass
        captures.append({"path": p, "label": lbl, "is_flat": is_flat, "z_true": z_true, "rows": rows})

    tmpl_5_mp, tmpl_5_ruler, tmpl_4_planar, mp_len, mp_wid = build_rigid_palm_template(
        flat_rows_all, ruler_len_mm, ruler_wid_mm
    )
    print(f"MediaPipe flat 3D palm: len={mp_len:.2f} mm, wid={mp_wid:.2f} mm (ratio {mp_len/mp_wid:.3f})")

    # Extract features for every capture
    for cap in captures:
        cap["feats"] = [extract_row_features(r, K, dist, tmpl_5_ruler, tmpl_4_planar) for r in cap["rows"]]

    flat_caps = [c for c in captures if c["is_flat"]]

    # Fit depth models on all flat captures (and compute LOCO/LODO CV)
    def eval_flat_models(train_caps):
        pl = np.array([f["plen"] for c in train_caps for f in c["feats"]])
        pw = np.array([f["pwid"] for c in train_caps for f in c["feats"]])
        lc = np.array([f["len_corr"] for c in train_caps for f in c["feats"]])
        wc = np.array([f["wid_corr"] for c in train_caps for f in c["feats"]])
        zt = np.array([c["z_true"] for c in train_caps for _ in c["feats"]])
        pnp_sq = np.array([f["z_pnp_sq"] for c in train_caps for f in c["feats"]])
        pnp_it = np.array([f["z_pnp_it"] for c in train_caps for f in c["feats"]])
        pnp_ip = np.array([f["z_pnp_ippe"] for c in train_caps for f in c["feats"]])
        pnp_fr = np.array([f["z_pnp_frame"] for c in train_caps for f in c["feats"]])
        return {
            "inv2_len": fit_linear_inv(pl, zt),
            "inv2_wid": fit_linear_inv(pw, zt),
            "d3_len": fit_linear_inv(lc, zt),
            "d3_wid": fit_linear_inv(wc, zt),
            "pnp_sq_cal": fit_affine(pnp_sq[np.isfinite(pnp_sq)], zt[np.isfinite(pnp_sq)]),
            "pnp_it_cal": fit_affine(pnp_it[np.isfinite(pnp_it)], zt[np.isfinite(pnp_it)]),
            "pnp_ippe_cal": fit_affine(pnp_ip[np.isfinite(pnp_ip)], zt[np.isfinite(pnp_ip)]),
            "pnp_frame_cal": fit_affine(pnp_fr[np.isfinite(pnp_fr)], zt[np.isfinite(pnp_fr)]),
        }

    def predict_z(feats: list[dict], params: dict) -> dict[str, np.ndarray]:
        pl = np.array([f["plen"] for f in feats])
        pw = np.array([f["pwid"] for f in feats])
        lc = np.array([f["len_corr"] for f in feats])
        wc = np.array([f["wid_corr"] for f in feats])
        cl = np.array([f["cos_len"] for f in feats])
        cw = np.array([f["cos_wid"] for f in feats])
        a_l, b_l = params["inv2_len"]
        a_w, b_w = params["inv2_wid"]
        z_l = a_l / pl + b_l
        z_w = a_w / pw + b_w
        al3, bl3 = params["d3_len"]
        aw3, bw3 = params["d3_wid"]
        zl3 = al3 / lc + bl3
        zw3 = aw3 / wc + bw3
        # Weighted D3 blend favouring the less-foreshortened segment (power 4)
        wl = np.power(np.clip(cl, 0.0, 1.0), 4)
        ww = np.power(np.clip(cw, 0.0, 1.0), 4)
        z_d3_blend = (wl * zl3 + ww * zw3) / np.maximum(wl + ww, 1e-9)

        sq = np.array([f["z_pnp_sq"] for f in feats])
        it = np.array([f["z_pnp_it"] for f in feats])
        ip = np.array([f["z_pnp_ippe"] for f in feats])
        fr = np.array([f["z_pnp_frame"] for f in feats])
        asq, bsq = params["pnp_sq_cal"]
        ait, bit = params["pnp_it_cal"]
        aip, bip = params["pnp_ippe_cal"]
        afr, bfr = params["pnp_frame_cal"]
        return {
            "inv2_len": z_l,
            "min_lw": np.minimum(z_l, z_w),
            "d3_blend": z_d3_blend,
            "pnp_sq_raw": sq,
            "pnp_sq_cal": asq * sq + bsq,
            "pnp_it_cal": ait * it + bit,
            "pnp_ippe_cal": aip * ip + bip,
            "pnp_frame_cal": afr * fr + bfr,
        }

    full_params = eval_flat_models(flat_caps)
    methods = ["inv2_len", "min_lw", "d3_blend", "pnp_sq_raw", "pnp_sq_cal", "pnp_it_cal", "pnp_ippe_cal", "pnp_frame_cal"]

    print("\n=== Q3A. FLAT DEPTH ACCURACY (LOCO & LODO per-capture RMSE, cm; 18 flat captures, 30-70 cm) ===")
    print(f"  inv2_len fit: a={full_params['inv2_len'][0]:.1f} px*cm, b={full_params['inv2_len'][1]:+.2f} cm")
    print(f"  pnp_sq affine: gain={full_params['pnp_sq_cal'][0]:.3f}, offset={full_params['pnp_sq_cal'][1]:+.2f} cm")
    print(f"  pnp_ippe affine: gain={full_params['pnp_ippe_cal'][0]:.3f}, offset={full_params['pnp_ippe_cal'][1]:+.2f} cm")
    print(f"  pnp_frame affine: gain={full_params['pnp_frame_cal'][0]:.3f}, offset={full_params['pnp_frame_cal'][1]:+.2f} cm")

    loco_errs = {m: [] for m in methods}
    lodo_errs = {m: [] for m in methods}
    flat_noise = {m: [] for m in methods}
    for i, c in enumerate(flat_caps):
        tr = [x for j, x in enumerate(flat_caps) if j != i]
        pr = predict_z(c["feats"], eval_flat_models(tr))
        for m in methods:
            arr = pr[m][np.isfinite(pr[m])]
            loco_errs[m].append(float(np.mean(arr)) - c["z_true"])
        pr_full = predict_z(c["feats"], full_params)
        for m in methods:
            arr = pr_full[m][np.isfinite(pr_full[m])]
            # frame-to-frame noise SD
            flat_noise[m].append(float(np.std(np.diff(arr)) / math.sqrt(2)))
    for d_out in sorted({c["z_true"] for c in flat_caps}):
        tr = [c for c in flat_caps if c["z_true"] != d_out]
        pm = eval_flat_models(tr)
        for c in flat_caps:
            if c["z_true"] == d_out:
                pr = predict_z(c["feats"], pm)
                for m in methods:
                    arr = pr[m][np.isfinite(pr[m])]
                    lodo_errs[m].append(float(np.mean(arr)) - c["z_true"])

    print(f"{'method':15s} | {'LOCO RMSE':>9s} | {'LODO RMSE':>9s} | {'ff-noise (cm)':>13s} | {'mean bias':>9s}")
    print("-" * 68)
    for m in methods:
        le = np.array(loco_errs[m])
        de = np.array(lodo_errs[m])
        print(f"{m:15s} | {np.sqrt(np.mean(le**2)):8.2f}  | {np.sqrt(np.mean(de**2)):8.2f}  | "
              f"{np.mean(flat_noise[m]):12.3f}  | {np.mean(le):+8.2f}")

    # Q3B: Tilt & Diagonal error at 50 cm (relative to 50 cm flat mean = 50.0 cm)
    print("\n=== Q3B. TILT & DIAGONAL DEPTH ERROR AT 50 CM (mean err cm; relative to 50 cm) ===")
    tilt_groups = [
        ("flat_50", lambda c: c["is_flat"] and c["z_true"] == 50.0),
        ("tilt_p0", lambda c: c["label"].startswith("tilt_p0")),
        ("tilt_p15", lambda c: c["label"].startswith("tilt_p15")),
        ("tilt_p30", lambda c: c["label"] == "tilt_p30_d50"),
        ("tilt_p45", lambda c: c["label"] == "tilt_p45_d50"),
        ("tilt_r0_horiz", lambda c: c["label"].startswith("tilt_r0")),
        ("tilt_r30_horiz", lambda c: c["label"].startswith("tilt_r30")),
        ("tilt_r40_horiz", lambda c: c["label"].startswith("tilt_r40")),
        ("tilt_r75_horiz", lambda c: c["label"].startswith("tilt_r75")),
        ("diag_p30_r+30", lambda c: c["label"] == "tilt_p30_r30_d50"),
        ("diag_p30_r-30", lambda c: c["label"] == "tilt_p30_r-30_d50"),
    ]
    show_m = ["inv2_len", "min_lw", "d3_blend", "pnp_sq_cal", "pnp_ippe_cal", "pnp_frame_cal"]
    hdr = f"{'pose':16s} | " + " | ".join(f"{m:>13s}" for m in show_m) + " |  roll  pitch  score"
    print(hdr)
    print("-" * len(hdr))
    tilt_summary = {}
    for gname, pred in tilt_groups:
        gcs = [c for c in captures if pred(c)]
        if not gcs:
            continue
        feats = [f for c in gcs for f in c["feats"]]
        pr = predict_z(feats, full_params)
        vals = {}
        row_s = f"{gname:16s} | "
        for m in show_m:
            arr = pr[m][np.isfinite(pr[m])]
            err = float(np.mean(arr) - 50.0)
            sd = float(np.std(arr))
            vals[m] = (round(err, 2), round(sd, 2))
            row_s += f"{err:+6.1f}({sd:4.1f}) | "
        r_m = float(np.mean([f["roll"] for f in feats]))
        p_m = float(np.mean([f["pitch"] for f in feats]))
        sc_m = float(np.mean([f["score"] for f in feats]))
        row_s += f"{r_m:+5.1f} {p_m:+6.1f}  {sc_m:.2f}"
        print(row_s)
        tilt_summary[gname] = vals

    # Q11: Depth shift during pinch
    print("\n=== Q11. DEPTH SHIFT DURING PINCH (cm, at 50 cm and 30/70 cm) ===")
    for d in (30, 50, 70):
        co = [c for c in captures if c["label"] == f"pinch_open_d{d}"]
        cc = [c for c in captures if c["label"] == f"pinch_closed_d{d}"]
        if not (co and cc):
            continue
        po = predict_z(co[0]["feats"], full_params)
        pc = predict_z(cc[0]["feats"], full_params)
        diffs = " | ".join(f"{m}:{float(np.nanmean(pc[m]) - np.nanmean(po[m])):+5.2f}" for m in show_m)
        print(f"  d={d}cm closed-open: {diffs}")
    for spd in ("slow", "med", "fast"):
        ct = [c for c in captures if c["label"] == f"pinch_trans_{spd}_d50"]
        if not ct:
            continue
        pt = predict_z(ct[0]["feats"], full_params)
        rngs = " | ".join(f"{m}:p95-p5={float(np.nanpercentile(pt[m],95)-np.nanpercentile(pt[m],5)):4.2f}" for m in show_m)
        print(f"  trans_{spd:4s}_d50:    {rngs}")

    # Lateral sweep depth stability
    print("\n=== Q3C. DEPTH STABILITY DURING LATERAL SWEEPS AT 50 CM (SD / p95-p5 cm) ===")
    for spd in ("slow", "med", "fast"):
        cl = [c for c in captures if c["label"] == f"move_lateral_d50_{spd}"]
        if not cl:
            continue
        pl = predict_z(cl[0]["feats"], full_params)
        s = " | ".join(f"{m}:{float(np.nanstd(pl[m])):4.2f}/{float(np.nanpercentile(pl[m],95)-np.nanpercentile(pl[m],5)):4.1f}" for m in show_m)
        print(f"  lateral_{spd:4s}: {s}")

    # Q10: Pinch metrics comparison
    print("\n=== Q10. PINCH METRICS (2D/len vs 2D/max(len,r*wid) vs 3D thumb-index mm) ===")
    def pinch_stats(feats):
        p_len = np.array([f["pinch_norm"] for f in feats])
        p_max = np.array([f["pinch_px"] / max(f["plen"], ratio_lw * f["pwid"], 1e-6) for f in feats])
        p_3d = np.array([f["pinch_3d_mm"] for f in feats])
        return p_len, p_max, p_3d

    pinch_groups = [
        "pinch_closed_d30", "pinch_closed_d50", "pinch_closed_d70",
        "pinch_partial_gap10_d50", "pinch_partial_gap20_d50", "pinch_partial_gap40_d50",
        "pinch_open_d30", "pinch_open_d50", "pinch_open_d70",
        "tilt_p45_d50", "tilt_r75_horiz_d50", "tilt_p30_r30_d50", "tilt_p30_r-30_d50",
    ]
    print(f"{'capture':25s} | {'2D/len (min/med/max)':>21s} | {'2D/max (min/med/max)':>21s} | {'3D mm (min/med/max)':>21s}")
    print("-" * 98)
    for lbl in pinch_groups:
        cs = [c for c in captures if c["label"] == lbl]
        if not cs:
            continue
        feats = [f for c in cs for f in c["feats"]]
        a, b, c3 = pinch_stats(feats)
        print(f"{lbl:25s} | {a.min():6.3f}/{np.median(a):6.3f}/{a.max():6.3f} | "
              f"{b.min():6.3f}/{np.median(b):6.3f}/{b.max():6.3f} | "
              f"{c3.min():6.1f}/{np.median(c3):6.1f}/{c3.max():6.1f}")

    # Check transitions for bounce/chatter under candidate hysteresis + debounce
    print("\n=== Q10B. TRANSITION CHATTER CHECK (3D mm vs 2D/max, debounce=1,2,3) ===")
    for lbl in ("pinch_trans_slow_d50", "pinch_trans_med_d50", "pinch_trans_fast_d50",
                "pinch_trans_med_d30", "pinch_trans_med_d70"):
        cs = [c for c in captures if c["label"] == lbl]
        if not cs:
            continue
        feats = cs[0]["feats"]
        p_len, p_max, p_3d = pinch_stats(feats)
        def count_edges(sig, lo, hi, deb):
            state = False
            cnt = 0
            streak = 0
            for v in sig:
                want = True if (not state and v < lo) else (False if (state and v > hi) else state)
                if want != state:
                    streak += 1
                    if streak >= deb:
                        state = want
                        cnt += 1
                        streak = 0
                else:
                    streak = 0
            return cnt
        e_2d = [count_edges(p_max, 0.30, 0.50, d) for d in (1, 2, 3)]
        e_3d = [count_edges(p_3d, 25.0, 40.0, d) for d in (1, 2, 3)]
        print(f"  {lbl:22s}: 2D/max(0.30/0.50) edges(d=1,2,3)={e_2d} | 3D_mm(25/40) edges(d=1,2,3)={e_3d} | min3d={p_3d.min():.1f} max3d={p_3d.max():.1f}")

    # Q12: Moving captures — dropouts, step response, One Euro lag & overshoot
    print("\n=== Q12. MOVING CAPTURES: CADENCE, DROPOUTS & ONE EURO FILTER SWEEP ===")
    move_caps = [c for c in captures if c["label"].startswith("move_")]
    for c in move_caps:
        ts = np.array([f["t"] for f in c["feats"]])
        fidx = np.array([f["frame_idx"] for f in c["feats"]])
        dts = np.diff(ts) * 1000.0
        gaps = np.diff(fidx) - 1
        print(f"  {c['label']:34s}: n={len(ts):3d}, fps={1000/np.median(dts):4.1f}, "
              f"dt p50/max={np.median(dts):4.1f}/{np.max(dts):5.1f} ms, dropped_frames={int(np.sum(gaps))} (max_gap={int(np.max(gaps))})")

    # Sweep One Euro on depth steps (using best depth method: compare pnp_sq_cal & d3_blend) and lateral sweeps
    print("\n  One Euro sweep on depth steps (cm, using pnp_sq_cal; lag at 50% crossing in ms, static SD at 50 cm flat):")
    flat50_feats = [f for c in flat_caps if c["z_true"] == 50.0 for f in c["feats"]]
    t_f50 = np.array([f["t"] for f in flat50_feats])
    z_f50_pnp = predict_z(flat50_feats, full_params)["pnp_sq_cal"]
    # compute per-capture static SD under each filter
    flat50_caps = [c for c in flat_caps if c["z_true"] == 50.0]
    step_caps = [c for c in move_caps if "depthstep" in c["label"]]

    for m_name in ("pnp_sq_cal", "d3_blend", "inv2_len"):
        print(f"  --- Depth signal: {m_name} ---")
        for fc in (0.5, 1.0, 1.5, 2.0):
            for beta in (0.0, 0.02, 0.05, 0.1):  # cm units!
                # static noise reduction
                sds = []
                for c in flat50_caps:
                    t = np.array([f["t"] for f in c["feats"]])
                    z = predict_z(c["feats"], full_params)[m_name]
                    zf = one_euro_1d(t, z, fc, beta)
                    sds.append(float(np.std(np.diff(zf)) / math.sqrt(2)))
                lags_slow, lags_fast, ovs_fast = [], [], []
                for c in step_caps:
                    t = np.array([f["t"] for f in c["feats"]])
                    z = predict_z(c["feats"], full_params)[m_name]
                    zf = one_euro_1d(t, z, fc, beta)
                    z0 = float(np.median(z[:25]))
                    z1 = float(np.median(z[-25:]))
                    mid = 0.5 * (z0 + z1)
                    up = z1 > z0
                    i_raw = int(np.argmax(z > mid) if up else np.argmax(z < mid))
                    i_flt = int(np.argmax(zf > mid) if up else np.argmax(zf < mid))
                    lag_ms = (t[i_flt] - t[i_raw]) * 1000.0
                    ov = float((np.max(zf) - z1) if up else (z1 - np.min(zf)))
                    if "slow" in c["label"]:
                        lags_slow.append(lag_ms)
                    else:
                        lags_fast.append(lag_ms)
                        ovs_fast.append(ov)
                print(f"    fc={fc:3.1f}Hz beta={beta:4.2f} (1/cm) | ff_noise={np.mean(sds):.3f}cm | "
                      f"lag_slow={np.mean(lags_slow):5.0f}ms | lag_fast={np.mean(lags_fast):5.0f}ms | fast_overshoot={np.mean(ovs_fast):+4.1f}cm")

    print("\n  One Euro sweep on lateral wrist_x_px (px units, flat50 ff-noise & lateral sweep lag):")
    lat_caps = [c for c in move_caps if "lateral" in c["label"]]
    for fc in (1.0, 2.0, 3.0):
        for beta in (0.0, 0.002, 0.005, 0.01):  # px units!
            sds = []
            for c in flat50_caps:
                t = np.array([f["t"] for f in c["feats"]])
                x = np.array([f["wrist_x"] for f in c["feats"]])
                xf = one_euro_1d(t, x, fc, beta)
                sds.append(float(np.std(np.diff(xf)) / math.sqrt(2)))
            lags = []
            for c in lat_caps:
                t = np.array([f["t"] for f in c["feats"]])
                x = np.array([f["wrist_x"] for f in c["feats"]])
                xf = one_euro_1d(t, x, fc, beta)
                # cross-correlation lag in frames
                xc = x - np.mean(x)
                xfc = xf - np.mean(xf)
                best_k = max(range(0, 12), key=lambda k: float(np.dot(xc[:len(xc)-k], xfc[k:])))
                lags.append(best_k * float(np.median(np.diff(t))) * 1000.0)
            print(f"    fc={fc:3.1f}Hz beta={beta:5.3f} (1/px) | ff_noise={np.mean(sds):.2f}px | sweep_lag={np.mean(lags):4.0f}ms (slow/med/fast={[round(v) for v in lags]})")


if __name__ == "__main__":
    sdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/media/hand_probe/session_20261211")
    main(sdir)
