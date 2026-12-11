"""T7 offline analysis 2: noise floor, jitter, pinch thresholds, filter settings.

Standalone (numpy + matplotlib). Reads docs/media/hand_probe/captures/*.csv via
probe_io. Writes experiments/t7_analysis/probe_stats_results.json and
docs/media/tests/t7_pinch_thresholds.png. Drives nothing, maps nothing.

Sections (keys in the JSON):
  algebra          Z_inv1 is an exact affine function of Z_inv2 (same signal s),
                   so in a relative mapping the two fits differ only by a gain.
  placement        spread of the 3 capture means at each distance (how well the
                   hand was re-placed at the tape mark): the ground-truth noise
                   floor that any depth model's hold-out error sits on.
  jitter           within-capture SD and frame-to-frame SD (/sqrt 2) of wrist px,
                   palm length px, and inv2:len depth; frame period stats.
  len3d_ref        tilt correction variant: in-plane world length divided by a
                   fixed flat reference length instead of the frame's own 3D
                   length (tests whether MediaPipe's 3D palm length is rigid).
  pinch            pinch_norm distribution per capture, candidate thresholds and
                   their margins.
  pinch_depth      depth estimate shift between pinch_open and pinch_closed.
  palm_angles_corrected  roll (corrected: stored + 180 deg, wrapped) and pitch
                   mean, SD and frame-to-frame SD per capture.
  one_euro         residual SD on the static captures after a One Euro filter
                   (Casiez et al. 2012 form, as bridge.RobotArm._smooth) for a
                   few parameter sets, with the signal in different units.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_io import ROOT, load_all  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "probe_stats_results.json"
OUT_PNG = ROOT / "docs" / "media" / "tests" / "t7_pinch_thresholds.png"

# inv2:len fit on all 15 distance captures (depth_holdout_results.json, fits_all).
A_LEN, B_LEN = None, None


def fit_inv2(s, z):
    A = np.stack([1.0 / s, np.ones_like(s)], axis=1)
    a, b = np.linalg.lstsq(A, z, rcond=None)[0]
    return float(a), float(b)


def fit_inv1(s, z):
    inv = 1.0 / s
    return float(z @ inv / (inv @ inv))


def one_euro(x, t, min_cutoff, beta, d_cutoff):
    """Vector One Euro filter, same update as bridge.RobotArm._smooth but with
    dt from the capture timestamps. x: (n, d)."""
    def alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    out = np.empty_like(x)
    out[0] = x[0]
    prev_raw = x[0].copy()
    dx_f = np.zeros(x.shape[1])
    for i in range(1, len(x)):
        dt = max(t[i] - t[i - 1], 1e-3)
        dx = (x[i] - prev_raw) / dt
        prev_raw = x[i].copy()
        a_d = alpha(d_cutoff, dt)
        dx_f = a_d * dx + (1 - a_d) * dx_f
        cutoff = min_cutoff + beta * float(np.linalg.norm(dx_f))
        a = alpha(cutoff, dt)
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def main() -> int:
    caps = load_all()
    dist = [c for c in caps if c["distance_cm"] is not None]
    other = {c["label"]: c for c in caps if c["distance_cm"] is None}
    res = {}

    s_all = np.concatenate([c["palm_len_px"] for c in dist])
    z_all = np.concatenate([np.full(c["n"], c["distance_cm"]) for c in dist])
    a, b = fit_inv2(s_all, z_all)
    k = fit_inv1(s_all, z_all)
    zf = lambda c: a / c["palm_len_px"] + b  # noqa: E731
    res["fit_inv2_len"] = {"a": a, "b": b}
    res["fit_inv1_len"] = {"k": k}

    # Algebra: Z1 = k/s, Z2 = a/s + b  =>  Z1 = (k/a) (Z2 - b).
    z1 = k / s_all
    z2 = a / s_all + b
    res["algebra"] = {"gain_k_over_a": k / a,
                      "max_abs_residual_cm": float(np.max(np.abs(z1 - (k / a) * (z2 - b))))}

    # Placement repeatability (ground-truth noise floor).
    pl = {}
    for d in sorted({c["distance_cm"] for c in dist}):
        means = [float(np.mean(zf(c))) for c in dist if c["distance_cm"] == d]
        lens = [float(np.mean(c["palm_len_px"])) for c in dist if c["distance_cm"] == d]
        pl[str(d)] = {"capture_mean_Z_cm": means, "range_cm": max(means) - min(means),
                      "sd_cm": float(np.std(means, ddof=1)), "palm_len_px": lens}
    pooled = math.sqrt(np.mean([v["sd_cm"] ** 2 for v in pl.values()]))
    res["placement"] = {"by_distance": pl, "pooled_sd_cm": pooled}

    # Jitter.
    jit = {}
    for c in caps:
        t = c["timestamp_s"]
        z = zf(c)
        def sd(x):
            return float(np.std(x, ddof=1))
        def dsd(x):
            return float(np.std(np.diff(x), ddof=1) / math.sqrt(2))
        dts = np.diff(t)
        # cm per px at the hand, from MediaPipe's own metric palm length (not a
        # measured hand size): world_len / palm_len_px.
        cm_per_px = float(np.median(100 * c["world_len_m"] / c["palm_len_px"]))
        jit[c["name"]] = {
            "label": c["label"], "n": c["n"],
            "fps_median": float(1.0 / np.median(dts)), "dt_max_ms": float(1000 * np.max(dts)),
            "wrist_x_sd_px": sd(c["wrist_x_px"]), "wrist_y_sd_px": sd(c["wrist_y_px"]),
            "wrist_x_diffsd_px": dsd(c["wrist_x_px"]), "wrist_y_diffsd_px": dsd(c["wrist_y_px"]),
            "palm_len_sd_px": sd(c["palm_len_px"]), "palm_len_diffsd_px": dsd(c["palm_len_px"]),
            "Z_sd_cm": sd(z), "Z_diffsd_cm": dsd(z),
            "cm_per_px_mediapipe_scale": cm_per_px,
            "pinch_sd": sd(c["pinch_norm"]),
        }
    res["jitter"] = jit

    # Palm angles, using the CORRECTED roll (stored + 180 deg, see probe_io).
    ang = {}
    for c in caps:
        r = np.radians(c["palm_roll_deg_corrected"])
        m = math.atan2(float(np.mean(np.sin(r))), float(np.mean(np.cos(r))))
        dev = np.degrees(np.angle(np.exp(1j * (r - m))))
        pt = c["palm_pitch_deg"]
        ang[c["name"]] = {
            "label": c["label"], "roll_corrected_mean_deg": math.degrees(m),
            "roll_sd_deg": float(np.std(dev, ddof=1)),
            "roll_diffsd_deg": float(np.std(np.diff(dev), ddof=1) / math.sqrt(2)),
            "pitch_mean_deg": float(np.mean(pt)), "pitch_sd_deg": float(np.std(pt, ddof=1)),
            "pitch_diffsd_deg": float(np.std(np.diff(pt), ddof=1) / math.sqrt(2)),
            "handedness_score_min": float(np.min(c["score"])),
        }
    res["palm_angles_corrected"] = ang

    # len3d with a fixed flat reference length.
    L0 = float(np.median(np.concatenate([c["world_len_m"] for c in dist])))
    lr = {"L0_world_len_cm": 100 * L0}
    s3 = np.concatenate([c["palm_len_px"] * c["world_len_m"] / c["world_inplane_m"] for c in dist])
    a3, b3 = fit_inv2(s3, z_all)
    sR = np.concatenate([c["palm_len_px"] * L0 / c["world_inplane_m"] for c in dist])
    aR, bR = fit_inv2(sR, z_all)
    for lab, c in other.items():
        lr[lab] = {
            "world_len_cm": float(100 * np.mean(c["world_len_m"])),
            "world_inplane_cm": float(100 * np.mean(c["world_inplane_m"])),
            "len2d_ratio_to_flat50": float(np.mean(c["palm_len_px"]) / np.mean(np.concatenate(
                [d_["palm_len_px"] for d_ in dist if d_["distance_cm"] == 50.0]))),
            "Z_len_inv2": float(np.mean(zf(c))),
            "Z_len3d_own_inv2": float(np.mean(a3 / (c["palm_len_px"] * c["world_len_m"] / c["world_inplane_m"]) + b3)),
            "Z_len3d_ref_inv2": float(np.mean(aR / (c["palm_len_px"] * L0 / c["world_inplane_m"]) + bR)),
        }
    res["len3d_ref"] = lr

    # Pinch.
    pin = {}
    for c in caps:
        p = c["pinch_norm"]
        pin[c["name"]] = {"label": c["label"], "mean": float(np.mean(p)), "sd": float(np.std(p, ddof=1)),
                          "min": float(np.min(p)), "max": float(np.max(p))}
    closed = other["pinch_closed"]["pinch_norm"]
    nonclosed_caps = [c for c in caps if c["label"] != "pinch_closed"]
    nonclosed = np.concatenate([c["pinch_norm"] for c in nonclosed_caps])
    relaxed = np.concatenate([c["pinch_norm"] for c in dist])
    cmu, csd = float(np.mean(closed)), float(np.std(closed, ddof=1))
    rmin = float(np.min(relaxed))
    nmin = float(np.min(nonclosed))
    cands = {}
    # Candidate (engage, release) pairs: close when pinch < t_close, open when > t_open.
    for t_close, t_open in [(0.25, 0.40), (0.30, 0.50), (0.35, 0.55), (0.40, 0.60), (0.50, 0.70)]:
        cands[f"{t_close:.2f}/{t_open:.2f}"] = {
            "close_margin_above_closed_max": t_close - float(np.max(closed)),
            "close_margin_in_closed_sd": (t_close - cmu) / csd,
            "open_margin_below_nonclosed_min": nmin - t_open,
            "open_margin_below_flatpalm_min": rmin - t_open,
            "band_width": t_open - t_close,
        }
    pin["_summary"] = {"closed_mean": cmu, "closed_sd": csd, "closed_max": float(np.max(closed)),
                       "flatpalm_min": rmin, "flatpalm_max": float(np.max(relaxed)),
                       "nonclosed_min": nmin,
                       "nonclosed_min_capture": min(nonclosed_caps, key=lambda c: np.min(c["pinch_norm"]))["label"],
                       "candidates": cands}
    res["pinch"] = pin

    # Depth shift caused by the pinch itself (separate captures; includes placement error).
    zo, zc = float(np.mean(zf(other["pinch_open"]))), float(np.mean(zf(other["pinch_closed"])))
    res["pinch_depth"] = {"Z_open_cm": zo, "Z_closed_cm": zc, "shift_cm": zc - zo,
                          "len_open_px": float(np.mean(other["pinch_open"]["palm_len_px"])),
                          "len_closed_px": float(np.mean(other["pinch_closed"]["palm_len_px"])),
                          "wid_open_px": float(np.mean(other["pinch_open"]["palm_wid_px"])),
                          "wid_closed_px": float(np.mean(other["pinch_closed"]["palm_wid_px"])),
                          "placement_pooled_sd_cm": pooled}

    # One Euro on static captures: residual SD of Z (cm) and wrist (px) as a
    # fraction of the raw SD. Static data only: no lag can be measured here.
    oe = {}
    sets = [("bridge_default_1.0_1.5", 1.0, 1.5, 1.0), ("mc0.5_b0", 0.5, 0.0, 1.0),
            ("mc1.0_b0", 1.0, 0.0, 1.0), ("mc2.0_b0", 2.0, 0.0, 1.0)]
    for name, mc, beta, dc in sets:
        rows = []
        for c in dist:
            t = c["timestamp_s"]
            # signal in metres (3-vector: wrist x, y from px via MediaPipe scale, Z)
            cpp = res["jitter"][c["name"]]["cm_per_px_mediapipe_scale"]
            sig_cm = np.stack([c["wrist_x_px"] * cpp, c["wrist_y_px"] * cpp, zf(c)], axis=1)
            for unit, scale in [("m", 0.01), ("cm", 1.0)]:
                x = sig_cm * scale
                f = one_euro(x, t, mc, beta, dc)
                # skip the first 10 frames (filter start-up)
                raw_sd = np.std(x[10:], axis=0, ddof=1)
                f_sd = np.std(f[10:], axis=0, ddof=1)
                rows.append((unit, raw_sd / scale, f_sd / scale))
        out = {}
        for unit in ("m", "cm"):
            r = [(rs, fs) for u, rs, fs in rows if u == unit]
            raw = np.array([x[0] for x in r])
            fil = np.array([x[1] for x in r])
            out[f"signal_in_{unit}"] = {
                "median_raw_sd_cm_xyz": np.median(raw, axis=0).tolist(),
                "median_filtered_sd_cm_xyz": np.median(fil, axis=0).tolist(),
                "median_ratio_xyz": np.median(fil / raw, axis=0).tolist()}
        oe[name] = out
    # Static EMA equivalent: alpha at fc for dt = 1/30 s, white-noise SD ratio sqrt(a/(2-a)).
    ema = {}
    for fc in (0.5, 1.0, 2.0, 4.0):
        tau = 1 / (2 * math.pi * fc)
        al = 1 / (1 + tau * 30)
        ema[str(fc)] = {"alpha_at_30Hz": al, "white_noise_sd_ratio": math.sqrt(al / (2 - al)),
                        "time_constant_s": tau}
    res["one_euro"] = oe
    res["ema_reference"] = ema

    OUT_JSON.write_text(json.dumps(res, indent=1))

    # Console summary.
    print("inv2:len a, b =", round(a, 1), round(b, 2), " inv1:len k =", round(k, 1))
    print("algebra:", res["algebra"])
    print("\nplacement (capture means of inv2:len Z, cm):")
    for d, v in pl.items():
        print(f"  {d}: {[round(x, 2) for x in v['capture_mean_Z_cm']]} range {v['range_cm']:.2f} sd {v['sd_cm']:.2f}")
    print(f"  pooled SD {pooled:.2f} cm")
    print("\njitter (per capture):")
    print("  name                                   fps  dtmax  wx_sd wy_sd wx_dsd wy_dsd len_sd len_dsd Z_sd Z_dsd cm/px")
    for nm, v in jit.items():
        print(f"  {nm:38s} {v['fps_median']:4.1f} {v['dt_max_ms']:5.0f} {v['wrist_x_sd_px']:5.2f} {v['wrist_y_sd_px']:5.2f} "
              f"{v['wrist_x_diffsd_px']:6.2f} {v['wrist_y_diffsd_px']:6.2f} {v['palm_len_sd_px']:6.2f} {v['palm_len_diffsd_px']:7.2f} "
              f"{v['Z_sd_cm']:4.2f} {v['Z_diffsd_cm']:5.2f} {v['cm_per_px_mediapipe_scale']:.3f}")
    print("\npalm angles (corrected roll = stored + 180, wrapped):")
    for nm, v in ang.items():
        print(f"  {v['label']:13s} roll {v['roll_corrected_mean_deg']:6.1f} sd {v['roll_sd_deg']:5.2f} dsd {v['roll_diffsd_deg']:5.2f}"
              f"  pitch {v['pitch_mean_deg']:5.1f} sd {v['pitch_sd_deg']:5.2f} dsd {v['pitch_diffsd_deg']:5.2f}  score_min {v['handedness_score_min']:.3f}")
    print("\nlen3d variants on non-distance captures (true 50 cm):")
    print(json.dumps(lr, indent=1))
    print("\npinch per capture:")
    for nm, v in pin.items():
        if nm != "_summary":
            print(f"  {v['label']:13s} mean {v['mean']:.3f} sd {v['sd']:.3f} min {v['min']:.3f} max {v['max']:.3f}")
    print(json.dumps(pin["_summary"], indent=1))
    print("\npinch depth shift:", json.dumps(res["pinch_depth"], indent=1))
    print("\nOne Euro on static distance captures:")
    print(json.dumps(oe, indent=1))
    print("EMA reference:", json.dumps(ema, indent=1))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 3.8))
        groups = [("pinch_closed", [other["pinch_closed"]]), ("flat palm, 15 distance captures", dist),
                  ("pinch_open", [other["pinch_open"]]), ("tilt_p30", [other["tilt_p30"]]),
                  ("tilt_r75", [other["tilt_r75"]])]
        for i, (lab, cs) in enumerate(groups):
            v = np.concatenate([c["pinch_norm"] for c in cs])
            ax.scatter(v, np.full(v.shape, i) + np.random.default_rng(0).uniform(-0.15, 0.15, v.shape),
                       s=6, alpha=0.6)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([g[0] for g in groups], fontsize=8)
        for t, ls in [(0.30, "--"), (0.50, ":")]:
            ax.axvline(t, color="k", ls=ls, lw=0.8)
        ax.set_xlabel("pinch_norm (thumb-tip to index-tip px / palm length px)")
        ax.set_title("Pinch signal per capture, 50 cm unless flat-palm; lines: example band 0.30/0.50")
        fig.tight_layout()
        fig.savefig(OUT_PNG, dpi=110)
        print("wrote", OUT_PNG)
    except Exception as exc:
        print("plot skipped:", exc)
    print("wrote", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
