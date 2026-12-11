"""T7 offline analysis 1: hold-out validation of single-camera depth models.

Standalone (numpy + matplotlib). Reads docs/media/hand_probe/captures/*.csv,
writes nothing outside experiments/t7_analysis/ and docs/media/tests/.

Models (Z in cm, s = a 2D size in px):
  inv1      Z = k / s                      (the probe tool's model)
  inv2      Z = a / s + b                  (offset in depth)
  inv2px    Z = a / (s - c)                (offset in pixels: s = a/Z + c)
Size signals s:
  len       palm_len_px (wrist -> middle MCP, 2D)
  wid       palm_wid_px (index MCP -> pinky MCP, 2D)
  gm        sqrt(len * wid)
  len3d     palm_len_px / foreshorten_len, where foreshorten_len is the
            in-image-plane fraction of MediaPipe's 3D world wrist->mid-MCP vector
            (a tilt correction from the hand-local 3D shape; length only,
            because the CSVs do not log the index/pinky world landmarks)

Validation:
  LOCO  leave-one-capture-out over the 15 distance captures (3 per distance)
  LODO  leave-one-distance-out (5 folds; the 30 and 75 cm folds extrapolate)
Errors are reported per frame and per capture mean (frames within a capture are
strongly correlated, so the per-capture numbers are the honest sample size, 15).
Then every model fitted on ALL 15 distance captures is applied to the tilt
captures (true distance 50 cm).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_io import ROOT, load_all  # noqa: E402

OUT_JSON = Path(__file__).resolve().parent / "depth_holdout_results.json"
OUT_PNG = ROOT / "docs" / "media" / "tests" / "t7_depth_holdout.png"


def signal(cap: dict, name: str) -> np.ndarray:
    if name == "len":
        return cap["palm_len_px"]
    if name == "wid":
        return cap["palm_wid_px"]
    if name == "gm":
        return np.sqrt(cap["palm_len_px"] * cap["palm_wid_px"])
    if name == "len3d":
        return cap["palm_len_px"] / cap["foreshorten_len"]
    raise ValueError(name)


def fit(model: str, s: np.ndarray, z: np.ndarray) -> tuple:
    inv = 1.0 / s
    if model == "inv1":
        return (float(z @ inv / (inv @ inv)),)
    if model == "inv2":
        A = np.stack([inv, np.ones_like(inv)], axis=1)
        a, b = np.linalg.lstsq(A, z, rcond=None)[0]
        return (float(a), float(b))
    if model == "inv2px":
        # s = a / z + c is linear in (a, c); fit in px space, predict z = a/(s-c).
        A = np.stack([1.0 / z, np.ones_like(z)], axis=1)
        a, c = np.linalg.lstsq(A, s, rcond=None)[0]
        return (float(a), float(c))
    raise ValueError(model)


def predict(model: str, p: tuple, s: np.ndarray) -> np.ndarray:
    if model == "inv1":
        return p[0] / s
    if model == "inv2":
        return p[0] / s + p[1]
    if model == "inv2px":
        return p[0] / (s - p[1])
    raise ValueError(model)


def rmse(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2)))


def main() -> int:
    caps = load_all()
    dist = [c for c in caps if c["distance_cm"] is not None]
    other = [c for c in caps if c["distance_cm"] is None]
    print(f"distance captures: {len(dist)}, other: {[c['label'] for c in other]}")
    models = ["inv1", "inv2", "inv2px"]
    signals = ["len", "wid", "gm", "len3d"]
    results = {"in_sample": {}, "loco": {}, "lodo": {}, "tilt": {}, "fits_all": {},
               "gain": {}}

    for sig in signals:
        for mod in models:
            key = f"{mod}:{sig}"
            s_all = np.concatenate([signal(c, sig) for c in dist])
            z_all = np.concatenate([np.full(c["n"], c["distance_cm"]) for c in dist])
            p_all = fit(mod, s_all, z_all)
            results["fits_all"][key] = p_all
            e_in = predict(mod, p_all, s_all) - z_all
            results["in_sample"][key] = {"rmse_frame": rmse(e_in),
                                         "mae_frame": float(np.mean(np.abs(e_in)))}
            # Local depth gain dZ_est/dZ_true, from a straight line through the
            # per-capture means (what a relative mapping feels: motion scale).
            zt = np.array([c["distance_cm"] for c in dist])
            ze = np.array([np.mean(predict(mod, p_all, signal(c, sig))) for c in dist])
            results["gain"][key] = float(np.polyfit(zt, ze, 1)[0])

            # LOCO
            ef, ec = [], []
            per_dist = {}
            for i, held in enumerate(dist):
                train = [c for j, c in enumerate(dist) if j != i]
                s_tr = np.concatenate([signal(c, sig) for c in train])
                z_tr = np.concatenate([np.full(c["n"], c["distance_cm"]) for c in train])
                p = fit(mod, s_tr, z_tr)
                e = predict(mod, p, signal(held, sig)) - held["distance_cm"]
                ef.append(e)
                ec.append(float(np.mean(e)))
                per_dist.setdefault(held["distance_cm"], []).append(float(np.mean(e)))
            ef = np.concatenate(ef)
            results["loco"][key] = {
                "rmse_frame": rmse(ef), "rmse_capture": rmse(ec),
                "max_abs_capture": float(np.max(np.abs(ec))),
                "bias_by_distance": {str(k): float(np.mean(v)) for k, v in sorted(per_dist.items())},
            }
            # LODO
            ef, ec, byd = [], [], {}
            for d in sorted({c["distance_cm"] for c in dist}):
                train = [c for c in dist if c["distance_cm"] != d]
                test = [c for c in dist if c["distance_cm"] == d]
                s_tr = np.concatenate([signal(c, sig) for c in train])
                z_tr = np.concatenate([np.full(c["n"], c["distance_cm"]) for c in train])
                p = fit(mod, s_tr, z_tr)
                for c in test:
                    e = predict(mod, p, signal(c, sig)) - d
                    ef.append(e)
                    ec.append(float(np.mean(e)))
                byd[str(d)] = float(np.mean([np.mean(predict(mod, p, signal(c, sig))) - d for c in test]))
            ef = np.concatenate(ef)
            results["lodo"][key] = {"rmse_frame": rmse(ef), "rmse_capture": rmse(ec),
                                    "bias_by_held_distance": byd}
            # Tilt captures (truth 50 cm), model fitted on all distance captures.
            for c in other:
                if not c["label"].startswith("tilt") and not c["label"].startswith("pinch"):
                    continue
                z = predict(mod, p_all, signal(c, sig))
                results["tilt"].setdefault(c["label"], {})[key] = {
                    "z_mean": float(np.mean(z)), "z_sd": float(np.std(z, ddof=1)),
                    "err_mean": float(np.mean(z) - 50.0)}

    # Combined estimator: Z = min(Z_len, Z_wid), each from its own inv2 fit.
    # Foreshortening only shrinks a projected length, i.e. only inflates its Z,
    # so the smaller estimate is the less foreshortened one (an assumption that
    # the pinch_closed capture shows can fail when hand shape changes width).
    def zmin(train, cap):
        out = []
        for sig in ("len", "wid"):
            s_tr = np.concatenate([signal(c, sig) for c in train])
            z_tr = np.concatenate([np.full(c["n"], c["distance_cm"]) for c in train])
            out.append(predict("inv2", fit("inv2", s_tr, z_tr), signal(cap, sig)))
        return np.minimum(out[0], out[1])
    ef, ec = [], []
    for i, held in enumerate(dist):
        e = zmin([c for j, c in enumerate(dist) if j != i], held) - held["distance_cm"]
        ef.append(e); ec.append(float(np.mean(e)))
    ef2, ec2, byd2 = [], [], {}
    for d in sorted({c["distance_cm"] for c in dist}):
        tr = [c for c in dist if c["distance_cm"] != d]
        es = [zmin(tr, c) - d for c in dist if c["distance_cm"] == d]
        ef2 += es; ec2 += [float(np.mean(e)) for e in es]
        byd2[str(d)] = float(np.mean([np.mean(e) for e in es]))
    results["minZ_len_wid"] = {
        "loco_rmse_frame": rmse(np.concatenate(ef)), "loco_rmse_capture": rmse(ec),
        "lodo_rmse_capture": rmse(ec2), "lodo_bias_by_held_distance": byd2,
        "other": {c["label"]: float(np.mean(zmin(dist, c)) - 50.0) for c in other}}
    print("\nminZ(len,wid) inv2:", json.dumps(results["minZ_len_wid"], indent=1))

    # Descriptive numbers for the tilt discussion.
    desc = {}
    flat50 = [c for c in dist if c["distance_cm"] == 50.0]
    for c in flat50 + other:
        roll = c["palm_roll_deg"]          # stored (pre-fix) values
        roll_c = c["palm_roll_deg_corrected"]  # stored + 180, wrapped (probe_io)
        desc[c["name"]] = {
            "label": c["label"], "n": c["n"],
            "len_px": float(np.mean(c["palm_len_px"])), "wid_px": float(np.mean(c["palm_wid_px"])),
            "len_over_wid": float(np.mean(c["palm_len_px"] / c["palm_wid_px"])),
            "pitch_deg": float(np.mean(c["palm_pitch_deg"])),
            "roll_deg_raw_circmean": float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(roll))),
                                                                  np.mean(np.cos(np.radians(roll)))))),
            "roll_deg_corrected_circmean": float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(roll_c))),
                                                                        np.mean(np.cos(np.radians(roll_c)))))),
            "foreshorten_len": float(np.mean(c["foreshorten_len"])),
            "world_len_cm": float(100 * np.mean(c["world_len_m"])),
            "pinch_norm": float(np.mean(c["pinch_norm"])),
        }
    results["descriptive_50cm"] = desc
    # World-landmark palm length across distances (is MediaPipe's metric scale
    # stable, i.e. usable as a fixed L_real?).
    results["world_len_cm_by_capture"] = {
        c["name"]: [c["distance_cm"], float(100 * np.mean(c["world_len_m"])),
                    float(100 * np.std(c["world_len_m"], ddof=1))] for c in dist}

    OUT_JSON.write_text(json.dumps(results, indent=1))

    # Console summary.
    print("\nmodel:signal     in-sample  LOCO(frame) LOCO(capture) LODO(capture)  gain")
    for key in results["loco"]:
        print(f"{key:14s} {results['in_sample'][key]['rmse_frame']:8.2f} "
              f"{results['loco'][key]['rmse_frame']:10.2f} {results['loco'][key]['rmse_capture']:12.2f} "
              f"{results['lodo'][key]['rmse_capture']:12.2f} {results['gain'][key]:7.3f}")
    print("\nLODO bias by held-out distance (cm):")
    for key in results["lodo"]:
        print(f"  {key:14s}", {k: round(v, 2) for k, v in results["lodo"][key]["bias_by_held_distance"].items()})
    print("\nLOCO mean error by distance (cm):")
    for key in results["loco"]:
        print(f"  {key:14s}", {k: round(v, 2) for k, v in results["loco"][key]["bias_by_distance"].items()})
    print("\nfits on all 15 captures:")
    for k, v in results["fits_all"].items():
        print(f"  {k:14s}", [round(x, 3) for x in v])
    print("\nTilt / pinch captures at 50 cm, Z estimate mean (sd) cm:")
    for lab, d in results["tilt"].items():
        print(" ", lab)
        for key, v in d.items():
            print(f"     {key:14s} {v['z_mean']:7.1f} ({v['z_sd']:.2f})  err {v['err_mean']:+.1f}")
    print("\nDescriptive (50 cm):")
    for k, v in desc.items():
        print(" ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    print("\nWorld-landmark palm length (cm) per distance capture [dist, mean, sd]:")
    for k, v in results["world_len_cm_by_capture"].items():
        print(f"  {k}: {v[0]:.0f} {v[1]:.2f} {v[2]:.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        zt = sorted({c["distance_cm"] for c in dist})
        for key, mk in [("inv1:len", "o-"), ("inv2:len", "s-"), ("inv2px:len", "^-"), ("inv1:wid", "d--"), ("inv2:gm", "v--")]:
            byd = results["lodo"][key]["bias_by_held_distance"]
            axes[0].plot(zt, [byd[str(d)] for d in zt], mk, label=key)
        axes[0].axhline(0, color="k", lw=0.8)
        axes[0].set_xlabel("held-out distance (cm)")
        axes[0].set_ylabel("mean depth error when that distance is held out (cm)")
        axes[0].set_title("Leave-one-distance-out")
        axes[0].legend(fontsize=8)
        labs = [l for l in results["tilt"] if l.startswith("tilt")]
        keys = ["inv2:len", "inv2:wid", "inv2:gm", "inv2:len3d"]
        x = np.arange(len(labs))
        for i, key in enumerate(keys):
            axes[1].bar(x + 0.2 * i - 0.3, [results["tilt"][l][key]["err_mean"] for l in labs], 0.2, label=key)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labs)
        axes[1].axhline(0, color="k", lw=0.8)
        axes[1].set_ylabel("depth error at true 50 cm (cm)")
        axes[1].set_title("Tilt captures, 2-param fits on all flat captures")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT_PNG, dpi=110)
        print(f"\nwrote {OUT_PNG}")
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
