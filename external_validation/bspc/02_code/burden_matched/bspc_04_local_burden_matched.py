# -*- coding: utf-8 -*-
"""
bspc_04_local_burden_matched.py | Topic 1 (1015_v1) | BJAN v10.

Internal (VitalDB) counterpart of the MOVER host ADDENDUM 3 burden-matched analysis.
The host addendum could only be run on the governed MOVER environment; the identical
method is applied here to the frozen VitalDB held-out split, because the internal
per-window data and frozen model bundles are local.

WHY
---
At a given NOMINAL alarm budget the two models realise DIFFERENT alarm rates on the
held-out set (internal H=5, nominal 0.5/h: XGBoost 0.418 extra alarms/h vs MAP-only
0.221/h). Comparing detection at a shared nominal target is therefore not a
burden-matched comparison, and Fig 1C currently places the internal series on nominal
budgets while the external series is burden-matched. This script produces the internal
series on a common realised-burden grid so the two cohorts are read on one axis.

WHAT IT DOES (no retraining, no edit to any frozen file)
--------------------------------------------------------
  1. DENSE THRESHOLD SWEEP on the frozen VitalDB test split using existing frozen
     per-window scores.
  2. MONOTONICITY DIAGNOSTIC per model (10-min silencing can cause small real
     non-monotonicity; quantify, do not hide).
  3. DETECTION-vs-REALISED-ALARM-RATE operating curve, one point per swept threshold.
  4. BURDEN-MATCHED comparison: interpolate each model's detection at a common grid of
     realised extra-alarm rates, with a patient-clustered PAIRED bootstrap (2,000,
     seed 42) that re-traces every model's curve on each resample.

All alarm logic is the frozen EV.prepare_cases / EV._sim_prepared path, so every number
is produced by the same code as the published internal and external tables.

Outputs -> external_validation/bspc/03_local_results/tables/
    table_operating_curve_vitaldb.csv
    table_monotonicity_vitaldb.csv
    table_burden_matched_vitaldb.csv
    bootstrap_burden_matched_vitaldb.csv
    RUN_META_burden_matched_vitaldb.json

--- EDITOR COPY: path-redacted 2026-11-23 ---
The historical Anaconda environment shebang replaced with
RAW_ROOTS absolute host paths replaced with generic placeholders.
Scientific logic (N_THR=80, _interp_detection / np.interp, per-resample curve
retracing) is unchanged from the recovered historical script.
Original (unredacted) is retained only in work/notes/author_internal_unredacted/.
Original SHA256: e9387f43ed77969603995404030e117faa9f9756576dced99ac7d85e40a2f8d9
Recovered from: 1015_v1/bspc/02_code/ (historical analysis tree on this server).
This is the actual historical script, not a new analysis.
"""
import sys, json, argparse, logging, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from common.events import TaskSpec
from common.windows import build_dataset
from common import predictors as P
from common import alarm_eval as AE
import bspc_evallib as EV

# RAW_ROOTS: host-specific paths to read-only raw data roots.
# These paths are environment-specific and are not included in this package.
# Replace with actual local paths before running.
RAW_ROOTS = [
    Path("path/to/VITALDB_PHYSIONET_ROOT"),   # VitalDB raw data (read-only)
    Path("path/to/INSPIRE_PHYSIONET_ROOT"),    # INSPIRE raw data (read-only)
    Path("path/to/MIMICIV_PHYSIONET_ROOT"),    # MIMIC-IV raw data (read-only)
]
DATA = REPO / "data"
MODELS_BSPC = REPO / "external_validation" / "bspc" / "models_bspc"
OUT = REPO / "external_validation" / "bspc" / "03_local_results" / "tables"
LOGDIR = REPO / "external_validation" / "bspc" / "03_local_results" / "logs"
NAMES = ["map_only", "trend_lr", "xgboost", "sequence"]
MATCH_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
MATCH_PRIMARY = 1.5
N_THR = 80
SEED = EV.SEED


def safe_path(p):
    rp = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not rp.startswith(str(root.resolve())), f"FATAL raw path: {root}"
    return Path(p)


def load_minutes():
    minutes = pd.read_parquet(DATA / "vitaldb_minutes_1015v1.parquet")
    split = pd.read_csv(DATA / "vitaldb_split_1015v1.csv", dtype={"case_id": str})
    minutes["case_id"] = minutes["case_id"].astype(str)
    minutes["split"] = minutes["case_id"].map(dict(zip(split.case_id, split.split)))
    return minutes


def predict_family(model_dir, ds, names=NAMES):
    return {nm: np.asarray(P.predict(model_dir, nm, P.load_bundle(model_dir, nm), ds), float)
            for nm in names}


def _per_case_curve(packs, thresholds, silence=EV.SILENCE_PRIMARY,
                    match_window=EV.MATCH_WINDOW):
    case_order = list(packs.keys())
    nC, nT = len(case_order), len(thresholds)
    extra = np.zeros((nT, nC), dtype=np.int64)
    det = np.zeros((nT, nC), dtype=np.int64)
    dp = np.zeros(nC, dtype=np.int64)
    nd = np.zeros(nC, dtype=np.int64)
    for ci, cid in enumerate(case_order):
        pack = packs[cid]
        for ti, thr in enumerate(thresholds):
            r = EV._sim_prepared(pack, float(thr), silence, match_window)
            if r is None:
                continue
            extra[ti, ci] = r["n_extra_alarms"]
            det[ti, ci] = r["n_events_detected"]
            if ti == 0:
                dp[ci] = r["n_decision_points"]
                nd[ci] = r["n_events_detectable"]
    return {"case_order": case_order, "extra": extra, "det": det, "dp": dp, "nd": nd}


def _curve_points(mat, weights=None):
    w = np.ones(mat["extra"].shape[1]) if weights is None else weights
    extra_tot = mat["extra"] @ w
    det_tot = mat["det"] @ w
    dp_tot = float(mat["dp"] @ w)
    nd_tot = float(mat["nd"] @ w)
    hours = dp_tot / 60.0 if dp_tot else np.nan
    extra_rate = extra_tot / hours if hours else np.full_like(extra_tot, np.nan, float)
    detection = det_tot / nd_tot if nd_tot else np.full_like(det_tot, np.nan, float)
    return np.asarray(extra_rate, float), np.asarray(detection, float)


def _interp_detection(extra_rate, detection, targets):
    good = np.isfinite(extra_rate) & np.isfinite(detection)
    x, y = extra_rate[good], detection[good]
    if len(x) < 2:
        return np.full(len(targets), np.nan)
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]
    xs, ys = [], []
    i = 0
    while i < len(x):
        j = i
        m = y[i]
        while j + 1 < len(x) and x[j + 1] == x[i]:
            j += 1
            m = max(m, y[j])
        xs.append(x[i]); ys.append(m); i = j + 1
    return np.interp(targets, np.asarray(xs), np.asarray(ys), left=np.nan, right=np.nan)


def run_horizon(minutes, H, n_boot, n_thr):
    spec = TaskSpec(horizon=H)
    mdir = MODELS_BSPC / f"H{H}"
    ds_test = build_dataset(minutes[minutes.split == "test"], spec)
    pt = predict_family(mdir, ds_test)
    pt["map_rule"] = AE.map_rule_scores(ds_test)

    curve_rows, mats = [], {}
    for nm in NAMES:
        sc = np.asarray(pt[nm], float)
        thresholds = np.unique(np.quantile(sc, np.linspace(0.0, 1.0, n_thr)))
        packs = EV.prepare_cases(ds_test, sc)
        mat = _per_case_curve(packs, thresholds)
        mat["thresholds"] = thresholds
        mats[nm] = mat
        ex, de = _curve_points(mat)
        ne_tot = int(sum(len(p[2]) for p in packs.values()))
        for ti, thr in enumerate(thresholds):
            extra_tot = int(mat["extra"][ti].sum())
            det_tot = int(mat["det"][ti].sum())
            curve_rows.append({
                "center": "VitalDB", "horizon": H, "model": nm,
                "threshold": round(float(thr), 6),
                "n_decision_points": int(mat["dp"].sum()),
                "n_extra_alarms": extra_tot,
                "n_events_detectable": int(mat["nd"].sum()),
                "n_events_detected": det_tot,
                "n_events": ne_tot,
                "extra_alarms_per_hour": round(float(ex[ti]), 6),
                "detection_rate_detectable": round(float(de[ti]), 6),
                "coverage_all_events": round(det_tot / ne_tot, 6) if ne_tot else np.nan,
                "analysis": "operating_curve_descriptive",
            })

    mono_rows = []
    for nm in NAMES:
        ex, de = _curve_points(mats[nm])
        good = np.isfinite(ex) & np.isfinite(de)
        x, y = ex[good], de[good]
        y = y[np.argsort(x, kind="mergesort")]
        d = np.diff(y)
        viol = d[d < 0]
        mono_rows.append({
            "center": "VitalDB", "horizon": H, "model": nm, "n_points": int(len(y)),
            "n_decrease_steps": int((d < 0).sum()),
            "max_decrease": round(float(-viol.min()), 6) if len(viol) else 0.0,
            "total_decrease": round(float(-viol.sum()), 6) if len(viol) else 0.0,
            "net_change_min_to_max_rate": round(float(y[-1] - y[0]), 6) if len(y) else np.nan,
            "note": "detection vs rising realised alarm rate; small decreases reflect "
                    "10-min silencing, not a coding error",
        })

    ref_order = mats["map_only"]["case_order"]
    for nm in NAMES:
        assert mats[nm]["case_order"] == ref_order, f"case order mismatch for {nm}"
    cids = np.asarray(ds_test["case_id"], dtype=object)
    pids = np.asarray(ds_test["patient_group_id"], dtype=object)
    idx_of = {c: i for i, c in enumerate(ref_order)}
    pat_cases = {}
    for cid in ref_order:
        for p in np.unique(pids[cids == cid]):
            pat_cases.setdefault(p, []).append(idx_of[cid])
    uniq_pat = list(pat_cases.keys())
    pat_cases = {p: np.asarray(v, np.int64) for p, v in pat_cases.items()}
    rng = np.random.default_rng(SEED)

    targets = np.asarray(MATCH_GRID, float)
    point_det = {nm: _interp_detection(*_curve_points(mats[nm]), targets) for nm in NAMES}

    boot_diff = {nm: {t: [] for t in MATCH_GRID} for nm in NAMES if nm != "map_only"}
    boot_det = {nm: {t: [] for t in MATCH_GRID} for nm in NAMES}
    for b in range(n_boot):
        drawn = rng.choice(len(uniq_pat), size=len(uniq_pat), replace=True)
        cases = np.concatenate([pat_cases[uniq_pat[d]] for d in drawn])
        w = np.bincount(cases, minlength=len(ref_order)).astype(float)
        det_b = {nm: _interp_detection(*_curve_points(mats[nm], w), targets) for nm in NAMES}
        for nm in NAMES:
            for ti, t in enumerate(MATCH_GRID):
                if np.isfinite(det_b[nm][ti]):
                    boot_det[nm][t].append(det_b[nm][ti])
            if nm == "map_only":
                continue
            for ti, t in enumerate(MATCH_GRID):
                a, c = det_b[nm][ti], det_b["map_only"][ti]
                if np.isfinite(a) and np.isfinite(c):
                    boot_diff[nm][t].append(a - c)

    bm_rows = []
    for nm in NAMES:
        for ti, t in enumerate(MATCH_GRID):
            vals = np.asarray(boot_det[nm][t], float)
            bm_rows.append({
                "center": "VitalDB", "horizon": H, "model": nm,
                "matched_extra_alarms_per_hour": float(t),
                "detection_rate_detectable": round(float(point_det[nm][ti]), 6)
                if np.isfinite(point_det[nm][ti]) else np.nan,
                "det_lo": round(float(np.percentile(vals, 2.5)), 6) if len(vals) else np.nan,
                "det_hi": round(float(np.percentile(vals, 97.5)), 6) if len(vals) else np.nan,
                "n_boot_valid": int(len(vals)),
                "primary_matched_burden": bool(t == MATCH_PRIMARY),
            })

    bd_rows = []
    for nm in boot_diff:
        for ti, t in enumerate(MATCH_GRID):
            vals = np.asarray(boot_diff[nm][t], float)
            pa, pc = point_det[nm][ti], point_det["map_only"][ti]
            diff = (pa - pc) if (np.isfinite(pa) and np.isfinite(pc)) else np.nan
            bd_rows.append({
                "center": "VitalDB", "horizon": H, "contrast": f"{nm} - map_only",
                "metric": "detection_rate_detectable",
                "matched_extra_alarms_per_hour": float(t),
                "difference": round(float(diff), 6) if np.isfinite(diff) else np.nan,
                "median": round(float(np.median(vals)), 6) if len(vals) else np.nan,
                "lo": round(float(np.percentile(vals, 2.5)), 6) if len(vals) else np.nan,
                "hi": round(float(np.percentile(vals, 97.5)), 6) if len(vals) else np.nan,
                "n_boot": int(len(vals)),
                "primary": bool(nm == "xgboost" and t == MATCH_PRIMARY),
            })
    return curve_rows, mono_rows, bm_rows, bd_rows, len(uniq_pat), len(ref_order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 15])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_thr", type=int, default=N_THR)
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    LOGDIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(
                            LOGDIR / f"{ts}_burden_matched_vitaldb.log"),
                            logging.StreamHandler()])
    logging.info("BSPC LOCAL burden-matched analysis starting (BJAN v10)")
    logging.info(f"n_boot={args.n_boot} seed={SEED} n_thr={args.n_thr} "
                 f"match_grid={MATCH_GRID} match_primary={MATCH_PRIMARY}")

    minutes = load_minutes()
    curve, mono, bm, bd = [], [], [], []
    meta_h = {}
    for H in args.horizons:
        t0 = time.time()
        logging.info(f"=== H={H} ===")
        c, m, b, d, n_pat, n_case = run_horizon(minutes, H, args.n_boot, args.n_thr)
        curve += c; mono += m; bm += b; bd += d
        meta_h[str(H)] = {"n_patients": n_pat, "n_cases": n_case,
                          "n_curve_points": len(c)}
        logging.info(f"  H={H} done in {time.time() - t0:.0f}s "
                     f"(patients={n_pat}, cases={n_case})")

    safe_path(OUT)
    pd.DataFrame(curve).to_csv(OUT / "table_operating_curve_vitaldb.csv", index=False)
    pd.DataFrame(mono).to_csv(OUT / "table_monotonicity_vitaldb.csv", index=False)
    pd.DataFrame(bm).to_csv(OUT / "table_burden_matched_vitaldb.csv", index=False)
    pd.DataFrame(bd).to_csv(OUT / "bootstrap_burden_matched_vitaldb.csv", index=False)

    meta = {"finished": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            "center": "VitalDB", "analysis": "local_burden_matched_operating_curve",
            "n_boot": args.n_boot, "seed": SEED, "n_thr": args.n_thr,
            "match_grid": list(MATCH_GRID), "match_primary": MATCH_PRIMARY,
            "horizons": meta_h,
            "frozen_files_unchanged": ["bspc_evallib.py", "src/common", "model bundles"],
            "note": "Local counterpart of the MOVER host ADDENDUM 3. Operating curve is "
                    "DESCRIPTIVE (traced on the frozen held-out test split); it supplements "
                    "and does not replace the prespecified val-selected primary operating "
                    "point in bspc_03_local_eval.py."}
    with open(OUT / "RUN_META_burden_matched_vitaldb.json", "w") as f:
        json.dump(meta, f, indent=2)
    logging.info("burden-matched tables written to " + str(OUT))


if __name__ == "__main__":
    main()
