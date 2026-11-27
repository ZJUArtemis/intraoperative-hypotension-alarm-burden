# -*- coding: utf-8 -*-
"""Air-only primary H5 re-export and comparison (16 November 2026).

Uses existing MOVER datasets pickle and, if present, cached predictions.
No training, no raw-waveform reread. Individual predictions/windows stay on Air.
Writes only aggregate CSVs, comparison tables, logs and hashes.

Completion footer (required):
  AIR_H5_REEXPORT_STATUS=OK
  AIR_H5_REEXPORT_STATUS=PARTIAL_<reason>
  AIR_H5_REEXPORT_STATUS=BLOCKED_<reason>

Environment (typical):
  BJAN_CODE_PACKAGE   isol or v3 code package (must contain bspc_host_run_v3.py, evallib, src)
  BJAN_HIST_HOST_PACKAGE  October host package root on Air
  BJAN_AIR_CACHE      prediction/window cache directory
  BJAN_DATASETS_PKL   mover_datasets.pkl
  BJAN_VERIFY_OUT     aggregate output directory (no patient rows)

--- EDITOR COPY: path-redacted 2026-11-23 ---
No host-specific absolute paths were present in this script; it uses
environment variables throughout. Shebang was already #!python3.
A redaction header has been added to identify this as the recovered historical
script. Scientific logic is unchanged from the recovered original.
Original (unredacted) is retained only in work/notes/author_internal_unredacted/.
Original SHA256: d5f0cf0bb1f6cef3e18d2700a52cd580e66a6d9886eb55ce03a61b88d48e6dec
Recovered from: _BJAN_D_26_01127_air_verify_20261116/scripts/ (Air-verify isol on this server).
This is the actual 2026-11-16 Air H5 re-export script, not a new analysis.
"""
from __future__ import annotations

import argparse, hashlib, json, logging, os, pickle, subprocess, sys, traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[2]
ISOL = HERE.parent


def log(msg):
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S %z')} {msg}"
    print(line, flush=True)
    logging.info(msg)


def sha256_file(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_paths(args):
    pkg = Path(args.code_package).resolve()
    sys.path.insert(0, str(pkg / "src"))
    host_driver = pkg / "external_validation" / "bspc" / "04_host_package"
    if not host_driver.is_dir():
        host_driver = pkg / "bspc" / "04_host_package"
    sys.path.insert(0, str(host_driver))
    adapter = pkg / "external_validation" / "air_local_adapter_v3_20261116"
    if not adapter.is_dir():
        adapter = ISOL / "air_adapter_v3_20261116"
    sys.path.insert(0, str(adapter))
    # also allow historical host package src if v3 package not fully present
    hist = Path(args.hist_package).resolve() if args.hist_package else None
    if hist:
        sys.path.insert(0, str(hist / "src"))
        sys.path.insert(0, str(hist))
        sys.path.insert(0, str(hist / "bspc" / "04_host_package") if (hist / "bspc" / "04_host_package").exists() else str(hist))
    return pkg, hist


def load_driver():
    # Prefer v3 driver / evallib / recal_export
    import bspc_evallib as EV
    try:
        from common.recal_export import recal_export_fields, historical_export_fields
    except ImportError:
        # local fallback identical to v3 helper
        def recal_export_fields(strategy, a_r1, a2, b2, digits=4):
            if strategy == "Z":
                return {"recal_a": float("nan"), "recal_b": float("nan")}
            if strategy == "R1":
                return {"recal_a": round(float(a_r1), digits), "recal_b": 1.0}
            if strategy == "R2":
                return {"recal_a": round(float(a2), digits), "recal_b": round(float(b2), digits)}
            raise ValueError(strategy)

        def historical_export_fields(strategy, a_r1, a2, b2, digits=4):
            return {
                "recal_a": round(float(a_r1), digits),
                "recal_b": round(float(b2), digits) if strategy == "R2" else 1.0,
            }
    return EV, recal_export_fields, historical_export_fields


def pred_cache_path(cache: Path, mdir: Path, name: str, bundle: dict, ds: dict):
    h = hashlib.sha256()
    for k in ["X_map", "X_hr"]:
        h.update(np.ascontiguousarray(ds[k]).tobytes())
    dh = h.hexdigest()
    mh = hashlib.sha256(json.dumps(bundle, sort_keys=True).encode())
    for k in ["model_file", "state_file"]:
        if k in bundle:
            mh.update((Path(mdir) / bundle[k]).read_bytes())
    return cache / f"pred_{dh}_{mh.hexdigest()}.npy"


def predict_sequence_isolated(mdir, ds, out_path: Path, worker: Path, models_py_dir: Path):
    """Frozen sequence inference in a one-thread subprocess (same pattern as the
    2026-10-27 adapter). Avoids in-process Torch/XGBoost libomp clashes on macOS.
    Writes the hashed cache npy and does not send any arrays off Air.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inp = out_path.with_name(out_path.stem + "_input.npz")
    np.savez(inp, X_map=ds["X_map"], X_hr=ds["X_hr"])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(models_py_dir) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, str(worker), str(Path(mdir).resolve()), str(inp), str(out_path)]
    log(f"sequence isolated worker cwd-independent: {worker} -> {out_path.name}")
    subprocess.run(cmd, check=True, env=env)
    try:
        inp.unlink()
    except OSError:
        pass
    p = np.load(out_path)
    return np.asarray(p, dtype=float)


def _write_pred_cache(path: Path, p: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.save(f, p)
        f.flush()
        os.fsync(f.fileno())


def get_predictions(mdir, names, ds, cache, sequence_worker=None, models_py_dir=None):
    from common import predictors as P
    used = {}
    out = {}
    for name in names:
        b = P.load_bundle(mdir, name)
        path = pred_cache_path(cache, mdir, name, b, ds) if cache else None
        if path is not None and path.is_file():
            p = np.load(path)
            if len(p) != len(ds["y"]):
                raise RuntimeError(f"cached pred length mismatch {name}: {len(p)} vs {len(ds['y'])}")
            out[name] = np.asarray(p, dtype=float)
            used[name] = {"source": "cache", "path": str(path), "sha256": sha256_file(path)}
            log(f"pred {name} from cache {path.name} n={len(p)}")
        else:
            log(f"pred {name}: cache miss, running frozen inference (no training)")
            if (
                name == "sequence"
                and sequence_worker
                and Path(sequence_worker).is_file()
                and path is not None
                and models_py_dir is not None
            ):
                p = predict_sequence_isolated(
                    mdir, ds, path, Path(sequence_worker), Path(models_py_dir)
                )
                used[name] = {
                    "source": "frozen_inference_isolated_sequence_worker",
                    "cache_written": str(path),
                    "worker": str(sequence_worker),
                    "sha256": sha256_file(path),
                }
            else:
                if name == "sequence":
                    log("sequence worker unavailable; in-process frozen inference (not claiming historical isolation)")
                p = np.asarray(P.predict(mdir, name, b, ds), dtype=float)
                if path is not None:
                    _write_pred_cache(path, p)
                used[name] = {
                    "source": "frozen_inference",
                    "cache_written": str(path) if path else None,
                }
            out[name] = np.asarray(p, dtype=float)
        if not np.isfinite(out[name]).all():
            raise RuntimeError(f"non-finite predictions for {name}")
    return out, used


def resolve_simulator(EV):
    # import adapter helper if present
    try:
        from run_local_v3 import resolve_simulator as _res, attach_native_simulator
        dylib, rec = _res()
        if rec.get("simulator") == "native_dylib" and dylib is not None:
            attach_native_simulator(Path(dylib))
            rec["attached"] = True
        else:
            rec["attached"] = False
            rec["simulator"] = rec.get("simulator") or "python_reference_bspc_evallib._sim_prepared"
        return rec
    except Exception as e:
        return {
            "simulator": "python_reference_bspc_evallib._sim_prepared",
            "attached": False,
            "adapter_import_error": f"{type(e).__name__}: {e}",
            "note": "Falling back to evallib Python simulator. Historical dylib not claimed.",
        }


def compare_frames(new, hist, keys, id_cols):
    rows = []
    for _, nr in new.iterrows():
        mask = np.ones(len(hist), dtype=bool)
        for c in id_cols:
            mask &= hist[c].astype(str) == str(nr[c])
        sub = hist[mask]
        rec = {c: nr[c] for c in id_cols}
        if sub.empty:
            rec["match"] = "missing_historical_row"
            rows.append(rec)
            continue
        hr = sub.iloc[0]
        rec["match"] = "compared"
        for k in keys:
            if k not in new.columns or k not in hist.columns:
                continue
            try:
                nv = float(nr[k]); hv = float(hr[k])
                rec[f"new_{k}"] = nv
                rec[f"hist_{k}"] = hv
                rec[f"diff_{k}"] = nv - hv
                rec[f"absdiff_{k}"] = abs(nv - hv)
            except (TypeError, ValueError):
                rec[f"new_{k}"] = nr[k]
                rec[f"hist_{k}"] = hr[k]
                rec[f"diff_{k}"] = "non-numeric"
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-package", default=os.environ.get("BJAN_CODE_PACKAGE") or str(PACKAGE_ROOT))
    ap.add_argument("--hist-package", default=os.environ.get("BJAN_HIST_HOST_PACKAGE", ""))
    ap.add_argument("--cache", default=os.environ.get("BJAN_AIR_CACHE", ""))
    ap.add_argument("--datasets", default=os.environ.get("BJAN_DATASETS_PKL", ""))
    ap.add_argument("--models-h5", default=os.environ.get("BJAN_MODELS_H5", ""))
    ap.add_argument("--out", default=os.environ.get("BJAN_VERIFY_OUT", ""))
    ap.add_argument("--baseline-dir", default=str(ISOL / "baselines"))
    ap.add_argument("--do-ffill1", action="store_true", help="optional subsequent ffill1 path; off by default")
    ap.add_argument("--sequence-worker", default=os.environ.get("BJAN_SEQUENCE_WORKER", ""))
    ap.add_argument("--models-py-dir", default=os.environ.get("BJAN_MODELS_PY_DIR", ""))
    args = ap.parse_args()

    if not args.out:
        raise SystemExit("AIR_H5_REEXPORT_STATUS=BLOCKED_NO_OUT\n--out / BJAN_VERIFY_OUT is required")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(out / "run_h5_primary_reexport.log"), logging.StreamHandler()],
    )
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S %z")
    log(f"START H5 primary re-export started={started}")

    if not args.code_package or not Path(args.code_package).exists():
        print("AIR_H5_REEXPORT_STATUS=BLOCKED_NO_CODE_PACKAGE")
        return 2
    if not args.datasets or not Path(args.datasets).is_file():
        print("AIR_H5_REEXPORT_STATUS=BLOCKED_NO_DATASETS_PKL")
        log(f"missing datasets pickle: {args.datasets!r}")
        return 2

    pkg, hist = setup_paths(args)
    EV, recal_export_fields, historical_export_fields = load_driver()

    # refuse to write next to source historical outputs
    meta = {
        "created": started,
        "timezone": "Asia/Shanghai",
        "label": "POSTHOC_AIR_H5_REEXPORT_2026-11-16_NOT_HISTORICAL",
        "datasets": str(Path(args.datasets)),
        "datasets_sha256": sha256_file(Path(args.datasets)),
        "code_package": str(pkg),
        "hist_package": str(hist) if hist else None,
        "cache": args.cache or None,
        "ffill1": "not_run_primary" if not args.do_ffill1 else "explicit_subsequent_request",
        "no_training": True,
        "individual_data_leaves_air": False,
    }

    log(f"loading datasets pickle (in-memory on Air only) {args.datasets}")
    with open(args.datasets, "rb") as f:
        datasets = pickle.load(f)
    if "cal" not in datasets or "test" not in datasets:
        print("AIR_H5_REEXPORT_STATUS=BLOCKED_DATASETS_MISSING_CAL_OR_TEST")
        return 2
    ds_cal, ds_test = datasets["cal"], datasets["test"]
    meta["n_cal"] = int(len(ds_cal["y"]))
    meta["n_test"] = int(len(ds_test["y"]))
    meta["n_pos_test"] = int(np.asarray(ds_test["y"]).sum())
    log(f"windows cal={meta['n_cal']} test={meta['n_test']} test_pos={meta['n_pos_test']}")

    # models
    models_h5 = Path(args.models_h5) if args.models_h5 else None
    if models_h5 is None or not models_h5.exists():
        for cand in [
            Path(args.hist_package) / "models_bspc" / "H5" if args.hist_package else None,
            pkg / "bspc" / "models_bspc" / "H5",
        ]:
            if cand is not None and (cand / "model_manifest.json").exists():
                models_h5 = cand
                break
    if models_h5 is None or not (models_h5 / "model_manifest.json").exists():
        print("AIR_H5_REEXPORT_STATUS=BLOCKED_NO_H5_MODELS")
        return 2
    meta["models_h5"] = str(models_h5)
    names = ["map_only", "trend_lr", "xgboost", "sequence"]
    cache = Path(args.cache) if args.cache else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)

    seq_worker = args.sequence_worker or None
    models_py_dir = args.models_py_dir or None
    if not seq_worker and args.hist_package:
        cand = Path(args.hist_package) / "local_work" / "sequence_worker.py"
        if cand.is_file():
            seq_worker = str(cand)
    if not models_py_dir and args.hist_package:
        cand = Path(args.hist_package) / "local_work"
        if (cand / "models.py").is_file():
            models_py_dir = str(cand)
    meta["sequence_worker"] = seq_worker
    meta["models_py_dir"] = models_py_dir
    p_cal, src_cal = get_predictions(models_h5, names, ds_cal, cache, seq_worker, models_py_dir)
    p_te, src_te = get_predictions(models_h5, names, ds_test, cache, seq_worker, models_py_dir)
    meta["pred_sources_cal"] = src_cal
    meta["pred_sources_test"] = src_te

    # ---- R2 coefficients and transport performance ----
    rows = []
    for nm in names:
        a = EV.fit_intercept(ds_cal["y"], p_cal[nm])
        a2, b2 = EV.fit_intercept_slope(ds_cal["y"], p_cal[nm])
        for strat, pp in [
            ("Z", p_te[nm]),
            ("R1", EV.expit(a + EV.logit(p_te[nm]))),
            ("R2", EV.expit(a2 + b2 * EV.logit(p_te[nm]))),
        ]:
            r = EV.discrim_calib_row(ds_test["y"], pp)
            exp = recal_export_fields(strat, a, a2, b2)
            histm = historical_export_fields(strat, a, a2, b2)
            r.update({
                "center": "MOVER", "horizon": 5, "model": nm, "variant": "unweighted",
                "strategy": strat, "recal_fit_set": "cal",
                "recal_a": exp["recal_a"], "recal_b": exp["recal_b"],
                "historical_export_recal_a": histm["recal_a"],
                "historical_export_recal_b": histm["recal_b"],
                "a_r1": a, "a2": a2, "b2": b2,
                "created": started,
                "note": "2026-11-16 post-hoc re-export; R2 recal_a is a2, not historical R1 a. Not a recovered 2026-10-27 Newton dump.",
            })
            rows.append(r)
            log(f"{nm} {strat} a_r1={a:.6f} a2={a2:.6f} b2={b2:.6f} auroc={r.get('auroc')} brier={r.get('brier')}")
    trans = pd.DataFrame(rows)
    trans_path = out / "table_transport_calibration_mover_posthoc_20261116.csv"
    trans.to_csv(trans_path, index=False)

    # ---- alarm primary 1.5/h ----
    sim_rec = resolve_simulator(EV)
    known_dylib = "27f1532896dbf1389d082cd68c5edcd1a0fa4506a8a18bd775337945fad87cc9"
    if sim_rec.get("dylib_path") and Path(sim_rec["dylib_path"]).is_file():
        sim_rec["dylib_sha256"] = sha256_file(Path(sim_rec["dylib_path"]))
        sim_rec["matches_historical_20261027_dylib"] = sim_rec["dylib_sha256"] == known_dylib
    else:
        sim_rec["dylib_sha256"] = None
        sim_rec["matches_historical_20261027_dylib"] = False
    meta["simulator"] = sim_rec
    log(f"simulator={sim_rec.get('simulator')} dylib={sim_rec.get('dylib_path')} sha={sim_rec.get('dylib_sha256')} hist_match={sim_rec.get('matches_historical_20261027_dylib')}")

    packs_cal = {nm: EV.prepare_cases(ds_cal, p_cal[nm]) for nm in names}
    packs_te = {nm: EV.prepare_cases(ds_test, p_te[nm]) for nm in names}
    alarm_rows = []
    for nm in names:
        thr, m_cal, cap_met = EV.select_threshold_fast(packs_cal[nm], EV.BUDGET_PRIMARY)
        ev, recs_te = EV.evaluate_at(packs_te[nm], thr)
        # Drop per-case records immediately; they must not be written or sent off Air.
        del recs_te
        ev = dict(ev)
        ev.update({
            "center": "MOVER", "horizon": 5, "model": nm, "budget": EV.BUDGET_PRIMARY,
            "threshold": float(thr),
            "cap_met_on_adaptation": bool(cap_met),
            "cal_extra_alarms_per_hour": (m_cal.get("extra_alarms_per_hour") if isinstance(m_cal, dict) else m_cal),
            "created": started,
            "note": "2026-11-16 post-hoc H5 primary re-evaluation from existing datasets/predictions. Not a historical 2026-10-27 table.",
        })
        alarm_rows.append(ev)
        log(f"alarm {nm} thr={thr} detect={ev.get('detection_rate_detectable')} extra/h={ev.get('extra_alarms_per_hour')}")
    alarm = pd.DataFrame(alarm_rows)
    # drop any list-like columns (leads) so the aggregate file has no per-event lists
    drop = [c for c in alarm.columns if alarm[c].apply(lambda x: isinstance(x, (list, dict, np.ndarray))).any()]
    if drop:
        meta["dropped_non_aggregate_alarm_columns"] = drop
        alarm = alarm.drop(columns=drop)
    alarm_path = out / "table_alarm_budget_H5_1.5_posthoc_20261116.csv"
    alarm.to_csv(alarm_path, index=False)

    # ---- compare with historical aggregates (baselines are not patient data) ----
    base = Path(args.baseline_dir)
    comps = {}
    hist_tr = base / "table_transport_calibration_historical.csv"
    if not hist_tr.exists():
        hist_tr = base / "table_transport_calibration_mover.csv"
    if hist_tr.exists():
        htr = pd.read_csv(hist_tr)
        # compare performance, not mis-mapped recal_a for R2
        keys = ["auroc", "ap", "brier", "citl", "brier_skill"]
        cmp_tr = compare_frames(
            trans[trans.variant == "unweighted"],
            htr[(htr.variant == "unweighted") if "variant" in htr.columns else slice(None)],
            keys,
            ["model", "strategy"],
        )
        cmp_tr.to_csv(out / "compare_transport_performance_20261116.csv", index=False)
        comps["transport_performance"] = out / "compare_transport_performance_20261116.csv"
        # coefficient comparison
        coef_rows = []
        for _, nr in trans.iterrows():
            sub = htr[(htr.model == nr.model) & (htr.strategy == nr.strategy)]
            if "variant" in htr.columns:
                sub = sub[sub.variant == "unweighted"]
            rec = {"model": nr.model, "strategy": nr.strategy,
                   "new_recal_a": nr.recal_a, "new_recal_b": nr.recal_b,
                   "new_a2": nr.a2, "new_b2": nr.b2, "new_a_r1": nr.a_r1}
            if len(sub):
                rec["hist_recal_a"] = float(sub.iloc[0].recal_a)
                rec["hist_recal_b"] = float(sub.iloc[0].recal_b)
                rec["diff_recal_a"] = float(nr.recal_a) - float(sub.iloc[0].recal_a) if pd.notna(nr.recal_a) else np.nan
                rec["diff_recal_b"] = float(nr.recal_b) - float(sub.iloc[0].recal_b) if pd.notna(nr.recal_b) else np.nan
                rec["note"] = (
                    "For R2, hist_recal_a is the known mis-mapped R1 intercept; "
                    "diff_recal_a vs hist is expected if a2 != a_r1. Do not retune to remove it."
                )
            coef_rows.append(rec)
        pd.DataFrame(coef_rows).to_csv(out / "compare_recal_coefficients_20261116.csv", index=False)
        comps["coefficients"] = out / "compare_recal_coefficients_20261116.csv"

    hist_al = base / "primary_H5_budget_1.5_historical.csv"
    if not hist_al.exists():
        raw = base / "table_alarm_budget_mover.csv"
        if raw.exists():
            tmp = pd.read_csv(raw)
            tmp[(tmp.horizon == 5) & (tmp.budget == 1.5)].to_csv(hist_al, index=False)
    if hist_al.exists():
        hal = pd.read_csv(hist_al)
        akeys = [
            "threshold", "cal_extra_alarms_per_hour", "n_decision_points", "n_alarms",
            "n_valid_alarms", "n_extra_alarms", "n_events", "n_events_detectable",
            "n_events_detected", "evaluable_hours", "extra_alarms_per_hour",
            "total_alarms_per_hour", "alarm_ppv", "detection_rate_detectable",
            "coverage_all_events", "lead_time_median_of_case_medians",
        ]
        # historical map_rule row has no new counterpart unless we add it; compare overlap only
        cmp_a = compare_frames(alarm, hal, akeys, ["model"])
        cmp_a.to_csv(out / "compare_alarm_H5_1.5_20261116.csv", index=False)
        comps["alarm"] = out / "compare_alarm_H5_1.5_20261116.csv"

    # summarize max abs diffs for log
    summary = {}
    for label, path in comps.items():
        df = pd.read_csv(path)
        adcols = [c for c in df.columns if c.startswith("absdiff_")]
        summary[label] = {c: (float(df[c].max()) if c in df and df[c].notna().any() else None) for c in adcols}
    meta["max_abs_diffs"] = summary
    meta["outputs"] = {k: str(v) for k, v in {
        "transport": trans_path, "alarm": alarm_path, **comps
    }.items()}
    meta_path = out / "AIR_H5_REEXPORT_META.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str))

    # hashes of aggregate outputs only
    sums = []
    for p in sorted(out.glob("*.csv")) + [meta_path]:
        sums.append(f"{sha256_file(p)}  {p.name}")
    (out / "SHA256SUMS_aggregates.txt").write_text("\n".join(sums) + "\n")
    log(f"WROTE aggregates under {out}")
    log(f"max_abs_diffs={json.dumps(summary)}")
    print("AIR_H5_REEXPORT_STATUS=OK")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        print("AIR_H5_REEXPORT_STATUS=FAILED")
        rc = 1
    sys.exit(rc)
