# -*- coding: utf-8 -*-
"""
L5_dry_run.py | Topic 1 (1015_v1) | Stage L5: clean-room dry run of the MOVER
pipeline on SYNTHETIC MOVER-format data, using the REAL frozen models under models/.

Proves the transferred package executes end-to-end (preflight -> prepare -> windows ->
frozen predict -> recalibrate -> evaluate -> alarms -> sensitivity -> export) WITHOUT
any VitalDB or real MOVER data access, and that the whitelist export produces only the
allowed summary files.

Writes everything under outputs/dry_run/ (scratch). Also records golden predictions so
test_frozen_inference.py can detect any future inference drift.

Usage: python scripts/L5_dry_run.py
"""
import sys, os, json, subprocess, shutil, pickle
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
PY = sys.executable
sys.path.insert(0, str(SRC))


def ensure_fixtures():
    sig = ROOT / "fixtures" / "mover_signal_minutes.parquet"
    if not sig.exists():
        subprocess.run([PY, str(ROOT / "fixtures" / "make_synthetic.py")], check=True)
    return (ROOT / "fixtures" / "mover_signal_minutes.parquet",
            ROOT / "fixtures" / "mover_case_covariates.csv")


def write_cfg(scratch, sig, cov):
    cfg = {
        "vitaldb": {"root": "UNUSED", "minutes_out": "UNUSED", "cases_out": "UNUSED"},
        "mover": {"signal_minutes": str(sig), "case_covariates": str(cov)},
        "output_dir": str(scratch), "models_dir": "models",
    }
    cfg_path = scratch / "paths_dry_run.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    return cfg_path


def run(step, cfg_path):
    print(f"\n=== dry-run: {step} ===")
    r = subprocess.run([PY, str(HERE / step), str(cfg_path)],
                       capture_output=True, text=True)
    print(r.stdout[-2000:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit(f"dry-run FAILED at {step} (rc={r.returncode})")


def record_golden(scratch):
    """Store the frozen test-set predictions + the test ds, as the golden fixture."""
    data = pickle.load(open(scratch / "mover_datasets.pkl", "rb"))
    ds = data["test"]
    if ds is None:
        print("no test ds; skip golden"); return
    pred = pd.read_parquet(scratch / "predictions_test_zeroshot.parquet")
    cols = [c for c in pred.columns if c.startswith("p_")]
    pred[["case_id", "t", "y"] + cols].to_csv(ROOT / "fixtures" / "expected_predictions.csv", index=False)
    pickle.dump(ds, open(ROOT / "fixtures" / "synthetic_test_ds.pkl", "wb"))
    print(f"golden predictions recorded ({len(pred)} windows, models={cols})")


def main():
    if not (ROOT / "models" / "model_manifest.json").exists():
        raise SystemExit("models/ not frozen yet — run L3 (and L4 for thresholds) first")
    if not (ROOT / "models" / "thresholds.json").exists():
        raise SystemExit("models/thresholds.json missing — run L4 first")

    scratch = ROOT / "outputs" / "dry_run"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    (scratch / "logs").mkdir(exist_ok=True)

    sig, cov = ensure_fixtures()
    cfg_path = write_cfg(scratch, sig, cov)

    # Full MOVER pipeline on synthetic data.
    run("00_preflight.py", cfg_path)
    run("01_prepare_mover.py", cfg_path)
    run("02_split_and_windows.py", cfg_path)
    run("03_predict_frozen.py", cfg_path)
    record_golden(scratch)
    run("04_fit_recalibration.py", cfg_path)
    run("05_evaluate.py", cfg_path)
    run("06_alarm_analysis.py", cfg_path)
    run("07_sensitivity.py", cfg_path)
    run("08_export_return.py", cfg_path)

    # Assert the export is whitelist-only (no private intermediates leaked).
    pkg = ROOT / "Topic1_MOVER_Return_1015_v1"
    leaked = [p.name for p in pkg.rglob("*")
              if p.is_file() and any(s in p.name for s in
              ("predictions_", "mover_minutes", "mover_cases", "mover_datasets", ".pkl"))]
    if leaked:
        raise SystemExit(f"EXPORT LEAK: private files in return package: {leaked}")
    print(f"\n[L5] dry run PASSED. Return package clean at {pkg}")
    print("[L5] move dry_run scratch aside before packaging (it is NOT shipped).")


if __name__ == "__main__":
    main()
