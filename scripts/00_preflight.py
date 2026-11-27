# -*- coding: utf-8 -*-
"""
00_preflight.py | Topic 1 (1015_v1) | MOVER preflight (Stage M0): NO model peeking.

Verifies fields, hashes, quality, coverage, and cohort feasibility ONLY. Emits a
summary that is safe to return to the local site (no patient-level data). Does NOT
load any model or compute any performance metric.

Usage: python scripts/00_preflight.py config/paths.yaml
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common.quality import gate_map, gate_hr


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    sig_path = cfg["mover"]["signal_minutes"]
    cov_path = cfg["mover"]["case_covariates"]
    out = Path(cfg.get("output_dir", "outputs")); out.mkdir(parents=True, exist_ok=True)

    report = {"inputs": {"signal_minutes": sig_path, "case_covariates": cov_path},
              "hashes": {}, "fields": {}, "quality": {}, "cohort": {}, "warnings": []}

    for key, p in (("signal_minutes", sig_path), ("case_covariates", cov_path)):
        if not Path(p).exists():
            report["warnings"].append(f"MISSING FILE: {p}")
            print(json.dumps(report, indent=2)); return
        report["hashes"][key] = sha256(p)

    sig = pd.read_parquet(sig_path)
    cov = pd.read_csv(cov_path)
    report["fields"]["signal_columns"] = list(sig.columns)
    report["fields"]["cov_columns"] = list(cov.columns)
    report["fields"]["n_signal_rows"] = int(len(sig))
    report["fields"]["n_cov_rows"] = int(len(cov))

    # required columns
    need_sig = {"case_idx", "min_offset", "MAP", "HR"}
    need_cov = {"case_idx", "patient_idx", "age", "sex_male", "asa",
                "duration_min", "general_anesthesia"}
    report["fields"]["missing_signal_cols"] = sorted(need_sig - set(sig.columns))
    report["fields"]["missing_cov_cols"] = sorted(need_cov - set(cov.columns))

    # patient/case linkage
    report["cohort"]["n_cases_cov"] = int(cov["case_idx"].nunique())
    report["cohort"]["n_patients_cov"] = int(cov["patient_idx"].nunique()) if "patient_idx" in cov else None
    report["cohort"]["case_idx_unique"] = bool(cov["case_idx"].is_unique)
    report["cohort"]["n_cases_signal"] = int(sig["case_idx"].nunique())
    report["cohort"]["cases_in_signal_not_cov"] = int(
        len(set(sig["case_idx"]) - set(cov["case_idx"])))

    # min_offset semantics
    mo = sig["min_offset"]
    report["cohort"]["min_offset_min"] = int(mo.min())
    report["cohort"]["min_offset_has_duplicates_within_case"] = bool(
        sig.duplicated(["case_idx", "min_offset"]).any())
    report["cohort"]["min_offset_negative"] = int((mo < 0).sum())

    # quality + coverage (observed fraction on reported minutes)
    mc, mo_obs = gate_map(sig["MAP"].to_numpy())
    hc, ho_obs = gate_hr(sig["HR"].to_numpy())
    report["quality"]["map_observed_frac_reported"] = float(mo_obs.mean())
    report["quality"]["hr_observed_frac_reported"] = float(ho_obs.mean())
    report["quality"]["map_mean_observed"] = float(np.nanmean(mc))
    report["quality"]["map_lt65_frac_observed"] = float(np.nanmean(mc < 65))

    # feasibility: cases with >=1 observed MAP minute, adult GA, duration >=60
    per_case_map = sig.assign(obs=mo_obs).groupby("case_idx")["obs"].sum()
    cov2 = cov.set_index("case_idx")
    elig = []
    for cidx in cov2.index:
        if cidx not in per_case_map.index or per_case_map[cidx] < 1:
            continue
        age = cov2.loc[cidx, "age"] if "age" in cov2 else np.nan
        dur = cov2.loc[cidx, "duration_min"] if "duration_min" in cov2 else np.nan
        ga = cov2.loc[cidx, "general_anesthesia"] if "general_anesthesia" in cov2 else np.nan
        if pd.notna(age) and age >= 18 and pd.notna(dur) and dur >= 60 and (pd.isna(ga) or ga == 1):
            elig.append(cidx)
    report["cohort"]["n_eligible_cases_feasibility"] = int(len(elig))
    if "patient_idx" in cov:
        report["cohort"]["n_eligible_patients_feasibility"] = int(
            cov2.loc[elig, "patient_idx"].nunique())

    # STOP guidance (not a hard stop here): plan warns if < 3000 for AKI; for IOH we
    # just flag low feasibility for human review.
    if len(elig) < 500:
        report["warnings"].append(
            f"LOW feasibility cohort ({len(elig)} eligible cases); review before validation")

    with open(out / "preflight_summary.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\n[preflight] wrote {out/'preflight_summary.json'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 00_preflight.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
