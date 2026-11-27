# -*- coding: utf-8 -*-
"""
Script: v10_derived_metrics.py | Topic: 1 | Purpose: v10 honest reframing metrics.

Derives three families of metrics, ALL from already-returned aggregates (no server, no
retrain, no per-window data):
  (1) Brier skill score vs the constant-prevalence baseline, for every model x strategy.
  (2) All-event alarm coverage = eligible-fraction x detection-among-eligible.
  (3) Class-weight prior-odds term (-ln w) next to the fitted R1 intercepts, as a mechanism
      sensitivity (NOT a causal proof).
Outputs outputs/integrated/v10_derived_metrics.csv and prints a human-readable summary.
"""
import math
from pathlib import Path
import numpy as np, pandas as pd

WORK = Path("path/to/topic1_1015_v1_workdir")
RET = WORK / "mover_results/Topic1_MOVER_Return_1015_v1"
INT = WORK / "outputs/internal"
RAW_ROOTS = [Path("path/to/vitaldb_open_dataset"),
             Path("path/to/other_physionet_mirror"),
             Path("path/to/other_physionet_mirror")]
TRAIN_NEG_POS_WEIGHT = 23.49  # scale_pos_weight / BCE pos_weight used in development

def safe_path(p):
    r = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not r.startswith(str(root.resolve())), f"FATAL: write to raw path {root}"
    return Path(p)

def main():
    perf = pd.read_csv(RET / "performance.csv")
    coef = pd.read_csv(RET / "calibration_coefficients.csv")
    ev = pd.read_csv(RET / "event_summary.csv")
    alarm = pd.read_csv(RET / "alarm_metrics.csv")
    perf_int = pd.read_csv(INT / "performance_internal.csv")

    test = ev[ev["subset"] == "test"].iloc[0]
    prev = float(test["positive_window_fraction"])
    base_brier = prev * (1 - prev)

    # (1) Brier skill score external (Z/R1/R2)
    rows = []
    for _, r in perf.iterrows():
        b = float(r["brier"])
        rows.append({
            "metric": "brier_skill_external",
            "model": r["model"], "strategy": r["strategy"],
            "brier": round(b, 4),
            "constant_prev_brier": round(base_brier, 4),
            "skill_score": round(1 - b / base_brier, 3),
        })
    # internal Brier skill (Z only, from performance_internal.csv)
    prev_int = float(perf_int["pos_rate"].iloc[0])
    base_int = prev_int * (1 - prev_int)
    for _, r in perf_int.iterrows():
        b = float(r["brier"])
        rows.append({
            "metric": "brier_skill_internal",
            "model": r["model"], "strategy": "Z",
            "brier": round(b, 4),
            "constant_prev_brier": round(base_int, 4),
            "skill_score": round(1 - b / base_int, 3),
        })

    # (2) all-event coverage
    n_total = int(test["n_total_events"])
    xg = alarm[(alarm["model"] == "xgboost") & (alarm["strategy"] == "Z")].iloc[0]
    n_detectable = int(xg["n_detectable_events"])
    elig_frac = n_detectable / n_total
    det_among_elig = float(xg["event_detection_rate"])
    all_event = elig_frac * det_among_elig
    cover = {
        "metric": "alarm_coverage", "model": "xgboost", "strategy": "Z",
        "n_total_events": n_total, "n_detectable_events": n_detectable,
        "eligible_fraction": round(elig_frac, 4),
        "detection_among_eligible": round(det_among_elig, 4),
        "all_event_coverage": round(all_event, 4),
        "extra_alarms_per_hour": round(float(xg["extra_alarms_per_hour"]), 3),
        "alarm_ppv": round(float(xg["alarm_ppv"]), 4),
        "lead_time_min_median_of_case_medians": float(xg["lead_time_median_of_case_medians"]),
    }

    # (3) class-weight mechanism
    neg_ln_w = -math.log(TRAIN_NEG_POS_WEIGHT)
    mech = []
    for model in ["xgboost", "sequence"]:
        r1 = coef[(coef["model"] == model) & (coef["strategy"] == "R1")].iloc[0]
        a = float(r1["a"])
        citl_int = float(perf_int[perf_int["model"] == model]["citl"].iloc[0])
        mech.append({
            "metric": "classweight_mechanism", "model": model, "strategy": "R1",
            "neg_log_weight": round(neg_ln_w, 3),
            "fitted_R1_intercept_mover": round(a, 3),
            "internal_citl": round(citl_int, 3),
            "gap_mover_vs_negln": round(abs(a - neg_ln_w), 3),
        })

    outdir = safe_path(WORK / "outputs/integrated")
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "v10_derived_metrics.csv", index=False)
    pd.DataFrame([cover]).to_csv(outdir / "v10_alarm_coverage.csv", index=False)
    pd.DataFrame(mech).to_csv(outdir / "v10_classweight_mechanism.csv", index=False)

    print("=== (1) BRIER SKILL SCORE ===")
    print(df.to_string(index=False))
    print(f"\nconstant-prevalence Brier: external {base_brier:.4f} (prev {prev:.4f}); "
          f"internal {base_int:.4f} (prev {prev_int:.4f})")
    print("\n=== (2) ALARM COVERAGE (xgboost Z) ===")
    for k, v in cover.items():
        print(f"  {k:40s} {v}")
    print("\n=== (3) CLASS-WEIGHT MECHANISM (NOT a causal proof) ===")
    print(pd.DataFrame(mech).to_string(index=False))
    print(f"\nWROTE {outdir/'v10_derived_metrics.csv'}, v10_alarm_coverage.csv, "
          f"v10_classweight_mechanism.csv")

if __name__ == "__main__":
    main()
