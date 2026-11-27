# -*- coding: utf-8 -*-
"""
Script: v10_sample_flow_audit.py | Topic: 1 | Purpose: MOVER sample-flow audit table.

Builds a layered audit table for the MOVER external cohort that reconciles every denominator
reviewers raised: raw cases -> exclusions -> final cases/patients -> cal/test split ->
patients with >=1 eligible prediction window -> windows. Makes the two gaps explicit:
  (1) 6,467 test-split patients vs 5,977 test patients-with-windows = 490 with no eligible window
  (2) Fig. S1 total exclusions 954; known steps 415; 539 hidden in two small-cell (<5) cells.
Read-only inputs (returned aggregates). No model, no server.
"""
import json
from pathlib import Path
import pandas as pd

WORK = Path("path/to/topic1_1015_v1_workdir")
RET = WORK / "mover_results/Topic1_MOVER_Return_1015_v1"
RAW_ROOTS = [Path("path/to/vitaldb_open_dataset"),
             Path("path/to/other_physionet_mirror"),
             Path("path/to/other_physionet_mirror")]

def safe_path(p):
    r = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not r.startswith(str(root.resolve())), f"FATAL: write to raw path {root}"
    return Path(p)

def main():
    flow = pd.read_csv(RET / "cohort_flow_mover.csv")
    ev = pd.read_csv(RET / "event_summary.csv")
    split = json.loads((RET / "split_summary_mover.json").read_text())
    sup = json.loads((RET / "suppression_audit.json").read_text())

    fv = {r["step"]: r["value"] for _, r in flow.iterrows()}
    raw = int(fv["n_cases_raw"]); final = int(fv["n_final_cases"])
    known_steps = ["excl_age", "excl_short", "excl_no_art_map",
                   "excl_unknown_GA", "excl_unknown_duration"]
    known_sum = sum(int(float(fv[s])) for s in known_steps if pd.notna(fv.get(s)))
    suppressed_steps = ["excl_nonGA", "excl_unknown_age"]
    total_excl = raw - final
    hidden = total_excl - known_sum

    cal = ev[ev["subset"] == "cal"].iloc[0]
    test = ev[ev["subset"] == "test"].iloc[0]

    rows = [
        ("raw_cases", raw, "", "MOVER cases before any exclusion"),
        ("excl_age_under18", int(float(fv["excl_age"])), "", "age < 18 y"),
        ("excl_short_duration", int(float(fv["excl_short"])), "", "surgery < 30 min"),
        ("excl_nonGA", "suppressed(<5)", "n<5", "non-general-anaesthesia (small cell blanked)"),
        ("excl_no_art_map", int(float(fv["excl_no_art_map"])), "", "no valid arterial MAP channel"),
        ("excl_unknown_age", "suppressed(<5)", "n<5", "unknown age (small cell blanked)"),
        ("excl_unknown_GA", int(float(fv["excl_unknown_GA"])), "", "unknown anaesthesia type"),
        ("excl_unknown_duration", int(float(fv["excl_unknown_duration"])), "", "unknown duration"),
        ("final_cases", final, "", "eligible surgeries"),
        ("final_patients", int(fv["n_final_patients"]), "", "eligible patient groups"),
        ("cal_split_cases", int(cal["n_cases_in_cohort"]), "", "20% recalibration split (cases)"),
        ("cal_split_patients", int(split["n_cal_patients"]), "", "20% recalibration split (patients)"),
        ("test_split_cases", int(test["n_cases_in_cohort"]), "", "80% locked test split (cases)"),
        ("test_split_patients", int(split["n_test_patients"]), "", "80% locked test split (patients)"),
        ("cal_cases_with_windows", int(cal["n_cases_with_windows"]), "", "cal cases with >=1 eligible window"),
        ("cal_patients_with_windows", int(cal["n_patients_with_windows"]), "", "cal patients with >=1 eligible window"),
        ("test_cases_with_windows", int(test["n_cases_with_windows"]), "", "test cases with >=1 eligible window"),
        ("test_patients_with_windows", int(test["n_patients_with_windows"]), "", "test patients with >=1 eligible window (analysis set)"),
        ("test_windows", int(test["n_windows"]), "", "eligible prediction windows in locked test"),
        ("test_positive_windows", int(test["n_positive_windows"]), "", "positive windows (5.9%)"),
    ]
    df = pd.DataFrame(rows, columns=["step", "value", "suppression", "description"])
    outdir = safe_path(WORK / "outputs/integrated")
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "v10_sample_flow_audit.csv", index=False)

    print(df.to_string(index=False))
    print("\n--- RECONCILIATION CHECKS ---")
    print(f"total exclusions raw-final = {total_excl}")
    print(f"sum of known (non-suppressed) steps = {known_sum}")
    print(f"=> hidden in {suppressed_steps} = {hidden}  (expect 539)")
    print(f"known+hidden = {known_sum + hidden} == total {total_excl}: {known_sum+hidden==total_excl}")
    gap_test = int(split["n_test_patients"]) - int(test["n_patients_with_windows"])
    gap_cal = int(split["n_cal_patients"]) - int(cal["n_patients_with_windows"])
    print(f"test patients: split 6467 - with-windows 5977 = {gap_test} (expect 490)")
    print(f"cal  patients: split 1617 - with-windows 1487 = {gap_cal} (expect 130)")
    print(f"split patients 6467+1617={split['n_test_patients']+split['n_cal_patients']} == 8084: "
          f"{split['n_test_patients']+split['n_cal_patients']==8084}")
    print(f"suppressed-row audit (cohort_flow) = {sup['suppressed_rows_by_file']['cohort_flow_mover.csv']} rows")
    print(f"\nWROTE {outdir/'v10_sample_flow_audit.csv'}")

if __name__ == "__main__":
    main()
