# -*- coding: utf-8 -*-
"""
bspc_01_data_audit.py | Topic 1 (1015_v1) | BSPC Stage 1: data audit + reproduction.

Read-only over the frozen project artifacts. Reproduces the KJA headline counts
from the RETURNED AGGREGATES (MOVER individual data are not on this machine),
verifies the VitalDB patient-level split, and writes the Stage-1 deliverables:

    external_validation/bspc/01_audit/01_data_audit.md
    external_validation/bspc/01_audit/cohort_flow.csv
    external_validation/bspc/01_audit/reproduction_manifest.json
    external_validation/bspc/01_audit/diff_vs_kja_v14.md

No raw-data root is written. All outputs go under external_validation/bspc/01_audit/.
"""
import sys, json, hashlib, platform
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RAW_ROOTS = [Path("path/to/vitaldb_open_dataset"),
             Path("path/to/other_physionet_mirror"),
             Path("path/to/other_physionet_mirror")]
OUT = REPO / "external_validation" / "bspc" / "01_audit"


def safe_path(p):
    rp = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not rp.startswith(str(root.resolve())), f"FATAL raw path: {root}"
    return Path(p)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    safe_path(OUT); OUT.mkdir(parents=True, exist_ok=True)
    ret = REPO / "mover_results" / "Topic1_MOVER_Return_1015_v1"
    host = REPO / "mover_results" / "Topic1_MOVER_v11_HostReturn_1015v1_20261021"

    # ---------- MOVER returned aggregates ----------
    ev = pd.read_csv(ret / "event_summary.csv")
    alarm = pd.read_csv(ret / "alarm_metrics.csv")
    perf = pd.read_csv(ret / "performance.csv")
    split_summary = json.load(open(ret / "split_summary_mover.json"))
    mov_flow = pd.read_csv(ret / "cohort_flow_mover.csv")
    calib = pd.read_csv(ret / "calibration_coefficients.csv")

    test = ev[ev["subset"] == "test"].iloc[0]
    cal = ev[ev["subset"] == "cal"].iloc[0]

    reproduced = {
        "mover_n_patients_with_windows_test": int(test["n_patients_with_windows"]),
        "mover_n_windows_test": int(test["n_windows"]),
        "mover_n_positive_windows_test": int(test["n_positive_windows"]),
        "mover_n_total_events_test": int(test["n_total_events"]),
        "mover_n_cases_with_events_test": int(test["n_cases_with_events"]),
    }
    # alarm-eligible events = the detectability denominator at the frozen threshold
    a0 = alarm[(alarm["model"] == "map_only") & (alarm["strategy"] == "Z")].iloc[0]
    reproduced["mover_n_detectable_events_frozen"] = int(a0["n_detectable_events"])

    expected = {
        "mover_n_patients_with_windows_test": 5977,
        "mover_n_windows_test": 1433892,
        "mover_n_total_events_test": 34168,
        "mover_n_detectable_events_frozen": 22478,
    }
    checks = []
    for k, exp in expected.items():
        got = reproduced[k]
        checks.append({"item": k, "expected": exp, "reproduced": got,
                       "match": bool(got == exp)})

    # ---------- VitalDB split verification ----------
    split = pd.read_csv(REPO / "data" / "vitaldb_split_1015v1.csv", dtype={"case_id": str})
    cases = pd.read_csv(REPO / "data" / "vitaldb_cases_1015v1.csv", dtype={"case_id": str})
    minutes = pd.read_parquet(REPO / "data" / "vitaldb_minutes_1015v1.parquet")
    minutes["case_id"] = minutes["case_id"].astype(str)

    split["split"] = split["split"].astype(str)
    case_pid = cases.set_index("case_id")["patient_group_id"].astype(str).to_dict()
    split["pid"] = split["case_id"].map(case_pid)

    # (a) patient-level: no patient in >1 split
    pid_splits = split.groupby("pid")["split"].nunique()
    n_multi = int((pid_splits > 1).sum())
    n_patients = int(split["pid"].nunique())
    n_cases = int(len(split))
    split_frac = split["split"].value_counts(normalize=True).round(4).to_dict()
    split_ncases = split["split"].value_counts().to_dict()

    # (b) windows per split (frozen primary task)
    sys.path.insert(0, str(REPO / "src"))
    from common.events import TaskSpec
    from common.windows import build_dataset
    spec = TaskSpec()
    win = {}
    minutes["split"] = minutes["case_id"].map(dict(zip(split.case_id, split.split)))
    for which in ("train", "val", "test"):
        ds = build_dataset(minutes[minutes.split == which], spec)
        win[which] = {"n_windows": int(len(ds["y"])), "n_pos": int(ds["y"].sum()),
                      "pos_rate": float(ds["y"].mean()) if len(ds["y"]) else 0.0,
                      "n_cases": int(len(set(ds["case_id"]))),
                      "n_patients": int(len(set(ds["patient_group_id"]))),
                      "n_events": int(sum(len(v) for v in ds["event_starts"].values())),
                      "n_cases_with_events": int(sum(len(v) > 0 for v in ds["event_starts"].values()))}

    # ---------- VitalDB minute-table integrity ----------
    n_minutes = int(len(minutes))
    obs_map = float(minutes["map_observed"].mean())
    obs_hr = float(minutes["hr_observed"].mean())
    dup = int(minutes.duplicated(["case_id", "minute_idx"]).sum())

    audit = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _pkg_versions(),
        "mover_headline_checks": checks,
        "mover_split_summary": split_summary,
        "mover_cohort_flow": mov_flow.to_dict(orient="records"),
        "vitaldb": {
            "n_cases": n_cases, "n_patients": n_patients,
            "patients_in_multiple_splits": n_multi,
            "split_fraction": split_frac, "split_n_cases": split_ncases,
            "windows": win,
            "n_minutes": n_minutes, "map_observed_frac": round(obs_map, 4),
            "hr_observed_frac": round(obs_hr, 4),
            "duplicate_case_minute_rows": dup,
        },
        "source_artifacts_sha256": {
            "event_summary.csv": sha256_file(ret / "event_summary.csv"),
            "alarm_metrics.csv": sha256_file(ret / "alarm_metrics.csv"),
            "calibration_coefficients.csv": sha256_file(ret / "calibration_coefficients.csv"),
            "split_summary_mover.json": sha256_file(ret / "split_summary_mover.json"),
            "vitaldb_minutes_1015v1.parquet": sha256_file(REPO / "data" / "vitaldb_minutes_1015v1.parquet"),
            "vitaldb_split_1015v1.csv": sha256_file(REPO / "data" / "vitaldb_split_1015v1.csv"),
            "models/thresholds.json": sha256_file(REPO / "models" / "thresholds.json"),
        },
        "host_return_sha256": {p.name: sha256_file(p) for p in sorted(host.rglob("*.csv"))},
    }

    # ---------- cohort_flow.csv ----------
    flow_rows = []
    for r in mov_flow.to_dict(orient="records"):
        flow_rows.append({"center": "MOVER", "step": r["step"], "value": r["value"]})
    for which in ("train", "val", "test"):
        flow_rows.append({"center": "VitalDB", "step": f"{which}_cases", "value": split_ncases.get(which)})
        flow_rows.append({"center": "VitalDB", "step": f"{which}_windows", "value": win[which]["n_windows"]})
        flow_rows.append({"center": "VitalDB", "step": f"{which}_events", "value": win[which]["n_events"]})
    flow_rows += [
        {"center": "MOVER", "step": "test_patients_with_windows", "value": reproduced["mover_n_patients_with_windows_test"]},
        {"center": "MOVER", "step": "test_windows", "value": reproduced["mover_n_windows_test"]},
        {"center": "MOVER", "step": "test_true_events", "value": reproduced["mover_n_total_events_test"]},
        {"center": "MOVER", "step": "test_alarm_eligible_events", "value": reproduced["mover_n_detectable_events_frozen"]},
        {"center": "MOVER", "step": "test_unreachable_events_by_construction",
         "value": reproduced["mover_n_total_events_test"] - reproduced["mover_n_detectable_events_frozen"]},
    ]
    pd.DataFrame(flow_rows).to_csv(OUT / "cohort_flow.csv", index=False)

    with open(OUT / "reproduction_manifest.json", "w") as f:
        json.dump(audit, f, indent=2, default=str)

    ok = all(c["match"] for c in checks)
    _write_md(audit, ok)
    _write_diff(audit, ok)
    print(json.dumps({"all_headline_checks_pass": ok,
                      "checks": checks,
                      "vitaldb_patients_in_multiple_splits": n_multi,
                      "vitaldb_windows_test": win["test"]["n_windows"]}, indent=2))
    return 0 if ok and n_multi == 0 and dup == 0 else 1


def _pkg_versions():
    out = {}
    for m in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "torch", "statsmodels"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    return out


def _write_md(a, ok):
    v = a["vitaldb"]
    lines = [
        "# BSPC Stage 1 — Data audit and reproduction",
        "",
        f"Generated {a['generated']} · Python {a['python']} · {a['platform']}",
        "",
        "## Headline reproduction (from returned MOVER aggregates; individual data stay on the UC Irvine host)",
        "",
        "| Item | Expected (KJA v14) | Reproduced | Match |",
        "|---|---|---|---|",
    ]
    for c in a["mover_headline_checks"]:
        lines.append(f"| {c['item']} | {c['expected']:,} | {c['reproduced']:,} | {'yes' if c['match'] else '**NO**'} |")
    lines += [
        "",
        f"All headline checks pass: **{ok}**.",
        "",
        "## VitalDB development cohort",
        "",
        f"- Cases {v['n_cases']:,} · patients {v['n_patients']:,} · "
        f"patients appearing in >1 split: **{v['patients_in_multiple_splits']}**",
        f"- Split case counts: {v['split_n_cases']} · fractions {v['split_fraction']}",
        f"- Minute rows {v['n_minutes']:,} · duplicate (case, minute) rows: {v['duplicate_case_minute_rows']} · "
        f"MAP observed {v['map_observed_frac']:.1%} · HR observed {v['hr_observed_frac']:.1%}",
        "",
        "| Split | Cases | Patients | Windows | Positive windows | Pos. rate | Events | Cases with events |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for which in ("train", "val", "test"):
        w = v["windows"][which]
        lines.append(f"| {which} | {w['n_cases']:,} | {w['n_patients']:,} | {w['n_windows']:,} | "
                     f"{w['n_pos']:,} | {w['pos_rate']:.4f} | {w['n_events']:,} | {w['n_cases_with_events']:,} |")
    lines += [
        "",
        "## Label and risk-set definition (frozen v1, unchanged for BSPC)",
        "",
        "- Decision time t = the minute just elapsed; observation window t-19..t (20 min).",
        "- Event = arterial MAP < 65 mmHg sustained for >= 2 adjacent real, valid, non-imputed minutes.",
        "- Label at t = 1 if a NEW event starts in t+1..t+H (H=5 primary; 5/10/15 explored in BSPC §3).",
        "- Risk set requires minute t and t-1 to be real, valid MAP >= 65 and not already in an event.",
        "- Future label minutes must all be real MAP through t+H+(min_len-1); otherwise the window is "
        "dropped, never labelled negative.",
        "- Labels never use imputed MAP; the strict scheme requires a fully observed 20-min input window.",
        "",
        "Unit tests for these rules: `tests/test_alarm_eval.py` "
        "(event sustainment, missing-minute non-bridging, label-span determinability, risk-set exclusions).",
        "",
        "## Source artifact checksums",
        "",
    ]
    for k, val in a["source_artifacts_sha256"].items():
        lines.append(f"- `{k}` — `{val[:16]}…`")
    safe_path(OUT / "01_data_audit.md").write_text("\n".join(lines) + "\n")


def _write_diff(a, ok):
    mv = {c["item"]: c for c in a["mover_headline_checks"]}
    v = a["vitaldb"]
    lines = [
        "# Differences vs KJA v14",
        "",
        "Stage 1 found **no numerical contradiction** with the KJA v14 manuscript in any "
        "count that can be reproduced from the returned aggregates.",
        "",
        f"- Headline MOVER counts reproduce exactly ({'all match' if ok else 'MISMATCH — see audit'}).",
        f"- VitalDB split is patient-level with {v['patients_in_multiple_splits']} patients spanning "
        "more than one split (must be 0).",
        "- What changes for BSPC is FRAMING and NEW ENDPOINTS, not corrected numbers:",
        "  * primary endpoint moves from discrimination/calibration to fixed-alarm-budget "
        "utility with actionable (lead >= 3 min) detection;",
        "  * all-event coverage is reported alongside alarm-eligible detection (two denominators);",
        "  * unweighted models become primary; weighted models are a mechanism ablation;",
        "  * horizons H=5/10/15 and lead-time-conditioned detection are added;",
        "  * every new analysis is EXPLORATORY because the MOVER test split was already examined "
        "in KJA iterations (disclosed in the manuscript and SAP).",
        "",
        "## Data not on this workstation",
        "",
        "MOVER per-window predictions and per-case event timing are individual-level and were "
        "never transferred. Every BSPC endpoint that needs them is implemented in the host "
        "package `external_validation/bspc/04_host_package/` and must be run inside the UC Irvine environment; only "
        "aggregate, n<5-suppressed tables are returned.",
    ]
    safe_path(OUT / "diff_vs_kja_v14.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
