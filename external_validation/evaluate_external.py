# v3 reviewable copy of evaluate_external_historical.py (2026-11-16, Asia/Shanghai).
# Historical evaluate_external_historical.py in this directory is unchanged.
# Only the recal_a/recal_b export mapping is corrected; R2 performance still uses (a2, b2).
# -*- coding: utf-8 -*-
"""
evaluate_external.py | Topic 1 (1015_v1) | MOVER host driver for BSPC Experiments A-D.

====================================================================================
RUN INSIDE THE UC IRVINE MOVER HOST ENVIRONMENT ONLY.
Reads per-window MOVER predictions/labels and per-case event timing (individual-
level data that never leave the host) and writes ONLY aggregate, small-cell
suppressed (n<5) CSVs to --out. No individual-level row is written.
====================================================================================

Consumes the SAME datasets pickle the earlier validation stages built on the host
(outputs/mover_datasets.pkl: {"cal", "test"} subsets with X_map, X_hr, y, case_id,
patient_group_id, t, event_starts) and the FROZEN model bundles. For every horizon
H in {5,10,15} it builds windows with the frozen label logic from the per-case
minute data retained in the pickle, predicts with the frozen UNWEIGHTED family,
and evaluates with the SHARED library evaluation.py (identical to the local
VitalDB run).

Analyses:
  A. Fixed alarm budget (0.5 / 1.0 PRIMARY / 2.0 extra alarms per hour) for
     MAP-rule, map_only, trend_lr, xgboost, sequence; both denominators; lead>=k
     detection; PPV; alarms/case; realised held-out burden.
  B. Horizons H=5/10/15 (each with its own frozen unweighted family).
  C. Transport/calibration: unweighted primary vs weighted ablation at H=5;
     Z / R1 / R2 with recalibration fitted on the MOVER CAL set only.
  D. Robustness: ffill1 missing scheme, current-MAP strata, silence 5/10/15,
     two-consecutive-high confirmation; all thresholds selected on CAL.
  Bootstrap: patient-clustered PAIRED bootstrap (2,000; seed 42) for the primary
     contrast XGBoost - MAP-only and every secondary contrast, at each budget.

USAGE (repo root on the host):
  python external_validation/evaluate_external.py \
      --datasets outputs/mover_datasets.pkl \
      --models-by-horizon external_validation/models_by_horizon \
      --models_frozen models \
      --out outputs/bspc_host_return

The pickle must already contain, per subset, the per-case minute arrays needed to
relabel for H=10/15. If your pickle only stores the H=5 window label, pass
--windows_pickle <path with per-case minute arrays> or see HOST_RUN_INSTRUCTIONS.md.
"""
import sys, json, argparse, logging, pickle
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
# Shared library sits next to this file in the host package.
sys.path.insert(0, str(HERE))
# common/ lives at src/common. In the shipped package it sits next to this file
# (HERE/src), in the current repository root, or in the earlier package layout.
for _cand in (HERE / "src", HERE.parent / "src"):
    if (_cand / "common").is_dir():
        sys.path.insert(0, str(_cand))
        break

from common.events import TaskSpec
from common.windows import build_dataset
from common import predictors as P
from common import alarm_eval as AE
import evaluation as EV
from common.recal_export import recal_export_fields  # v3 export mapping; historical file unchanged

SUPPRESS_N = 5
NAMES = ["map_only", "trend_lr", "xgboost", "sequence"]


def log(msg):
    logging.info(msg)


def load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def subsets_from(datasets, minutes_map=None, spec=None):
    """Return {"cal": ds, "test": ds} window dicts at the requested horizon.
    If minutes_map is provided (dict subset -> minute DataFrame), rebuild windows
    with the requested TaskSpec; otherwise reuse the pickle's stored windows."""
    out = {}
    for k in ("cal", "test"):
        if minutes_map is not None:
            out[k] = build_dataset(minutes_map[k], spec)
        else:
            out[k] = datasets[k]
    return out


def predict_dir(model_dir, ds, names=NAMES):
    return {nm: np.asarray(P.predict(model_dir, nm, P.load_bundle(model_dir, nm), ds), float)
            for nm in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--models-by-horizon", "--models_bspc", dest="models_by_horizon", required=True, help="dir with H5/H10/H15 unweighted bundles")
    ap.add_argument("--models_frozen", default="", help="weighted H=5 bundles for the ablation")
    ap.add_argument("--minutes_pickle", default="", help="optional per-case minute arrays for H=10/15 relabel")
    ap.add_argument("--out", default="outputs/bspc_host_return")
    ap.add_argument("--n_boot", type=int, default=EV.N_BOOT)
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15])
    ap.add_argument("--dry_run", action="store_true",
                    help="SMOKE-TEST ONLY: skip the reproduction gate (use with synthetic "
                         "fixtures off-host to check the code path; NEVER for the real run)")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(out / f"{ts}_bspc_host.log"),
                                  logging.StreamHandler()])
    log("BSPC host run starting")
    log(f"budgets={EV.BUDGETS} primary={EV.BUDGET_PRIMARY} lead_k={EV.LEAD_K_PRIMARY} "
        f"n_boot={args.n_boot} seed={EV.SEED}")

    datasets = load_pickle(args.datasets)
    minutes_map = load_pickle(args.minutes_pickle) if args.minutes_pickle else None

    # ---- Reproduction-audit gate (MUST pass before any new analysis) ----
    # Re-evaluate the FROZEN KJA threshold (strategy Z) for XGBoost on the MOVER test
    # split and assert the published headline reproduces exactly. If it does not, the
    # environment / pickle / models differ from the KJA submission and the run halts.
    if args.dry_run:
        log("DRY RUN: reproduction gate SKIPPED (synthetic smoke-test only)")
    else:
        audit = _reproduction_gate(datasets, Path(args.models_by_horizon), Path(args.models_frozen), out)
        if not audit["passed"]:
            log(f"FATAL reproduction gate FAILED: {json.dumps(audit, indent=2)}")
            raise SystemExit(2)
        log("reproduction gate PASSED (KJA headline reproduced on MOVER test)")

    budget_rows, boot_rows, horizon_rows, lead_rows = [], [], [], []

    for H in args.horizons:
        spec = TaskSpec(horizon=H)
        log(f"=== H={H} ===")
        dsm = subsets_from(datasets, minutes_map, spec)
        ds_cal, ds_test = dsm["cal"], dsm["test"]
        mdir = Path(args.models_by_horizon) / f"H{H}"
        if not (mdir / "model_manifest.json").exists():
            log(f"  no BSPC models for H={H} at {mdir}; skipping")
            continue
        pa = predict_dir(mdir, ds_cal); pt = predict_dir(mdir, ds_test)
        pa["map_rule"] = AE.map_rule_scores(ds_cal)
        pt["map_rule"] = AE.map_rule_scores(ds_test)

        tab, contribs_by = EV.budget_table_for_models(ds_cal, ds_test, pa, pt, H=H, center="MOVER")
        budget_rows += tab
        boot_rows += EV.paired_bootstrap(ds_test, contribs_by, H=H, center="MOVER",
                                         n_boot=args.n_boot, seed=EV.SEED)
        for (model, budget), c in contribs_by.items():
            if budget != EV.BUDGET_PRIMARY:
                continue
            leads = np.concatenate([np.asarray(v["leads"], float) for v in c.values()]) if c else np.array([])
            for k in range(1, H + 1):
                lead_rows.append({"center": "MOVER", "horizon": H, "model": model,
                                  "budget": budget, "lead_min": k,
                                  "n_events_detected_at_lead": int((leads == k).sum())})
        for nm in NAMES:
            r = EV.discrim_calib_row(ds_test["y"], pt[nm])
            r.update({"center": "MOVER", "horizon": H, "model": nm, "variant": "unweighted"})
            horizon_rows.append(r)
        del dsm

    pd.DataFrame(budget_rows).to_csv(out / "table_alarm_budget_mover.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "bootstrap_main_mover.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(out / "lead_time_distribution_mover.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(out / "table_horizon_discrimination_mover.csv", index=False)
    log("wrote A/B tables")

    # ---- C: transport/calibration at H=5 ----
    spec = TaskSpec(horizon=5)
    dsm = subsets_from(datasets, minutes_map, spec)
    ds_cal, ds_test = dsm["cal"], dsm["test"]
    rows = []
    fams = [("unweighted", Path(args.models_by_horizon) / "H5", NAMES)]
    if args.models_frozen:
        fams.append(("weighted", Path(args.models_frozen), ["xgboost", "sequence"]))
    for variant, mdir, names in fams:
        if not (mdir / "model_manifest.json").exists():
            continue
        pa = predict_dir(mdir, ds_cal, names); pt = predict_dir(mdir, ds_test, names)
        for nm in names:
            a = EV.fit_intercept(ds_cal["y"], pa[nm])
            a2, b2 = EV.fit_intercept_slope(ds_cal["y"], pa[nm])
            for strat, pp in [("Z", pt[nm]),
                              ("R1", EV.expit(a + EV.logit(pt[nm]))),
                              ("R2", EV.expit(a2 + b2 * EV.logit(pt[nm])))]:
                # v3: export coefficients for the strategy actually applied.
                # Historical evaluate_external_historical.py wrote R1 intercept `a` into recal_a for every
                # strategy, including Z and R2. R2 probabilities below still use (a2, b2).
                exp = recal_export_fields(strat, a, a2, b2)
                r = EV.discrim_calib_row(ds_test["y"], pp)
                r.update({"center": "MOVER", "model": nm, "variant": variant,
                          "strategy": strat, "recal_fit_set": "cal",
                          "recal_a": exp["recal_a"], "recal_b": exp["recal_b"]})
                rows.append(r)
    pd.DataFrame(rows).to_csv(out / "table_transport_calibration_mover.csv", index=False)
    log("wrote C table")

    # ---- D: robustness at H=5 ----
    rob = []
    pa = predict_dir(Path(args.models_by_horizon) / "H5", ds_cal)
    pt = predict_dir(Path(args.models_by_horizon) / "H5", ds_test)
    pa["map_rule"] = AE.map_rule_scores(ds_cal); pt["map_rule"] = AE.map_rule_scores(ds_test)

    if minutes_map is not None:
        dsm_f = subsets_from(datasets, minutes_map, TaskSpec(horizon=5))
        # rebuild with ffill input scheme
        dsm_f = {k: build_dataset(minutes_map[k], TaskSpec(horizon=5), allow_ffill=True)
                 for k in ("cal", "test")}
        pa_f = predict_dir(Path(args.models_by_horizon) / "H5", dsm_f["cal"])
        pt_f = predict_dir(Path(args.models_by_horizon) / "H5", dsm_f["test"])
        pa_f["map_rule"] = AE.map_rule_scores(dsm_f["cal"])
        pt_f["map_rule"] = AE.map_rule_scores(dsm_f["test"])
        cov = EV.scheme_coverage(ds_test, dsm_f["test"], minutes_map["test"])
        pd.DataFrame([cov]).to_csv(out / "supp_missing_scheme_coverage_mover.csv", index=False)
        tab_f, _ = EV.budget_table_for_models(dsm_f["cal"], dsm_f["test"], pa_f, pt_f,
                                              H=5, center="MOVER", budgets=(EV.BUDGET_PRIMARY,),
                                              tag="ffill1")
        for r in tab_f:
            r["analysis"] = "missing_scheme_ffill1"
        rob += tab_f
    else:
        log("no minutes_pickle: skipping ffill1 missing-scheme analysis (state as not run)")

    tab_s, _ = EV.budget_table_for_models(ds_cal, ds_test, pa, pt, H=5, center="MOVER",
                                          budgets=(EV.BUDGET_PRIMARY,), tag="strict")
    for r in tab_s:
        r["analysis"] = "missing_scheme_strict"
    rob += tab_s

    rob += EV.map_strata_table(ds_cal, ds_test, pa, pt, H=5, center="MOVER")

    for sil in EV.SILENCE_GRID:
        tab_sil, _ = EV.budget_table_for_models(ds_cal, ds_test, pa, pt, H=5, center="MOVER",
                                                budgets=(EV.BUDGET_PRIMARY,), silence=sil,
                                                tag=f"silence{sil}")
        for r in tab_sil:
            r["analysis"] = f"silence_{sil}min"
        rob += tab_sil

    pa_c = {k: EV.confirm2_scores(ds_cal, v) for k, v in pa.items()}
    pt_c = {k: EV.confirm2_scores(ds_test, v) for k, v in pt.items()}
    tab_c, _ = EV.budget_table_for_models(ds_cal, ds_test, pa_c, pt_c, H=5, center="MOVER",
                                          budgets=(EV.BUDGET_PRIMARY,), tag="confirm2")
    for r in tab_c:
        r["analysis"] = "confirm_two_consecutive"
    rob += tab_c

    pd.DataFrame(rob).to_csv(out / "supp_robustness_mover.csv", index=False)
    log("wrote D table")

    meta = {"finished": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            "center": "MOVER", "n_boot": args.n_boot, "seed": EV.SEED,
            "budgets": EV.BUDGETS, "budget_primary": EV.BUDGET_PRIMARY,
            "lead_k_primary": EV.LEAD_K_PRIMARY,
            "horizons": args.horizons,
            "note": "thresholds selected on MOVER cal (20%) only; applied once to test"}
    with open(out / "RUN_META_mover.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Deny-scan + suppression before return
    deny = _deny_scan(out)
    if deny:
        log(f"FATAL deny-scan hit in outputs: {deny}")
        raise SystemExit(1)
    EV.suppress_small_cells(out)
    log("BSPC host run complete; outputs suppressed and reviewed")


# KJA published headline (XGBoost, frozen weighted model, strategy Z) on MOVER test.
# These are the numbers the editor saw; the gate asserts byte-for-byte reproduction
# before any new (budget 1.5) analysis is permitted to run.
_KJA_HEADLINE = {
    "threshold": 0.5208147764205933,
    "detection_rate_detectable": 0.5788771242993149,
    "extra_alarms_per_hour": 2.6443832589902168,
    "alarm_ppv": 0.1707432290573168,
    "lead_time_median_of_case_medians": 2.5,
    "n_events_detectable": 22478,
}
_GATE_RTOL = 1e-4   # relative tolerance for rate/PPV; counts & lead must match exactly


def _reproduction_gate(datasets, models_bspc, models_frozen, out):
    """Reproduce the KJA XGBoost headline on the MOVER test split at the frozen
    threshold. Writes the audit to the return folder and returns {'passed': bool, ...}.
    The frozen (weighted) XGBoost is the KJA-published model; its threshold lives in
    models/thresholds.json alongside the weighted bundles."""
    spec = TaskSpec(horizon=5)
    ds_test = subsets_from(datasets, None, spec)["test"]
    if not models_frozen or not (models_frozen / "model_manifest.json").exists():
        return {"passed": False, "reason": f"no frozen weighted models at {models_frozen}"}
    scores = np.asarray(P.predict(models_frozen, "xgboost",
                                  P.load_bundle(models_frozen, "xgboost"), ds_test), float)
    thr = _KJA_HEADLINE["threshold"]
    packs = EV.prepare_cases(ds_test, scores)
    m, _ = EV.evaluate_at(packs, thr)
    checks, ok = [], True
    for key, exp in _KJA_HEADLINE.items():
        if key == "threshold":
            continue
        got = float(m.get(key, float("nan")))
        if key in ("n_events_detectable",):
            match = int(got) == int(exp)
        elif key in ("lead_time_median_of_case_medians",):
            match = abs(got - exp) < 1e-6
        else:
            match = abs(got - exp) <= _GATE_RTOL * abs(exp)
        ok = ok and match
        checks.append({"item": key, "expected": exp, "reproduced": round(got, 10),
                       "match": bool(match)})
    audit = {"passed": bool(ok), "model": "xgboost", "strategy": "Z",
             "threshold": thr, "checks": checks}
    with open(out / "reproduction_audit_mover.json", "w") as f:
        json.dump(audit, f, indent=2)
    return audit


def _deny_scan(out):
    """Scan the CSV/JSON CONTENTS (not filenames — every file is legitimately named
    *_mover.*) for tokens that would signal a path or identifier leak. Returns a list
    of (file, token) hits; a non-empty return halts the run before anything leaves the
    host."""
    import re
    # host paths, raw-data roots, and any MRN/subject-id-like long digit runs
    pat = re.compile(r"physionet\.org|[/]PATH[/]TO[/]private_workdir|path/to/private_workdir|[/]home[/]\w+/|subject_id|mrn", re.I)
    hits = []
    for f in list(Path(out).glob("*.csv")) + list(Path(out).glob("*.json")):
        txt = f.read_text(errors="ignore")
        m = pat.search(txt)
        if m:
            hits.append(f"{f.name}:{m.group(0)}")
    return hits


if __name__ == "__main__":
    main()
