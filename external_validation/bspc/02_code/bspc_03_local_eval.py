# -*- coding: utf-8 -*-
"""
bspc_03_local_eval.py | Topic 1 (1015_v1) | BSPC local (VitalDB) evaluation.

Produces the INTERNAL half of BSPC Experiments A-D on the frozen VitalDB split.
The identical evaluation functions are shipped in the host package so the MOVER
numbers are produced by the same code path.

Roles of the VitalDB splits here (mirrors the MOVER cal/test roles on the host):
    VAL  = adaptation set: budget-constrained threshold selection + recalibration fit
    TEST = held-out evaluation set (thresholds applied once)

Experiment A  fixed alarm budget (0.5 / 1.0 / 2.0 extra alarms per evaluable hour):
              5 contrasts (MAP-rule, map_only, trend_lr, xgboost, sequence); both
              denominators; lead>=k detection; PPV; alarms/case; lead distribution;
              patient-clustered PAIRED bootstrap (2,000; shared resample indices)
              for the primary contrast XGBoost - MAP-only and all secondary ones.
Experiment B  horizons H=5/10/15 (each with its own unweighted model family).
Experiment C  calibration/transport table for unweighted (primary) vs weighted
              (ablation; H=5 only) models: AUROC/AP/Brier/CITL/slope, Z/R1/R2.
Experiment D  robustness: strict vs ffill1 input scheme; current-MAP strata;
              silence 5/10/15; two-consecutive-high confirmation. All strategy
              choices made on VAL and applied once to TEST.

Outputs -> external_validation/bspc/03_local_results/tables/*.csv (+ figures/*.pdf via bspc_05_figures)
"""
import sys, json, argparse, logging, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from common.events import TaskSpec
from common.windows import build_dataset
from common import predictors as P
from common import alarm_eval as AE
from bspc_evallib import (BUDGETS, BUDGET_PRIMARY, LEAD_K_PRIMARY, N_BOOT, SEED, SILENCE_GRID,
                          discrim_calib_row, fit_intercept, fit_intercept_slope,
                          logit, expit, budget_table_for_models, paired_bootstrap,
                          map_strata_table, scheme_coverage, confirm2_scores,
                          suppress_small_cells)

RAW_ROOTS = [Path("path/to/vitaldb_open_dataset"),
             Path("path/to/other_physionet_mirror"),
             Path("path/to/other_physionet_mirror")]
DATA = REPO / "data"
MODELS_FROZEN = REPO / "models"                 # weighted (KJA) H=5
MODELS_BSPC = REPO / "external_validation" / "bspc" / "models_bspc"     # unweighted per horizon
OUT = REPO / "external_validation" / "bspc" / "03_local_results" / "tables"
LOGDIR = REPO / "external_validation" / "bspc" / "03_local_results" / "logs"
NAMES = ["map_only", "trend_lr", "xgboost", "sequence"]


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


def ds_for(minutes, which, spec, allow_ffill=False):
    return build_dataset(minutes[minutes.split == which], spec, allow_ffill=allow_ffill)


def predict_family(model_dir, ds, names=NAMES):
    return {nm: np.asarray(P.predict(model_dir, nm, P.load_bundle(model_dir, nm), ds), float)
            for nm in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15])
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--skip_robustness", action="store_true")
    args = ap.parse_args()

    safe_path(OUT); OUT.mkdir(parents=True, exist_ok=True); LOGDIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOGDIR / f"{ts}_bspc_local_eval.log"),
                                  logging.StreamHandler()])
    minutes = load_minutes()
    run_meta = {"started": ts, "center": "VitalDB", "adaptation_set": "val",
                "evaluation_set": "test", "n_boot": args.n_boot, "seed": SEED,
                "budgets_extra_per_hour": BUDGETS, "lead_k_primary": LEAD_K_PRIMARY,
                "silence_min": AE.SILENCE_MIN, "match_window": AE.MATCH_WINDOW}

    # ================= Experiments A + B: budget tables per horizon =================
    budget_rows, boot_rows, lead_rows, horizon_rows = [], [], [], []
    for H in args.horizons:
        spec = TaskSpec(horizon=H)
        mdir = MODELS_BSPC / f"H{H}"
        if not (mdir / "model_manifest.json").exists():
            logging.warning(f"H={H}: no trained BSPC models at {mdir}; skipping")
            continue
        logging.info(f"=== H={H}: building VAL/TEST windows ===")
        dsva = ds_for(minutes, "val", spec); dste = ds_for(minutes, "test", spec)
        pva = predict_family(mdir, dsva); pte = predict_family(mdir, dste)
        # MAP-rule baseline on the same axis (no training)
        pva["map_rule"] = AE.map_rule_scores(dsva); pte["map_rule"] = AE.map_rule_scores(dste)

        t0 = time.time()
        tab, contribs_by = budget_table_for_models(dsva, dste, pva, pte, H=H,
                                                   center="VitalDB")
        budget_rows += tab
        logging.info(f"  budget table H={H} done in {time.time() - t0:.0f}s")

        # paired patient-clustered bootstrap at every budget (primary contrast + secondary)
        t0 = time.time()
        boot_rows += paired_bootstrap(dste, contribs_by, H=H, center="VitalDB",
                                      n_boot=args.n_boot, seed=SEED)
        logging.info(f"  paired bootstrap H={H} done in {time.time() - t0:.0f}s")

        # lead-time distributions at the primary budget
        for (model, budget), c in contribs_by.items():
            if budget != BUDGET_PRIMARY:
                continue
            leads = np.concatenate([np.asarray(v["leads"], float) for v in c.values()]) \
                if c else np.array([])
            for k in range(1, H + 1):
                lead_rows.append({"center": "VitalDB", "horizon": H, "model": model,
                                  "budget": budget, "lead_min": k,
                                  "n_events_detected_at_lead": int((leads == k).sum())})

        # window-level discrimination per horizon (reported with its own prevalence)
        for nm in NAMES:
            r = discrim_calib_row(dste["y"], pte[nm])
            r.update({"center": "VitalDB", "horizon": H, "model": nm, "variant": "unweighted"})
            horizon_rows.append(r)
        del dsva, dste

    pd.DataFrame(budget_rows).to_csv(OUT / "table_alarm_budget_vitaldb.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / "bootstrap_main_vitaldb.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(OUT / "lead_time_distribution_vitaldb.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(OUT / "table_horizon_discrimination_vitaldb.csv", index=False)
    logging.info("wrote Experiment A/B tables")

    # ================= Experiment C: transport / calibration (H=5) =================
    spec = TaskSpec(horizon=5)
    dsva = ds_for(minutes, "val", spec); dste = ds_for(minutes, "test", spec)
    rows = []
    fams = [("unweighted", MODELS_BSPC / "H5", NAMES),
            ("weighted", MODELS_FROZEN, ["xgboost", "sequence"])]
    for variant, mdir, names in fams:
        if not (mdir / "model_manifest.json").exists():
            continue
        pva = predict_family(mdir, dsva, names); pte = predict_family(mdir, dste, names)
        for nm in names:
            a = fit_intercept(dsva["y"], pva[nm])                   # R1 on adaptation set
            a2, b2 = fit_intercept_slope(dsva["y"], pva[nm])        # R2 on adaptation set
            variants = [("Z", pte[nm]),
                        ("R1", expit(a + logit(pte[nm]))),
                        ("R2", expit(a2 + b2 * logit(pte[nm])))]
            for strat, pp in variants:
                r = discrim_calib_row(dste["y"], pp)
                r.update({"center": "VitalDB", "model": nm, "variant": variant,
                          "strategy": strat, "recal_fit_set": "val",
                          "recal_a": round(a, 4), "recal_b": round(b2, 4) if strat == "R2" else 1.0})
                rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "table_transport_calibration_vitaldb.csv", index=False)
    logging.info("wrote Experiment C table")

    # ================= Experiment D: robustness (H=5, unweighted) =================
    if not args.skip_robustness:
        mdir = MODELS_BSPC / "H5"
        pva = predict_family(mdir, dsva); pte = predict_family(mdir, dste)
        pva["map_rule"] = AE.map_rule_scores(dsva); pte["map_rule"] = AE.map_rule_scores(dste)
        rob = []

        # D1 missing-input scheme: strict vs ffill1 (labels stay strict inside build_windows)
        dsva_f = ds_for(minutes, "val", spec, allow_ffill=True)
        dste_f = ds_for(minutes, "test", spec, allow_ffill=True)
        pva_f = predict_family(mdir, dsva_f); pte_f = predict_family(mdir, dste_f)
        pva_f["map_rule"] = AE.map_rule_scores(dsva_f); pte_f["map_rule"] = AE.map_rule_scores(dste_f)
        cov = scheme_coverage(dste, dste_f, minutes[minutes.split == "test"])
        pd.DataFrame([cov]).to_csv(OUT / "supp_missing_scheme_coverage_vitaldb.csv", index=False)
        tab_f, _ = budget_table_for_models(dsva_f, dste_f, pva_f, pte_f, H=5, center="VitalDB",
                                           budgets=(BUDGET_PRIMARY,), tag="ffill1")
        for r in tab_f:
            r["analysis"] = "missing_scheme_ffill1"
        rob += tab_f
        tab_s, _ = budget_table_for_models(dsva, dste, pva, pte, H=5, center="VitalDB",
                                           budgets=(BUDGET_PRIMARY,), tag="strict")
        for r in tab_s:
            r["analysis"] = "missing_scheme_strict"
        rob += tab_s

        # D2 current-MAP strata at the primary budget (threshold chosen on VAL overall)
        rob += map_strata_table(dsva, dste, pva, pte, H=5, center="VitalDB", budget=BUDGET_PRIMARY)

        # D3 silence 5/10/15 (threshold re-selected on VAL for each silence)
        for sil in SILENCE_GRID:
            tab_sil, _ = budget_table_for_models(dsva, dste, pva, pte, H=5, center="VitalDB",
                                                 budgets=(BUDGET_PRIMARY,), silence=sil, tag=f"silence{sil}")
            for r in tab_sil:
                r["analysis"] = f"silence_{sil}min"
            rob += tab_sil

        # D4 two-consecutive-high confirmation (score transformed; threshold chosen on VAL)
        pva_c = {k: confirm2_scores(dsva, v) for k, v in pva.items()}
        pte_c = {k: confirm2_scores(dste, v) for k, v in pte.items()}
        tab_c, _ = budget_table_for_models(dsva, dste, pva_c, pte_c, H=5, center="VitalDB",
                                           budgets=(BUDGET_PRIMARY,), tag="confirm2")
        for r in tab_c:
            r["analysis"] = "confirm_two_consecutive"
        rob += tab_c

        pd.DataFrame(rob).to_csv(OUT / "supp_robustness_vitaldb.csv", index=False)
        logging.info("wrote Experiment D table")

    run_meta["finished"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with open(OUT / "RUN_META_vitaldb.json", "w") as f:
        json.dump(run_meta, f, indent=2)
    suppress_small_cells(OUT)   # no-op for VitalDB counts but keeps parity with host
    logging.info("BSPC local eval done")


if __name__ == "__main__":
    main()
