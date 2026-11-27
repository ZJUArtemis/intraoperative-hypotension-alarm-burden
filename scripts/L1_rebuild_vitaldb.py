# -*- coding: utf-8 -*-
"""
L1_rebuild_vitaldb.py | Topic 1 (1015_v1) | Rebuild unified minute + case tables
from raw VitalDB on an EXPLICIT minute grid (no compression). Stage L1.

Cohort pre-gate (reported in order): adult >=18, general anesthesia, intra-op
window >=60 min, has arterial MAP (>=1 observed ART_MBP minute). Final inclusion
does NOT require an event. Non-cardiac restriction handled downstream at analysis.
"""
import os, sys, json, logging, gc, hashlib
from datetime import datetime
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from adapters.vitaldb import load_clinical, build_case, VITALDB_ROOT, parse_age
from common.schema import validate_minute_table, validate_case_table

OUT = HERE.parent / "data"
AUDIT = HERE.parent / "outputs" / "audit"
LOGDIR = HERE.parent / "outputs" / "logs"
for d in (OUT, AUDIT, LOGDIR):
    d.mkdir(parents=True, exist_ok=True)

MIN_AGE = 18
MIN_DURATION = 60


def _one(caseid, row_dict):
    try:
        row = pd.Series(row_dict)
        # pre-gate: age, GA (parse_age handles VitalDB's censored '>89' sentinel)
        age = parse_age(row.get("age"))
        if pd.isna(age) or age < MIN_AGE:
            return ("excl_age", caseid, None, None)
        if "general" not in str(row.get("ane_type", "")).lower():
            return ("excl_nonGA", caseid, None, None)
        mdf, cdict = build_case(int(caseid), row)
        if mdf is None:
            return ("excl_nowindow", caseid, None, None)
        if len(mdf) < MIN_DURATION:
            return ("excl_short", caseid, None, None)
        if int(mdf["map_observed"].sum()) < 1:
            return ("excl_no_art_map", caseid, None, None)
        return ("ok", caseid, mdf, cdict)
    except Exception as e:
        return (f"error:{e}", caseid, None, None)


def _worker(args):
    return _one(*args)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOGDIR / f"{ts}_L1_rebuild.log"),
                                  logging.StreamHandler()])
    cd = load_clinical().set_index("caseid")
    caseids = sorted(cd.index.tolist())
    logging.info(f"VitalDB clinical cases: {len(caseids)}")

    args = [(cid, cd.loc[cid].to_dict()) for cid in caseids]
    counts = {}
    minute_parts, case_rows = [], []
    nproc = min(8, os.cpu_count() or 4)
    with Pool(nproc) as pool:
        for i, (status, cid, mdf, cdict) in enumerate(pool.imap_unordered(_worker, args, chunksize=8)):
            key = status if status.startswith(("excl", "error", "ok")) else "error_other"
            counts[key] = counts.get(key, 0) + 1
            if status == "ok":
                minute_parts.append(mdf); case_rows.append(cdict)
            if (i + 1) % 500 == 0:
                logging.info(f"processed {i+1}/{len(args)} | ok={counts.get('ok',0)}")

    logging.info(f"cohort flow counts: {json.dumps(counts, indent=2)}")
    if not minute_parts:
        logging.error("no cases passed; aborting"); sys.exit(1)

    minutes = pd.concat(minute_parts, ignore_index=True)
    cases = pd.DataFrame(case_rows)
    validate_minute_table(minutes, "VitalDB")
    validate_case_table(cases, "VitalDB")

    mpath = OUT / "vitaldb_minutes_1015v1.parquet"
    cpath = OUT / "vitaldb_cases_1015v1.csv"
    minutes.to_parquet(mpath, index=False)
    cases.to_csv(cpath, index=False)

    # cohort flow + quality audit
    flow = {
        "n_clinical_cases": len(caseids),
        "excluded": {k: v for k, v in counts.items() if k.startswith("excl") or k.startswith("error")},
        "n_final_cases": int(cases["case_id"].nunique()),
        "n_final_patients": int(cases["patient_group_id"].nunique()),
        "n_minutes_total": int(len(minutes)),
        "map_observed_frac": float(minutes["map_observed"].mean()),
        "hr_observed_frac": float(minutes["hr_observed"].mean()),
        "map_mean_observed": float(minutes.loc[minutes.map_observed == 1, "map"].mean()),
        "map_lt65_frac_observed": float((minutes.loc[minutes.map_observed == 1, "map"] < 65).mean()),
        "cardiac_cases": int(cases["cardiac_or_cpb"].sum()),
        "files": {"minutes": str(mpath), "cases": str(cpath)},
        "sha256": {"minutes": sha256(mpath), "cases": sha256(cpath)},
        "built_at": ts,
    }
    with open(AUDIT / "L1_cohort_flow.json", "w") as f:
        json.dump(flow, f, indent=2)
    logging.info(f"FINAL: {flow['n_final_cases']} cases / {flow['n_final_patients']} patients / "
                 f"{flow['n_minutes_total']} minutes; MAP obs frac={flow['map_observed_frac']:.3f}")
    logging.info(f"wrote {mpath} and {cpath}")


if __name__ == "__main__":
    main()
