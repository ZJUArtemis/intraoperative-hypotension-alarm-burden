# -*- coding: utf-8 -*-
"""
Script: 03_join_and_export.py | Phase 0c | Purpose:
    Turn the two MOVER-side products into the small exclusion lists the VitalDB
    machine needs for L1, joined on the covariate fingerprint so that NO identifier
    has to travel.

    Inputs (both produced by this package on the MOVER server):
      outputs/case_procedure_flags.csv          (from 01)  LOG_ID, flag, fingerprint
      outputs/new_bundle/case_index_bridge.csv  (from 02)  case_idx, fingerprint [,
                                                           historical_case_idx]

    Outputs:
      outputs/case_exclusions.csv             case_idx        (rebuilt indexing)
      outputs/case_exclusions_historical.csv  case_idx        (historical indexing, if
                                                              the bridge resolved it)

    Fingerprint collisions are reported and the affected cases are DROPPED from the
    exclusion list rather than guessed: an over-inclusive exclusion would silently
    change the sensitivity analysis, an under-inclusive one only makes it weaker.

Usage:
    python 03_join_and_export.py --config config/paths.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, cfg_paths, log, read_config, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PKG / "config/paths.yaml"))
    a = ap.parse_args()
    out, _ = cfg_paths(read_config(a.config))

    flags_p = out / "case_procedure_flags.csv"
    bridge_p = out / "new_bundle/case_index_bridge.csv"
    for p in (flags_p, bridge_p):
        if not p.exists():
            raise SystemExit(f"{p} missing — run the earlier steps first")

    flags = pd.read_csv(flags_p, dtype=str)
    bridge = pd.read_csv(bridge_p)
    if "fingerprint" not in flags.columns or flags["fingerprint"].isna().all():
        raise SystemExit("case_procedure_flags.csv has no fingerprints — re-run 01")

    ct = flags[flags["cardiothoracic_flag"].astype(str).str.lower().isin(("true", "1"))]
    # collision check on the flagged side: a fingerprint that maps to both a flagged and
    # an unflagged case is ambiguous and must not be used to exclude anything.
    both = set(ct["fingerprint"]) & set(flags.loc[~flags.index.isin(ct.index), "fingerprint"])
    duplicated=set(flags.loc[flags.fingerprint.duplicated(keep=False),'fingerprint'])|set(bridge.loc[bridge.fingerprint.duplicated(keep=False),'fingerprint'])
    both |= duplicated
    ct_safe = ct[~ct["fingerprint"].isin(both)]
    direct = 'case_idx' in flags.columns
    if direct:
        flags['case_idx']=pd.to_numeric(flags.case_idx,errors='raise').astype(int)
        ct=flags[flags.cardiothoracic_flag.astype(str).str.lower().isin(('true','1'))]
        ct_safe=ct
        both=set()

    rep = {"generated": pd.Timestamp.now().isoformat(),
           "n_cases_total": int(len(flags)), "n_cardiothoracic": int(len(ct)),
           "n_ambiguous_fingerprints_dropped": len(both)}

    if direct:
        ex=bridge[bridge.case_idx.isin(set(ct_safe.case_idx))][['case_idx']]
        rep['join_rule']='Exact local all-source sorted LOG_ID case index; raw identifiers stay local.'
    else:
        ex = bridge[['case_idx','fingerprint']].merge(ct_safe[['fingerprint']].drop_duplicates(),on='fingerprint',how='inner')
    ex = ex[["case_idx"]].drop_duplicates().sort_values("case_idx")
    ex.to_csv(out / "case_exclusions.csv", index=False)
    rep["rebuild_indexing"] = {"n_excluded": int(len(ex)), "file": "case_exclusions.csv"}

    if "historical_case_idx" in bridge.columns:
        h = bridge.loc[(bridge.case_idx.isin(set(ct_safe.case_idx)) if direct else bridge["fingerprint"].isin(set(ct_safe["fingerprint"]))),
                       ["historical_case_idx"]]
        h = h.dropna().astype(int).drop_duplicates().sort_values("historical_case_idx")
        h.columns = ["case_idx"]
        h.to_csv(out / "case_exclusions_historical.csv", index=False)
        rep["historical_indexing"] = {"n_excluded": int(len(h)),
                                      "file": "case_exclusions_historical.csv"}
    else:
        rep["historical_indexing"] = {"note": "bridge did not resolve historical_case_idx"}

    write_json(out / "03_join_and_export.json", rep)
    log(json.dumps(rep, indent=1))
    print(f"\nSend back: {out/'case_exclusions.csv'}"
          + (f" and {out/'case_exclusions_historical.csv'}" if "historical_indexing" in rep else ""))


if __name__ == "__main__":
    main()
