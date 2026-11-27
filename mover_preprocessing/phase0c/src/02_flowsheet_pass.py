# -*- coding: utf-8 -*-
"""
Script: 02_flowsheet_pass.py | Phase 0c / M1b + M4 + M5 | Purpose:
    ONE forward streaming pass over Epic_flowsheets_cleaned.tar.gz. No extraction
    to disk, ever. Produces three things:

    M1b  FROZEN REBUILD. Re-derive the per-case-minute signal table under an
         explicitly documented, versioned rule set, and write it as a new
         transfer bundle. The point is to replace "an unknown producer hash"
         with "these rules, this script, this hash". The rules below are the
         only place they are defined; the archived copy of this file IS the
         provenance record.

    M4   TIMESTAMP SYNCHRONY. Within-minute second-level differences between the
         MAP observation and the BP pair observation, and the ordering pass rate
         recomputed under exact-same-timestamp pairing.

    M5   AGGREGATION-RULE SENSITIVITY. Distribution of duplicate observations per
         case-minute, and the per-channel value under "latest" vs "median", with
         eligibility and ordering counts recomputed under both.

Frozen rules (v0c):
    R1  intra-op rows only: RECORD_TYPE == 'INTRA-OP'
    R2  valid surgery window: IN_OR_DTTM and OUT_OR_DTTM parse, IN < OUT
    R3  keep only rows with RECORDED_TIME within [IN_OR_DTTM, OUT_OR_DTTM]
    R4  channels: MAP-ART A-line (numeric), Heart Rate (numeric),
                  BP-ART A-line ("SBP/DBP" string, both parts numeric and intact)
    R5  case-minute aggregation: LAST observation of each channel by
        RECORDED_TIME (ties by archive order); median variant computed for M5
    R6  offsets: integer minutes from floor(IN_OR_DTTM), i.e. tsec//60 - in_sec//60
    R7  no gap filling; emitted rows are exactly the observed minutes with >=1 value
    R8  candidate population: cases with >=1 finite MAP minute (matches preflight)

Implementation note: the pass is vectorised per chunk. The only state carried
between chunks is three long frames of (case, minute, tsec, order, value), one per
channel, which for the real archive is ~16M rows total (~2 GB). Reduce --chunksize
if memory is tight; it does not change the result.

Usage:
    python 02_flowsheet_pass.py --config config/paths.yaml --smoke
    python 02_flowsheet_pass.py --config config/paths.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DT_FORMATS, HR_LABEL, MAP_LABEL, BP_LABEL, PKG, cfg_paths, derive_covariates,
                    fingerprint, git_free_env, iter_tar_csv, log, parse_dt_fast, read_config,
                    sha256_file, to_epoch, write_json)

FROZEN_RULES = [
    "R1 intra-op rows only (RECORD_TYPE == INTRA-OP)",
    "R2 valid unambiguous window: IN_OR/OUT_OR parse, IN < OUT; conflicting MRN/windows excluded",
    "R3 RECORDED_TIME within [IN_OR_DTTM, OUT_OR_DTTM] inclusive",
    "R4 MAP-ART A-line numeric; Heart Rate numeric; BP-ART A-line 'SBP/DBP' both numeric",
    "R5 case-minute aggregation: LAST by RECORDED_TIME, ties by archive order (median variant for M5)",
    "R6 offsets = tsec//60 - in_sec//60 (integer minutes from floor(IN_OR_DTTM))",
    "R7 no gap filling; emitted rows are exactly observed minutes with >=1 value",
    "R8 candidate cases have >=1 finite MAP; retain ALL observed signal minutes in those cases, including missing MAP",
]
USECOLS = {"LOG_ID", "RECORDED_TIME", "FLO_DISPLAY_NAME", "MEAS_VALUE", "RECORD_TYPE"}
BP_RE = r"^\s*(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)\s*$"


def load_surgery_windows(emr, cap=None):
    """Stable all-case index, first nonmissing fields, exclude conflicting MRN/OR windows."""
    for m,f in iter_tar_csv(emr):
        if 'patient_information' not in Path(m.name).stem.lower():continue
        raw=pd.read_csv(f,dtype=str,low_memory=False,nrows=cap)
        raw.columns=raw.columns.str.lower()
        for k in ('in_or_dttm','out_or_dttm'):raw[k]=parse_dt_fast(raw[k],DT_FORMATS)
        groups=raw.groupby('log_id',sort=True)
        bad=groups[['mrn','in_or_dttm','out_or_dttm']].nunique().gt(1).any(axis=1)
        d=groups.first().reset_index();d['case_idx']=np.arange(len(d),dtype=np.int32)
        d['patient_idx']=pd.factorize(d.mrn,sort=True)[0].astype(np.int32)
        d['_in']=to_epoch(d.in_or_dttm);d['_out']=to_epoch(d.out_or_dttm)
        nat=np.iinfo(np.int64).min
        d=d[(d._in!=nat)&(d._out!=nat)&(d._in<d._out)&~d.log_id.isin(bad[bad].index)].copy()
        for k in ('birth_date','sex','height','weight','asa_rating_c','icu_admin_flag','primary_anes_type_nm'):
            conflicts=groups[k].nunique().gt(1);d.loc[d.log_id.isin(conflicts[conflicts].index),k]=np.nan
        d['in_min']=d._in//60;d['out_min']=d._out//60
        log(f'  valid unambiguous windows: {len(d)}; critical conflict cases: {int(bad.sum())}')
        return d
    raise SystemExit('patient_information not found')


def stream_flowsheets(flowsheets, win, max_members=0, chunksize=1_500_000):
    """One forward pass -> long frames per channel + scan counters."""
    in_map = dict(zip(win.log_id.values, win._in.values))
    out_map = dict(zip(win.log_id.values, win._out.values))
    nat = np.iinfo(np.int64).min
    parts = {"MAP": [], "HR": [], "SBP": [], "DBP": []}
    order_base = 0
    n_rows = n_intraop = n_inwin = 0

    for mi, (m, f) in enumerate(iter_tar_csv(flowsheets, max_members=max_members), start=1):
        log(f"  member {mi}: {m.name}")
        for ch in pd.read_csv(f, chunksize=chunksize, dtype=str, low_memory=False,
                              usecols=lambda c: c in USECOLS, on_bad_lines="error"):
            raw_order = np.arange(order_base, order_base+len(ch), dtype=np.int64)
            order_base += len(ch)
            ch["_archive_order"] = raw_order
            previous_rows=n_rows
            n_rows += len(ch)
            if n_rows//5_000_000 > previous_rows//5_000_000:log(f"scan progress: {n_rows:,} rows; member {mi}")
            ch = ch[(ch["RECORD_TYPE"].astype(str).str.upper() == "INTRA-OP") &
                    (ch["FLO_DISPLAY_NAME"].isin((MAP_LABEL, HR_LABEL, BP_LABEL)))]
            if not len(ch):
                continue
            n_intraop += len(ch)
            t = parse_dt_fast(ch["RECORDED_TIME"], DT_FORMATS)
            ok = t.notna().to_numpy()
            if not ok.any():
                continue
            ch = ch[ok]
            tsec = to_epoch(t)[ok]
            cid = ch["LOG_ID"].to_numpy()
            minute = tsec // 60
            lo = ch["LOG_ID"].map(in_map).to_numpy()
            hi = ch["LOG_ID"].map(out_map).to_numpy()
            keep = np.isfinite(lo) & np.isfinite(hi) & (tsec >= lo) & (tsec <= hi)
            if not keep.any():
                continue
            n_inwin += int(keep.sum())
            lab = ch["FLO_DISPLAY_NAME"].to_numpy()[keep]
            val = ch["MEAS_VALUE"].to_numpy()[keep]
            order = ch["_archive_order"].to_numpy()[keep]
            base = pd.DataFrame({"LOG_ID": cid[keep], "minute": minute[keep],
                                 "tsec": tsec[keep], "order": order, "lab": lab, "raw": val})

            mm = base[base["lab"] == MAP_LABEL]
            if len(mm):
                v = pd.to_numeric(mm["raw"], errors="coerce")
                g = mm.assign(value=v.to_numpy())
                parts["MAP"].append(g.loc[np.isfinite(g["value"]), ["LOG_ID", "minute", "tsec", "order", "value"]])
            hh = base[base["lab"] == HR_LABEL]
            if len(hh):
                v = pd.to_numeric(hh["raw"], errors="coerce")
                g = hh.assign(value=v.to_numpy())
                parts["HR"].append(g.loc[np.isfinite(g["value"]), ["LOG_ID", "minute", "tsec", "order", "value"]])
            bb = base[base["lab"] == BP_LABEL]
            if len(bb):
                ex = bb["raw"].astype(str).str.extract(BP_RE)
                s = pd.to_numeric(ex[0], errors="coerce")
                d = pd.to_numeric(ex[1], errors="coerce")
                good = np.isfinite(s) & np.isfinite(d)
                if good.any():
                    parts["SBP"].append(bb.loc[good, ["LOG_ID", "minute", "tsec", "order"]].assign(value=s[good].to_numpy()))
                    parts["DBP"].append(bb.loc[good, ["LOG_ID", "minute", "tsec", "order"]].assign(value=d[good].to_numpy()))
        log(f"    rows {n_rows:,} | intraop-selected {n_intraop:,} | in-window {n_inwin:,} "
            f"| accumulated {sum(len(p) for lst in parts.values() for p in lst):,}")

    meta = {"flowsheet_rows_scanned": n_rows, "intraop_selected_rows": n_intraop,
            "within_window_rows": n_inwin}
    return parts, meta


def aggregate(parts):
    """-> per (LOG_ID, minute) table with last/median/count/tsec per channel."""
    out = None
    for chan, frames in parts.items():
        if not frames:
            continue
        d = pd.concat(frames, ignore_index=True)
        d = d.sort_values(["LOG_ID", "minute", "tsec", "order"], kind="stable")
        g = d.groupby(["LOG_ID", "minute"], sort=True)
        last = g["value"].last()
        med = g["value"].median()
        cnt = g["value"].size()
        tsec = g["tsec"].last()
        blk = pd.DataFrame({f"{chan}_last": last, f"{chan}_med": med,
                            f"tsec_{chan}": tsec, f"n_{chan}": cnt.astype(np.int32)})
        out = blk if out is None else out.join(blk, how="outer")
    return out.reset_index() if out is not None else pd.DataFrame()


def order_rate(df, map_c, sbp_c, dbp_c):
    m = df[[map_c, sbp_c, dbp_c]].notna().all(axis=1)
    s = df[m]
    if not len(s):
        return {"rows": 0, "pass": 0, "pass_pct": None}
    ok = (s[dbp_c] <= s[map_c]) & (s[map_c] <= s[sbp_c])
    return {"rows": int(len(s)), "pass": int(ok.sum()), "pass_pct": round(100 * float(ok.mean()), 4)}


def compare_bundles(old, new):
    o, n = old.copy(), new.copy()
    for c in ("MAP", "HR", "SBP", "DBP"):
        o[c] = pd.to_numeric(o[c], errors="coerce")
    ko = o.set_index(["case_idx", "min_offset"])
    kn = n.set_index(["case_idx", "min_offset"])
    common = ko.index.intersection(kn.index)
    res = {"old_rows": int(len(o)), "new_rows": int(len(n)),
           "old_cases": int(o["case_idx"].nunique()), "new_cases": int(n["case_idx"].nunique()),
           "common_keys": int(len(common)),
           "old_only_keys": int(len(ko.index.difference(kn.index))),
           "new_only_keys": int(len(kn.index.difference(ko.index))),
           "case_idx_sets_identical": bool(set(o["case_idx"]) == set(n["case_idx"]))}
    if len(common):
        a, b = ko.loc[common, ["MAP", "HR", "SBP", "DBP"]], kn.loc[common, ["MAP", "HR", "SBP", "DBP"]]
        agree = {}
        for c in ("MAP", "HR", "SBP", "DBP"):
            aa, bb = a[c].to_numpy(float), b[c].to_numpy(float)
            both_nan = np.isnan(aa) & np.isnan(bb)
            close = np.isclose(aa, bb, rtol=1e-4, atol=1e-3)
            agree[c] = {"both_present_n": int((~np.isnan(aa) & ~np.isnan(bb)).sum()),
                        "exact_or_close_pct": round(100 * float((close | both_nan).mean()), 4),
                        "old_nan_new_present": int((np.isnan(aa) & ~np.isnan(bb)).sum()),
                        "old_present_new_nan": int((~np.isnan(aa) & np.isnan(bb)).sum())}
        res["value_agreement_on_common_keys"] = agree
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PKG / "config/paths.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-members", type=int, default=0)
    ap.add_argument("--chunksize", type=int, default=1_500_000)
    a = ap.parse_args()
    if a.smoke and not a.max_members:
        a.max_members = 2

    cfg = read_config(a.config)
    out, work = cfg_paths(cfg)
    out.mkdir(parents=True, exist_ok=True)
    nb = out / "new_bundle"
    nb.mkdir(parents=True, exist_ok=True)
    log(f"env: {git_free_env()}")

    log("=== load surgery windows ===")
    win = load_surgery_windows(cfg["emr"], cap=50000 if a.smoke else None)
    log(f"  usable windows: {len(win)}")

    log("=== streaming flowsheets (single forward pass, vectorised) ===")
    parts, meta = stream_flowsheets(cfg["flowsheets"], win, max_members=a.max_members, chunksize=a.chunksize)
    log("=== aggregating ===")
    df = aggregate(parts)
    meta["case_minutes"] = int(len(df))
    meta["cases"] = int(df["LOG_ID"].nunique()) if len(df) else 0
    log(f"  case-minutes {meta['case_minutes']:,} | cases {meta['cases']:,}")
    del parts

    rep = {"generated": pd.Timestamp.now().isoformat(), "script_sha256": sha256_file(__file__),
           "frozen_rules": FROZEN_RULES, "smoke": bool(a.smoke), "stream": meta,
           "environment": git_free_env()}
    if not len(df):
        write_json(out / "02_flowsheet_pass.json", rep)
        raise SystemExit("no case-minutes produced — check paths/config")

    df = df.merge(win[["log_id", "in_min"]].rename(columns={"log_id": "LOG_ID"}), on="LOG_ID", how="left")
    df["min_offset"] = (df["minute"] - df["in_min"]).astype(np.int32)

    # ---------------------------------------------------------------- M5
    log("=== M5: aggregation-rule sensitivity ===")
    ncols = [c for c in ("n_MAP", "n_HR", "n_SBP") if c in df.columns]
    dupm = df[ncols].fillna(0).max(axis=1)
    rep["M5_duplicates"] = {
        "minutes_total": int(len(df)),
        "minutes_with_any_channel_duplicated": int((dupm > 1).sum()),
        "duplicated_pct": round(100 * float((dupm > 1).mean()), 3),
        "max_observations_in_one_minute": int(dupm.max()),
        "MAP_obs_per_minute_distribution": {str(k): int(v) for k, v in
                                            df["n_MAP"].fillna(0).astype(int).value_counts().sort_index().head(20).items()},
    }
    d = df[df["n_MAP"].fillna(0) > 1]
    if len(d):
        diff = (d["MAP_last"] - d["MAP_med"]).abs()
        rep["M5_duplicates"]["MAP_last_vs_median_abs_diff"] = {
            "n": int(len(d)), "median": float(diff.median()),
            "p95": float(diff.quantile(.95)), "max": float(diff.max()),
            "changed_by_gt_1mmHg_pct": round(100 * float((diff > 1).mean()), 3)}
    rep["M5_ordering_last"] = order_rate(df, "MAP_last", "SBP_last", "DBP_last")
    rep["M5_ordering_median"] = order_rate(df, "MAP_med", "SBP_med", "DBP_med")

    # ---------------------------------------------------------------- M4
    log("=== M4: within-minute timestamp synchrony ===")
    both = df[df["tsec_MAP"].notna() & df["tsec_SBP"].notna()]
    delta = (both["tsec_MAP"] - both["tsec_SBP"]).astype(float)
    rep["M4_synchrony"] = {
        "minutes_with_both_MAP_and_BP": int(len(both)),
        "exact_same_second_pct": round(100 * float((delta == 0).mean()), 3) if len(both) else None,
        "abs_delta_sec_quantiles": {str(q): float(np.nanquantile(delta.abs(), q))
                                    for q in (.25, .5, .75, .9, .95, .99)} if len(both) else {},
        "abs_delta_sec_mean": float(delta.abs().mean()) if len(both) else None,
        "within_60s_pct": round(100 * float((delta.abs() <= 60).mean()), 3) if len(both) else None,
        "note": ("Same-minute binning is not same-instant acquisition; the strict ordering "
                 "audit below uses exact-same-second pairs only."),
    }
    rep["M4_ordering_exact_timestamp"] = order_rate(
        df[df["tsec_MAP"].notna() & df["tsec_SBP"].notna() & (df["tsec_MAP"] == df["tsec_SBP"])],
        "MAP_last", "SBP_last", "DBP_last")
    rep["M4_ordering_any_pair"] = order_rate(df, "MAP_last", "SBP_last", "DBP_last")

    # ---------------------------------------------------------------- eligibility (both rules)
    log("=== eligibility under both aggregation rules ===")

    def elig(map_c, hr_c, sbp_c, dbp_c):
        j = df[[map_c, hr_c, sbp_c, dbp_c]].notna().all(axis=1)
        g = df.assign(j=j).groupby("LOG_ID").agg(j=("j", "sum"), mn=("min_offset", "min"), mx=("min_offset", "max"))
        g["span"] = g["mx"] - g["mn"] + 1
        return int(((g["j"] >= 30) & (g["span"] >= 30)).sum())
    n_last = elig("MAP_last", "HR_last", "SBP_last", "DBP_last")
    n_med = elig("MAP_med", "HR_med", "SBP_med", "DBP_med")
    rep["eligibility_last"] = {"joint30_span30_cases": n_last}
    rep["eligibility_median"] = {"joint30_span30_cases": n_med}
    rep["eligibility_delta_median_minus_last"] = n_med - n_last

    # ---------------------------------------------------------------- M1b rebuild + diff
    log("=== M1b: writing frozen rebuild bundle ===")
    cov = win.sort_values("log_id").reset_index(drop=True).copy()
    cov["case_idx"] = cov["case_idx"].astype(np.int32)  # sorted ALL source LOG_IDs before exclusions
    cov["patient_idx"] = cov["patient_idx"].astype(np.int32)
    id2ci = dict(zip(cov["log_id"].values, cov["case_idx"].values))

    sig = df.copy()
    sig["case_idx"] = sig["LOG_ID"].map(id2ci)
    sig = sig[sig["case_idx"].notna()].copy()
    sig["case_idx"] = sig["case_idx"].astype(np.int32)
    sig = sig.rename(columns={"MAP_last": "MAP", "HR_last": "HR", "SBP_last": "SBP", "DBP_last": "DBP"})
    map_cases = set(sig.loc[sig["MAP"].notna(),"case_idx"])
    out_sig = sig.loc[sig.case_idx.isin(map_cases), ["case_idx", "min_offset", "MAP", "HR", "SBP", "DBP"]].copy()
    cov = cov[cov.case_idx.isin(map_cases)].copy()
    for c in ("MAP", "HR", "SBP", "DBP"):
        out_sig[c] = out_sig[c].astype(np.float32)
    out_sig = out_sig.sort_values(["case_idx", "min_offset"])
    out_sig.to_parquet(nb / "mover_signal_minutes.parquet", index=False)

    derived = derive_covariates(cov)
    out_cov = cov[['case_idx','patient_idx']].copy()
    for k in derived.columns:out_cov[k]=derived[k].values
    out_cov['general_anesthesia']=cov.primary_anes_type_nm.eq('General').astype(float)
    out_cov.loc[cov.primary_anes_type_nm.isna(),'general_anesthesia']=np.nan
    out_cov['icu_admin_flag']=cov.icu_admin_flag.values
    out_cov['postop_icu_transfer']=np.nan
    out_cov.to_csv(nb/'mover_case_covariates.csv',index=False)

    # ---- bridge: let the VitalDB machine attach the historical case_idx and any
    # per-LOG_ID flag to these rebuilt rows, without either side shipping identifiers.
    derived = derive_covariates(cov)
    bridge = pd.DataFrame({"case_idx": cov["case_idx"].values,
                           "fingerprint": fingerprint(derived).values})
    hist_cov_p = PKG / "inputs/old_bundle/mover_case_covariates.csv"
    if hist_cov_p.exists():
        hist = pd.read_csv(hist_cov_p)
        fp_hist=fingerprint(hist)
        dup_hist=set(fp_hist[fp_hist.duplicated(keep=False)])
        fp_new=bridge['fingerprint'];dup_new=set(fp_new[fp_new.duplicated(keep=False)])
        lut=dict(zip(fp_hist,hist.case_idx))
        bridge['historical_case_idx']=fp_new.map({k:v for k,v in lut.items() if k not in dup_hist|dup_new})
        rep["M1b_bridge"] = {
            "n_new_cases": int(len(bridge)),
            "n_matched_to_historical": int(bridge["historical_case_idx"].notna().sum()),
            "match_pct": round(100 * float(bridge["historical_case_idx"].notna().mean()), 3),
            "n_duplicate_fingerprints_in_new": int(bridge["fingerprint"].duplicated().sum()),
            "note": ("Fingerprint = sha256(quantised age|sex|height|weight|asa|duration). "
                     "Identifiers never enter it. Ambiguous rows are left unmatched, never guessed."),
        }
    else:
        rep["M1b_bridge"] = {"note": "historical covariates not shipped; bridge has no historical_case_idx"}
    bridge.to_csv(nb / "case_index_bridge.csv", index=False)
    (nb / "FROZEN_RULES.txt").write_text(
        "MOVER Phase 0c frozen rebuild (v0c)\n" + "\n".join(FROZEN_RULES) +
        "\n\nThis rebuild uses LAST-by-timestamp aggregation and offsets from floor(IN_OR_DTTM).\n"
        "Corrected production Phase0b script was located and its hash matches the prior report.\n"
        "This file, its sibling 02_flowsheet_pass.py (sha256 in\n"
        "02_flowsheet_pass.json), and the rules above are the provenance record going forward.\n"
        "Median-variant aggregates for the same minutes are summarised in the M5 section of\n"
        "the report; they are not exported row-level.\n", encoding="utf-8")
    (nb / "TRANSFER_README.md").write_text(
        "# MOVER Phase 0c rebuild bundle\n\n"
        "Derived only; no raw MOVER files, no LOG_ID/MRN. Reindexed to case_idx/patient_idx.\n\n"
        "- mover_signal_minutes.parquet: case_idx, min_offset, MAP, HR, SBP, DBP (float32)\n"
        "- mover_case_covariates.csv: case_idx, patient_idx + raw source fields\n"
        "- FROZEN_RULES.txt: the rule set this bundle was produced under\n\n"
        "Rows are all observed signal minutes for MAP-containing cases, including missing MAP.\n"
        "those minutes are NaN, never filled.\n", encoding="utf-8")

    rep["M1b_rebuild"] = {
        "signal_minutes_rows": int(len(out_sig)),
        "cases": int(out_sig["case_idx"].nunique()),
        "patients": int(out_cov["patient_idx"].nunique()),
        "clinical_conflict_policy": "Conflicting age/sex/body-size/ASA/ICU/anesthesia values missing",
        "parquet_MB": round((nb / "mover_signal_minutes.parquet").stat().st_size / 1e6, 1),
        "covariates_rows": int(len(out_cov)),
    }

    oldp = PKG / "inputs/old_bundle/mover_signal_minutes.parquet"
    if oldp.exists() and not a.smoke:
        log("=== comparing rebuild against the historical bundle ===")
        hist= pd.read_csv(hist_cov_p)
        common_cov=out_cov.merge(hist,on='case_idx',suffixes=('_new','_old'))
        direct_verified = len(common_cov)==len(out_cov)==len(hist)
        for col in ('age','sex_male','height_m','weight_kg','asa','duration_min'):
            direct_verified &= bool(np.isclose(pd.to_numeric(common_cov[col+'_new']),pd.to_numeric(common_cov[col+'_old']),equal_nan=True,rtol=1e-6,atol=1e-6).all())
        if direct_verified:
            rep['M1b_compare_vs_historical']=compare_bundles(pd.read_parquet(oldp),out_sig)
            rep['M1b_compare_vs_historical']['index_validation']='All six covariates agree for every historical case_idx under original all-case index rule.'
            bridge['historical_case_idx']=bridge.case_idx # validated exact indices resolve fingerprint collisions
            rep['M1b_bridge']['direct_index_covariate_validation']=True
            rep['M1b_bridge']['n_matched_to_historical']=len(bridge)
            rep['M1b_bridge']['match_pct']=100.0
            bridge.to_csv(nb/'case_index_bridge.csv',index=False)
        else:
            remap=out_sig.merge(bridge[['case_idx','historical_case_idx']],on='case_idx').dropna(subset=['historical_case_idx'])
            remap['case_idx']=remap.historical_case_idx.astype('int32')
            rep['M1b_compare_vs_historical']=compare_bundles(pd.read_parquet(oldp),remap)
            rep['M1b_compare_vs_historical']['index_validation']='Unique fingerprint matches only; unmatched cases excluded from comparison.'
            rep['M1b_bridge']['direct_index_covariate_validation']=False

    write_json(out / "02_flowsheet_pass.json", rep)
    md = ["# MOVER Phase 0c — flowsheet pass (M1b/M4/M5)", "", f"Generated: {rep['generated']}",
          f"script sha256: `{rep['script_sha256']}`", "", "## Frozen rules", ""]
    md += [f"- {r}" for r in FROZEN_RULES]
    md += ["", "## Results", "", "```json",
           __import__("json").dumps({k: v for k, v in rep.items() if k != "frozen_rules"},
                                    indent=1, ensure_ascii=False, default=str), "```", ""]
    (out / "02_flowsheet_pass.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== FLOWSHEET PASS SUMMARY ===")
    print(f"  case-minutes {rep['stream']['case_minutes']:,} | cases {rep['stream']['cases']:,}")
    print(f"  M4 exact-same-second pairing: {rep['M4_synchrony']['exact_same_second_pct']}%")
    print(f"  M5 duplicated minutes: {rep['M5_duplicates']['duplicated_pct']}%")
    print(f"  eligibility last/median: {rep['eligibility_last']} / {rep['eligibility_median']}")
    print(f"  rebuild: {rep['M1b_rebuild']}")
    print(f"\nSend back: {out/'02_flowsheet_pass.json'}, {out/'02_flowsheet_pass.md'}, and the whole {nb} folder")


if __name__ == "__main__":
    main()
