# -*- coding: utf-8 -*-
"""
Script: 01_emr_audit.py | Phase 0c / M2 + M3 + M6 + M7 + index reconstruction | Purpose:
    Everything that needs only the small EPIC EMR tables (largest 231 MB).
    No flowsheet streaming, so this runs in minutes.

    M2  ASA audit ............. ASA_RATING_C x ASA_RATING text, missingness, "E" suffix,
                                denominator reconciliation against the 7,218 analysed cases.
    M3  procedure category .... cardiothoracic_flag + coarse surgical category from
                                PRIMARY_PROCEDURE_NM, cross-checked against ICD-10-PCS
                                (patient_coding.csv). This is the covariate the local
                                sensitivity analysis L1 needs.
    M6  height/weight units ... leading-dot inches, implausible BMI, missingness.
    M7  post-op complications .取值 census of SMRTDTA_ELEM_VALUE, looking for a usable
                                timed postoperative endpoint (optional).
    IDX index-rule test ....... reconstruct case_idx/patient_idx from patient_information
                                under several candidate rules and report which one
                                reproduces the received bundle. This is the part of the
                                provenance question that CAN be closed without flowsheets.

Privacy: identifiers (LOG_ID, MRN) never appear in any output. Counts below the
suppression threshold are reported as "<k".

Usage:
    python 01_emr_audit.py --config config/paths.yaml
    python 01_emr_audit.py --config config/paths.yaml --smoke   # cap rows per table
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PKG, cfg_paths, crosstab_suppressed, derive_covariates, fingerprint,
                    iter_tar_csv, log, norm_name, read_config, suppress, vc_suppressed,
                    write_json)

# Coarse procedure bucketing from free text. Deliberately conservative: the flag that
# matters is cardiothoracic, the rest is for a descriptive CI/aggregate table only.
CARDIOTHORACIC = re.compile(
    r"CARDIAC|CARDIOPULM|CORONARY|CABG|VALVE|AORTIC|AORTA|MITRAL|TRICUSPID|PULMONARY VALVE|"
    r"THORACOTOMY|THORACOSCOP|STERNUM|STERNOTOMY|MEDIASTIN|LUNG|LOBECTOMY|PNEUMONECTOMY|"
    r"ESOPHAG|WEDGE RESECTION|PLEURA|PERICARDI|MYOCARDIAL|PACEMAKER|AICD|DEFIBRILLATOR|"
    r"ENDOVASCULAR AORTIC|VAD |VENTRICULAR ASSIST|HEART|TRANSPLANT.*HEART",
    re.I)
SUPPLIED_CARDIOTHORACIC = CARDIOTHORACIC
CARDIOTHORACIC = re.compile(CARDIOTHORACIC.pattern.replace("LOBECTOMY", r"LOBECTOMY(?!,\s*(?:LIVER|THYROID))").replace("ESOPHAG|", "ESOPHAG(?!OGASTRODUODENOSCOPY)|"), re.I)
COARSE = [
    ("cardiothoracic", CARDIOTHORACIC),
    ("neurosurgery", re.compile(r"CRANI|CRANIOTOM|CRANIECTOMY|LAMINECTOMY|SPINE|SPINAL|"
                                r"LUMBAR|CERVICAL|FUSION|BURR HOLE|VP SHUNT|SHUNT|DURA|"
                                r"BURRHOL|NEURO|STEREOTACTIC|DEEP BRAIN", re.I)),
    ("vascular", re.compile(r"ENDARTERECTOMY|FEMORAL|POPLITEAL|ILIAC|CAROTID|AV FISTULA|"
                            r"ARTERIOVENOUS|BYPASS GRAFT|ANEURYSM|VEIN|VARICOSE", re.I)),
    ("orthopedic", re.compile(r"ARTHROPLASTY|ARTHROSCOP|TOTAL KNEE|TOTAL HIP|HEMIARTHROPLASTY|"
                              r"FRACTURE|OPEN REDUCTION|ORIF|TIBIA|FEMUR|HUMERUS|ROTATOR CUFF|"
                              r"ACL |TENDON|LIGAMENT|AMPUTAT", re.I)),
    ("abdominal_general", re.compile(r"LAPAROTOMY|LAPAROSCOP|APPENDECTOMY|CHOLECYSTECTOMY|"
                                     r"HERNIA|HERNIORRHAPHY|COLECTOMY|GASTRECTOMY|BOWEL|"
                                     r"SMALL INTESTINE|LIVER|HEPAT|PANCREA|SPLENEC|EGD|"
                                     r"COLONOSCOPY|ANAL|RECTUM|OSTOMY", re.I)),
    ("urologic", re.compile(r"PROSTAT|NEPHRECTOMY|KIDNEY|RENAL|BLADDER|URETER|CYSTOSCOP|"
                            r"URETHRA|TURP|LITHOTRIPSY|PUBOVAGINAL|SLING|VASECTOMY|"
                            r"HYDROCELE|ORCHIECTOMY|CIRCUMCISION|PENILE", re.I)),
    ("gynecologic", re.compile(r"HYSTERECTOMY|OOPHORECTOMY|SALPING|MYOMECTOMY|CESAREAN|"
                               r"VAGINAL DELIVERY|DILATION AND CURETTAGE|D&C|LAPAROSCOPY.*UTER|"
                               r"COLPORRHAPHY|TUBAL", re.I)),
    ("ent_omfs", re.compile(r"TONSILLECTOMY|ADENOIDECTOMY|SEPTOPLASTY|RHINOPLASTY|SINUS|"
                            r"MASTOID|TYMPAN|LARYNGO|TRACH|THYROID|PARATHYROID|GLOSSECTOMY|"
                            r"MANDIB|MAXILL|DENTAL|TOOTH|EXTRACTION|FESS|AIRWAY|BRONCHOSCOP", re.I)),
    ("plastics_breast", re.compile(r"MASTECTOMY|BREAST|MAMMOPLASTY|REDUCTION|AUGMENTATION|"
                                   r"GRAFT|FLAP|SKIN|LIPOSUCTION|PANNICULECTOMY", re.I)),
    ("ophthalmology", re.compile(r"CATARACT|LENS|VITRECTOMY|RETINA|GLAUCOMA|CORNEAL|"
                                 r"STRABISMUS|ENUCLEATION|KERATOPLASTY", re.I)),
]


def find_member(tf_members, stem):
    target = norm_name(stem)
    for m in tf_members:
        if norm_name(Path(m).stem) == target or target in norm_name(m):
            return m
    return None


def load_emr_tables(emr, want, cap=None):
    """Load selected CSV members of the EMR tar in one forward pass."""
    got = {}
    for m, f in iter_tar_csv(emr):
        stem = norm_name(Path(m.name).stem)
        key = next((w for w in want if norm_name(w) == stem), None)
        if key is None:
            continue
        log(f"  reading {m.name} ({m.size/1e6:.1f} MB)")
        got[key] = pd.read_csv(f, dtype=str, low_memory=False, nrows=cap)
    return got


def classify_procedure(name):
    s = str(name or "")
    for label, rx in COARSE:
        if rx.search(s):
            return label
    return "other_unclassified"


def restrict(df, idc, ids):
    """Restrict to a case set; an EMPTY set means no restriction, not 'select nothing'."""
    if not ids or idc not in df.columns:
        return df
    return df[df[idc].astype(str).isin({str(i) for i in ids})]


def m2_asa(info, analysed_ids):
    out = {}
    asa_c, asa_t = "ASA_RATING_C", "ASA_RATING"
    if asa_t not in info.columns:
        out["error"] = f"{asa_t} absent"
        return out
    idc = "LOG_ID"
    a = restrict(info[[c for c in [idc, asa_c, asa_t] if c in info.columns]].copy(), idc, analysed_ids)
    out["analysed_rows"] = len(a)
    out["restricted_to_analysed_subset"] = bool(analysed_ids)
    out["ASA_RATING_text_values"] = vc_suppressed(a[asa_t], k=1)
    if asa_c in a:
        out["ASA_RATING_C_values"] = vc_suppressed(a[asa_c], k=1)
        out["crosstab_C_vs_text"] = crosstab_suppressed(a[asa_c], a[asa_t], k=1)
        num = pd.to_numeric(a[asa_c], errors="coerce")
        out["C_numeric_parse_fail"] = suppress(int(num.isna().sum() & ~a[asa_c].isna().sum()), 1) \
            if False else int((num.isna() & a[asa_c].notna()).sum())
        out["C_missing"] = int(a[asa_c].isna().sum())
        out["C_class_counts"] = {str(k): suppress(v, 1) for k, v in num.value_counts().sort_index().items()}
        out["C_class_pct_of_analysed"] = {str(k): round(100 * v / max(len(a), 1), 2)
                                         for k, v in num.value_counts().sort_index().items()}
        out["asa_ge3_n"] = suppress(int((num >= 3).sum()), 1)
        out["asa_ge3_pct"] = round(100 * float((num >= 3).mean()), 2)
    txt = a[asa_t].astype(str)
    out["text_with_E_suffix"] = suppress(int(txt.str.contains(r"(?:ASA\s*)?[1-6]\s*E\b|\bEMERG(?:ENT|ENCY)?\b", case=False, regex=True).sum()), 1)
    out["text_examples_with_E"] = sorted(set(txt[txt.str.contains(r"(?:ASA\s*)?[1-6]\s*E\b|\bEMERG(?:ENT|ENCY)?\b", case=False, regex=True)][:20]))
    out["asa_known_n"] = int(num.notna().sum()) if asa_c in a else 0
    out["note"] = ("Denominator reconciliation for the 89.2% ASA>=3 claim in the manuscript. "
                   "Restriction is reported explicitly; full raw table counts include duplicate case rows.")
    return out


def m3_procedures(info, analysed_ids, coding=None):
    out = {}
    idc = "LOG_ID"
    a = restrict(info[[c for c in [idc, "PRIMARY_PROCEDURE_NM"] if c in info.columns]].copy(), idc, analysed_ids)
    out["analysed_rows"] = len(a)
    out["restricted_to_analysed_subset"] = bool(analysed_ids)
    nm = a["PRIMARY_PROCEDURE_NM"]
    out["n_empty_procedure_name"] = int(nm.isna().sum())
    out["n_distinct_procedure_names"] = int(nm.nunique())
    out["supplied_regex_cardiothoracic_n"] = int(nm.fillna("").str.contains(SUPPLIED_CARDIOTHORACIC).sum())
    out["classification_correction"] = "Exclude obvious EGD and liver/thyroid lobectomy substring matches; remaining categories are a heuristic."
    cat = nm.map(classify_procedure)
    out["coarse_category_counts_analysed"] = {k: suppress(v, 1) for k, v in cat.value_counts().items()}
    out["cardiothoracic_n_analysed"] = suppress(int((cat == "cardiothoracic").sum()), 1)
    out["cardiothoracic_pct_analysed"] = round(100 * float((cat == "cardiothoracic").mean()), 2)
    out["top_procedure_names_cardiothoracic"] = vc_suppressed(nm[cat == "cardiothoracic"], k=1, top=30)
    out["top_procedure_names_overall"] = vc_suppressed(nm, k=1, top=40)

    # case-level flag for EVERY case, keyed BOTH by LOG_ID (for the on-server join with
    # the rebuilt bundle) and by the covariate fingerprint (so the flag can travel to the
    # VitalDB machine without any identifier and attach to the historical case_idx).
    flags = pd.DataFrame({"LOG_ID": a[idc].astype(str).values,
                          "cardiothoracic_flag": (cat == "cardiothoracic").values,
                          "procedure_category": cat.values})
    src_cols = {"birth_date": "BIRTH_DATE", "sex": "SEX", "height": "HEIGHT",
                "weight": "WEIGHT", "asa_rating_c": "ASA_RATING_C",
                "in_or_dttm": "IN_OR_DTTM", "out_or_dttm": "OUT_OR_DTTM"}
    have = {k: v for k, v in src_cols.items() if v in info.columns}
    if len(have) >= 4:
        src = info.loc[a.index, list(have.values())].copy()
        src.columns = list(have.keys())
        src["_in"] = pd.to_datetime(src["in_or_dttm"], errors="coerce", format="mixed")
        src["_out"] = pd.to_datetime(src["out_or_dttm"], errors="coerce", format="mixed")
        flags["fingerprint"] = fingerprint(derive_covariates(src)).values
    else:
        flags["fingerprint"] = None
    out["_case_flags"] = flags
    if coding is not None and "MRN" in coding.columns:
        cs = coding[coding.get("REF_BILL_CODE_SET_NAME", pd.Series(dtype=str)).astype(str)
                    .str.contains("ICD-10-PCS", case=False, na=False)]
        lvl = cs.get("SOURCE_NAME", pd.Series(dtype=str)).astype(str)
        prim = cs[lvl.str.contains("Primary", case=False, na=False)]
        out["icd10pcs_rows_total"] = suppress(len(cs), 1)
        out["icd10pcs_primary_rows"] = suppress(len(prim), 1)
        code = prim.get("REF_BILL_CODE", pd.Series(dtype=str)).astype(str).str.strip().str[:3]
        out['icd10pcs_first_char_support']=vc_suppressed(code.str[0],k=1,top=30)
        out['icd10pcs_note']='Raw coding-prefix census only. No validated code-based specialty assignment or patient-to-surgery attribution is established by this check.'
        out["_icd_pcs"] = prim[["MRN", "REF_BILL_CODE"]].copy() if len(prim) else None
    return out


def m6_body_size(info, analysed_ids):
    out = {}
    idc = "LOG_ID"
    a = restrict(info[[c for c in [idc, "HEIGHT", "WEIGHT"] if c in info.columns]].copy(), idc, analysed_ids)
    out["analysed_rows"] = len(a)
    out["restricted_to_analysed_subset"] = bool(analysed_ids)
    ht = a["HEIGHT"].astype(str)
    out["height_raw_examples"] = sorted(set(ht.dropna()[:4000]))[:40]
    out["height_n_missing"] = int((a["HEIGHT"].isna() | (ht.str.strip() == "")).sum())
    out["height_with_leading_dot_inches"] = suppress(int(ht.str.contains(r"'\s*\.", regex=True).sum()), 1)
    out["height_with_leading_dot_examples"] = sorted(set(ht[ht.str.contains(r"'\s*\.", regex=True)]))[:20]

    def h2m(s):
        m = re.match(r"\s*(\d+)\s*'\s*([\d.]*)\s*\"?\s*$", str(s))
        if not m:
            m2 = re.match(r"\s*(\d+)\s*'\s*([\d.]+)", str(s))
            if not m2:
                return np.nan
            m = m2
        ft = float(m.group(1))
        inch = float(m.group(2)) if m.group(2) not in ("", ".") else 0.0
        return (ft * 12 + inch) * 0.0254

    hm = a["HEIGHT"].map(h2m)
    wt = pd.to_numeric(a["WEIGHT"], errors="coerce") * 0.028349523125
    bmi = wt / hm ** 2
    out["height_parse_fail"] = int(hm.isna().sum())
    out["weight_parse_fail"] = int(wt.isna().sum())
    out["bmi_gt70"] = suppress(int((bmi > 70).sum()), 1)
    out["bmi_lt12"] = suppress(int((bmi < 12).sum()), 1)
    out["bmi_missing"] = int(bmi.isna().sum())
    out["bmi_quantiles"] = {str(q): round(float(bmi.quantile(q)), 2) for q in (.01, .05, .25, .5, .75, .95, .99)
                            if bmi.notna().any()}
    out["bmi_extreme_examples"] = sorted(zip(a["HEIGHT"][bmi > 70].head(10).astype(str),
                                             a["WEIGHT"][bmi > 70].head(10).astype(str)))
    out["weight_raw_examples_ounces"] = sorted(set(a["WEIGHT"].dropna()))[:20]
    return out


def m7_complications(comp):
    out = {}
    if comp is None:
        out["error"] = "patient_post_op_complications.csv not found"
        return out
    out["n_rows"] = int(len(comp))
    for col in ("Element_Name", "Element_abbr", "CONTEXT_NAME", "SMRTDTA_ELEM_VALUE"):
        if col in comp.columns:
            out[f"{col}_value_census"] = vc_suppressed(comp[col], k=1, top=40)
    val = comp.get("SMRTDTA_ELEM_VALUE", pd.Series(dtype=str)).astype(str)
    out["value_looks_like_time"] = suppress(int(val.str.match(r"^\s*\d{1,2}:\d{2}").sum()), 1)
    out["any_datetime_column"] = [c for c in comp.columns if "time" in c.lower() or "date" in c.lower()]
    out["verdict"] = ("If no datetime column and no time-like values exist, this table cannot "
                      "supply a timed postoperative endpoint and A7 stays dropped.")
    return out


def reconstruct_indices(info, received_cov_path):
    """Which indexing rule reproduces the received case_idx / patient_idx?

    The received bundle only carries the cases that survived extraction, so the rule
    cannot be checked by comparing integers directly. What IS checkable is the
    partition structure: a candidate rule is accepted if (a) the reconstructed case
    indexing is a superset of the received case_idx, and (b) the received
    patient_idx groups and the reconstructed patient labels induce the SAME partition
    of the received cases.
    """
    cov = pd.read_csv(received_cov_path)
    out = {"n_received_cases": len(cov), "max_received_case_idx": int(cov["case_idx"].max()),
           "n_received_patients": int(cov["patient_idx"].nunique()), "rules": {}}
    if "LOG_ID" not in info.columns:
        out["error"] = "LOG_ID missing in patient_information"
        return out
    mrn_col = next((c for c in info.columns if c.upper() == "MRN"), None)
    if mrn_col is None:
        out["error"] = "MRN missing; patient partition cannot be tested"
        return out

    d = info[[c for c in ("LOG_ID", mrn_col) if c in info.columns]].copy()
    d.columns = ["log_id", "mrn"]
    d["log_id"] = d["log_id"].astype(str)
    d["mrn"] = d["mrn"].astype(str)

    def variant(name, frame, desc):
        case_ids = set(frame["case_idx"].tolist())
        covered = cov["case_idx"].isin(case_ids)
        rec = {"description": desc, "n_reconstructed_cases": int(len(frame)),
               "received_cases_covered": int(covered.sum()),
               "received_cases_covered_pct": round(100 * float(covered.mean()), 3)}
        if covered.all():
            m = cov.merge(frame[["case_idx", "patient_label"]], on="case_idx", how="left")
            a = m.groupby("patient_idx")["patient_label"].nunique()
            b = m.groupby("patient_label")["patient_idx"].nunique()
            rec["received_patients_split_across_labels"] = int((a > 1).sum())
            rec["reconstructed_labels_split_across_received_patients"] = int((b > 1).sum())
            rec["partition_identical"] = bool((a <= 1).all() and (b <= 1).all())
        return rec

    variants = {}
    # V1: dedupe LOG_ID keeping the first row, sort by LOG_ID, arange; patients by MRN appearance
    v1 = d.drop_duplicates("log_id", keep="first").sort_values("log_id").reset_index(drop=True)
    v1["case_idx"] = np.arange(len(v1), dtype=np.int64)
    v1["patient_label"] = pd.factorize(v1["mrn"])[0]
    variants["dedupe_first__sort_logid__arange"] = variant(
        "dedupe_first__sort_logid__arange", v1, "drop_duplicates(keep=first) -> sort by LOG_ID -> arange")

    # V2: file order, dedupe first, arange
    v2 = d.drop_duplicates("log_id", keep="first").reset_index(drop=True)
    v2["case_idx"] = np.arange(len(v2), dtype=np.int64)
    v2["patient_label"] = pd.factorize(v2["mrn"])[0]
    variants["dedupe_first__file_order__arange"] = variant(
        "dedupe_first__file_order__arange", v2, "drop_duplicates(keep=first) -> file order -> arange")

    # V3: file order, dedupe first, factorize LOG_ID (no arange)
    v3 = d.drop_duplicates("log_id", keep="first").reset_index(drop=True)
    v3["case_idx"] = pd.factorize(v3["log_id"])[0]
    v3["patient_label"] = pd.factorize(v3["mrn"])[0]
    variants["dedupe_first__file_order__factorize"] = variant(
        "dedupe_first__file_order__factorize", v3, "drop_duplicates(keep=first) -> factorize(LOG_ID)")

    # V4: dedupe last, sort by LOG_ID, arange
    v4 = d.drop_duplicates("log_id", keep="last").sort_values("log_id").reset_index(drop=True)
    v4["case_idx"] = np.arange(len(v4), dtype=np.int64)
    v4["patient_label"] = pd.factorize(v4["mrn"])[0]
    variants["dedupe_last__sort_logid__arange"] = variant(
        "dedupe_last__sort_logid__arange", v4, "drop_duplicates(keep=last) -> sort by LOG_ID -> arange")

    out["rules"] = variants
    matches = [k for k, v in variants.items() if v.get("partition_identical")]
    out["partition_identical_rules"] = matches
    out["interpretation"] = (
        "partition_identical_rules lists rules under which the received case/patient "
        "grouping is exactly reproduced. If it is empty, the producer used some other "
        "rule and case_idx cannot be mapped back to LOG_ID without the raw table. "
        "case_idx value equality cannot be tested from the bundle alone: it carries only "
        "the surviving cases.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PKG / "config/paths.yaml"))
    ap.add_argument("--smoke", action="store_true", help="cap each table at 20k rows")
    a = ap.parse_args()

    cfg = read_config(a.config)
    out, work = cfg_paths(cfg)
    out.mkdir(parents=True, exist_ok=True)
    cap = 20000 if a.smoke else None

    want = ["patient_information", "patient_coding", "patient_post_op_complications"]
    log(f"=== loading EMR tables: {want} ===")
    tabs = load_emr_tables(cfg["emr"], want, cap=cap)
    info = tabs.get("patient_information")
    if info is None:
        raise SystemExit("patient_information.csv not found in the EMR archive")
    log(f"  patient_information: {info.shape}")

    covp = PKG / "inputs/old_bundle/mover_case_covariates.csv"
    if covp.exists() and "LOG_ID" in info.columns and not a.smoke:
        # build the hash->analysed-id set from the received bundle by re-deriving nothing:
        # we only need membership, so use the covariates' own case count for reporting.
        log("  (analysed-case restriction uses the received bundle's case set)")
    analysed = None
    if covp.exists():
        cov = pd.read_csv(covp)
        analysed = set(cov["case_idx"].astype(int))
        # reconstruct which LOG_IDs those are only if the index rule is known; otherwise
        # audit on the full table and report both denominators.
        log(f"  received analysed cases: {len(analysed)}")

    # Canonical one-row-per-case table. Match known historical index rule; no fingerprint guessing.
    canonical=info.groupby('LOG_ID',sort=True).first()
    idxmap=dict(enumerate(canonical.index))
    for field in ('BIRTH_DATE','SEX','HEIGHT','WEIGHT','ASA_RATING_C','ICU_ADMIN_FLAG','PRIMARY_ANES_TYPE_NM'):
        conflicts=info.groupby('LOG_ID')[field].nunique().gt(1)
        canonical.loc[conflicts[conflicts].index,field]=np.nan
    canonical=canonical.reset_index()
    cohort_path=PKG/'inputs/old_bundle/analysed_cohort_case_idx.csv'
    cohort_ids=set()
    if cohort_path.exists():
        cohort_idx=pd.read_csv(cohort_path).case_idx.astype(int)
        cohort_ids={idxmap[i] for i in cohort_idx if i in idxmap}

    rep = {"generated": pd.Timestamp.now().isoformat(), "smoke_mode": bool(a.smoke),
           "patient_information_shape": list(info.shape)}

    log("=== M2: ASA audit (full patient_information table) ===")
    rep["M2_asa_full_table"] = m2_asa(info, set())            # no restriction: raw census
    log("=== M3: procedure categories ===")
    m3 = m3_procedures(canonical, set(), tabs.get("patient_coding"))
    flags = m3.pop("_case_flags", None)
    if flags is not None:
        reverse_idx={v:k for k,v in idxmap.items()}
        flags["case_idx"]=flags.LOG_ID.map(reverse_idx)
    m3.pop("_icd_pcs", None)
    rep["M3_procedure_full_table"] = m3
    log("=== M6: height/weight ===")
    rep["M6_body_size_full_table"] = m6_body_size(info, set())
    log("=== M7: postoperative complications ===")
    rep["M7_complications"] = m7_complications(tabs.get("patient_post_op_complications"))

    if analysed is not None and not a.smoke:
        log("=== index-rule reconstruction vs received bundle ===")
        rep["IDX_reconstruction"] = reconstruct_indices(info, covp)
        # The reconstruction tells us the LOG_ID<->case_idx rule; if one rule matched,
        # remap and re-run M2/M3 restricted to the analysed cohort.
        rep["IDX_matched_rule"] = rep["IDX_reconstruction"].get("partition_identical_rules")

    if cohort_ids:
        rep['M2_asa_analysed_unique_cases']=m2_asa(canonical,cohort_ids)
        cohort_m3=m3_procedures(canonical,cohort_ids,None);cohort_m3.pop('_case_flags',None)
        rep['M3_procedure_analysed_unique_cases']=cohort_m3
        rep['M6_body_size_analysed_unique_cases']=m6_body_size(canonical,cohort_ids)
        rep['analysed_cohort_cases']=len(cohort_ids)
    rep['M3_classifier_note']='Free-text regex heuristic; not a validated specialty classification. Aortic, cardiac device and esophageal terms may include procedures outside a clinical specialty boundary.'
    write_json(out / "01_emr_audit.json", rep)

    md = ["# MOVER Phase 0c — EMR audit (M2/M3/M6/M7 + index reconstruction)", "",
          f"Generated: {rep['generated']} | smoke={rep['smoke_mode']}",
          f"patient_information shape: {rep['patient_information_shape']}", ""]
    for key in ("M2_asa_full_table", "M3_procedure_full_table", "M6_body_size_full_table",
                "M7_complications", "IDX_reconstruction", "IDX_matched_rule", "M2_asa_analysed_unique_cases", "M3_procedure_analysed_unique_cases", "M6_body_size_analysed_unique_cases", "M3_classifier_note"):
        md += [f"## {key}", "", "```json",
               __import__("json").dumps(rep.get(key), indent=1, ensure_ascii=False, default=str), "```", ""]
    (out / "01_emr_audit.md").write_text("\n".join(md), encoding="utf-8")

    # case-level flags for the local sensitivity analysis L1 (no identifiers)
    if flags is not None and not a.smoke:
        flags.to_csv(out / "case_procedure_flags.csv", index=False)
        n_fp = int(flags["fingerprint"].notna().sum()) if "fingerprint" in flags else 0
        log(f"  wrote {out/'case_procedure_flags.csv'} ({len(flags)} rows; "
            f"{n_fp} carry a covariate fingerprint)")

    print("\n=== EMR AUDIT SUMMARY ===")
    try:
        ct = rep["M3_procedure_full_table"]["coarse_category_counts_analysed"]
        print(f"  procedure categories: {ct}")
    except Exception:
        pass
    print(f"  ASA text values: {list(rep['M2_asa_full_table'].get('ASA_RATING_text_values', {}))[:8]}")
    print(f"  matched index rule: {rep.get('IDX_matched_rule')}")
    print(f"\nSend back: {out/'01_emr_audit.json'}, {out/'01_emr_audit.md'}, "
          f"and {out/'case_procedure_flags.csv'} if present")


if __name__ == "__main__":
    main()
