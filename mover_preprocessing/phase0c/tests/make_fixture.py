# -*- coding: utf-8 -*-
"""
Script: make_fixture.py | Phase 0c self-test | Purpose:
    Build a small MOVER-SHAPED pair of archives (flowsheets + EMR) on disk so
    00/01/02 can be run end-to-end here before the package travels. The fixture
    reproduces the real archive's *structure*: long-format flowsheets with
    LOG_ID/MRN, RECORD_TYPE in PRE-OP/POST-OP/INTRA-OP, three display names, a
    "SBP/DBP" string channel; an EMR with patient_information (the columns the
    real one has) and the complication/coding tables.

    Values are synthetic. Nothing here is MOVER data.

Usage:
    python tests/make_fixture.py --out ./mover_fixture
"""
import argparse
import csv
import io
import tarfile
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(20261014)
FMT = "%m/%d/%y %H:%M"


def ts(base_min, offset_min):
    import datetime
    t = datetime.datetime(2021, 6, 1, 7, 0) + datetime.timedelta(minutes=int(base_min + offset_min))
    return t.strftime(FMT)


def build_flowsheets(path, n_cases=60, seed_sentinels=True):
    rows = []
    for c in range(1, n_cases + 1):
        cid = f"{c:016x}"
        dur = int(RNG.integers(45, 260))
        start = int(RNG.integers(0, 600))
        for m in range(dur):
            t = ts(start, m)
            if RNG.random() < 0.97:
                rows.append((cid, t, "INTRA-OP", "MAP-ART A-line", f"{RNG.normal(78, 12):.1f}", "mmHg"))
                # occasionally a duplicate in the same minute, seconds apart
                if RNG.random() < 0.06:
                    rows.append((cid, ts(start, m + RNG.random() * 0.9), "INTRA-OP", "MAP-ART A-line",
                                 f"{RNG.normal(78, 12):.1f}", "mmHg"))
            if RNG.random() < 0.95:
                rows.append((cid, t, "INTRA-OP", "Heart Rate", f"{RNG.normal(72, 14):.0f}", "bpm"))
            if RNG.random() < 0.95:
                sbp = int(RNG.normal(118, 18)); dbp = sbp - int(RNG.normal(48, 10))
                rows.append((cid, t, "INTRA-OP", "BP-ART A-line", f"{sbp}/{dbp}", "mmHg"))
            # out-of-window and non-intraop noise that R1/R3 must discard
            if m == 0:
                rows.append((cid, ts(start, -30), "PRE-OP", "MAP-ART A-line", "90", "mmHg"))
                rows.append((cid, ts(start, dur + 30), "POST-OP", "MAP-ART A-line", "70", "mmHg"))
                rows.append((cid, t, "INTRA-OP", "Pulse", "80", "bpm"))
        if seed_sentinels and c % 7 == 0:
            rows.append((cid, ts(start, 2), "INTRA-OP", "BP-ART A-line", "-25/-25", "mmHg"))
            rows.append((cid, ts(start, 3), "INTRA-OP", "MAP-ART A-line", "notanumber", "mmHg"))
    # split into 3 part files like the real archive
    parts = np.array_split(rows, 3)
    with tarfile.open(path, "w:gz") as tf:
        for i, prt in enumerate(parts, start=1):
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["Unnamed: 0", "LOG_ID", "MRN", "FLO_NAME", "FLO_DISPLAY_NAME",
                        "RECORD_TYPE", "RECORDED_TIME", "MEAS_VALUE", "UNITS"])
            for j, r in enumerate(prt):
                w.writerow([j, r[0], "mrn" + r[0][-6:], "Vital Signs ", r[3], r[2], r[1], r[4], r[5]])
            data = buf.getvalue().encode()
            ti = tarfile.TarInfo(f"flowsheets_cleaned/flowsheet_part{i}.csv")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return n_cases


def build_emr(path, cohorts):
    """cohorts: {case_id: (in_off, dur_min)}"""
    idx = {c: i for i, c in enumerate(cohorts)}
    info_buf = io.StringIO()
    w = csv.writer(info_buf)
    w.writerow(["LOG_ID", "MRN", "DISCH_DISP_C", "DISCH_DISP", "HOSP_ADMSN_TIME", "HOSP_DISCH_TIME",
                "LOS", "ICU_ADMIN_FLAG", "SURGERY_DATE", "BIRTH_DATE", "HEIGHT", "WEIGHT", "SEX",
                "PRIMARY_ANES_TYPE_NM", "ASA_RATING_C", "ASA_RATING", "PATIENT_CLASS_GROUP",
                "PATIENT_CLASS_NM", "PRIMARY_PROCEDURE_NM", "IN_OR_DTTM", "OUT_OR_DTTM",
                "AN_START_DATETIME", "AN_STOP_DATETIME"])
    procs = ["LAPAROSCOPIC CHOLECYSTECTOMY", "CARDIAC VALVE REPLACEMENT", "CRANIOTOMY",
             "TOTAL KNEE ARTHROPLASTY", "LUNG LOBECTOMY", "TRANSURETHRAL PROSTATE RESECTION",
             "HYSTERECTOMY", "APPENDECTOMY"]
    asa_txt = {1: "Healthy", 2: "Mild Systemic Disease", 3: "Severe Systemic Disease",
               4: "Severe Systemic Disease, Constant Threat to Life", 5: "Moribund"}
    dup_rows = []
    for cid, (inoff, dur) in cohorts.items():
        ci = idx[cid]
        proc = procs[ci % len(procs)]
        asa = int(RNG.choice([1, 2, 3, 3, 4]))
        ht = f"{int(RNG.integers(5, 7))}' {int(RNG.integers(0, 12))}"
        if ci % 11 == 0:
            ht = f"{int(RNG.integers(5, 7))}' .{int(RNG.integers(1, 9))}"   # leading-dot inches
        row = [cid, "mrn" + cid[-6:], 1, "Home Routine", ts(inoff - 120, 0), ts(inoff + dur + 200, 0),
               f"{RNG.integers(1, 12)}", "Yes" if RNG.random() < 0.4 else "No", ts(inoff, 0),
               int(RNG.integers(20, 89)), ht, f"{RNG.normal(2600, 400):.2f}",
               "Male" if RNG.random() < 0.5 else "Female",
               "General", asa, asa_txt[asa], "Inpatient", "Hospital Inpatient Surgery",
               proc, ts(inoff, 0), ts(inoff + dur, 0), ts(inoff, 0), ts(inoff + dur + 9, 0)]
        w.writerow(row)
        if ci % 5 == 0:     # duplicate LOG_ID row, as the real table has
            dup_rows.append(row)
    for r in dup_rows:
        w.writerow(r)

    comp_buf = io.StringIO()
    w = csv.writer(comp_buf)
    w.writerow(["LOG_ID", "MRN", "Element_Name", "CONTEXT_NAME", "Element_abbr", "SMRTDTA_ELEM_VALUE"])
    for cid in list(cohorts)[:20]:
        for val in ["Airway", "Other", "Oral mucosal injury"]:
            w.writerow([cid, "mrn" + cid[-6:], "AN AQI POST-OP COMPLICATIONS", "NOTE", "Airway", val])

    coding_buf = io.StringIO()
    w = csv.writer(coding_buf)
    w.writerow(["MRN", "SOURCE_KEY", "SOURCE_NAME", "NAME", "REF_BILL_CODE_SET_NAME", "REF_BILL_CODE"])
    for cid in list(cohorts)[:30]:
        w.writerow(["mrn" + cid[-6:], 21, "ICD Procedure Primary Code Set", "Coronary artery bypass",
                    "ICD-10-PCS", "02100Z9"])
        w.writerow(["mrn" + cid[-6:], 3, "Final Diagnosis Primary Code Set", "Atrial fibrillation",
                    "ICD-10-CM", "I48.91"])

    med_buf = io.StringIO()
    w = csv.writer(med_buf)
    w.writerow(["ENC_TYPE_C", "ENC_TYPE_NM", "LOG_ID", "MRN", "ORDERING_DATE", "ORDER_CLASS_NM",
                "MEDICATION_ID", "DISPLAY_NAME", "MEDICATION_NM", "START_DATE", "END_DATE",
                "ORDER_STATUS_NM", "RECORD_TYPE", "MAR_ACTION_NM", "MED_ACTION_TIME", "ADMIN_SIG",
                "DOSE_UNIT_NM", "MED_ROUTE_NM"])
    for cid, (inoff, dur) in list(cohorts.items())[:20]:
        w.writerow([3, "Hospital Encounter", cid, "mrn" + cid[-6:], ts(inoff, 0), "Inpatient", 4424,
                    "phenylephrine", "PHENYLEPHRINE 100 MCG/ML", ts(inoff, 5), ts(inoff, 30),
                    "Completed", "INTRA-OP", "Given", ts(inoff, 7), 100, "mcg", "IntraVENOUS"])

    members = [("EPIC_EMR/EMR/patient_information.csv", info_buf.getvalue()),
               ("EPIC_EMR/EMR/patient_post_op_complications.csv", comp_buf.getvalue()),
               ("EPIC_EMR/EMR/patient_coding.csv", coding_buf.getvalue()),
               ("EPIC_EMR/EMR/patient_medications.csv", med_buf.getvalue()),
               ("EPIC_EMR/EMR/patient_procedure events.csv",
                "LOG_ID,MRN,EVENT_DISPLAY_NAME,EVENT_TIME,NOTE_TEXT\n" +
                "".join(f"{c},mrn{c[-6:]},Transported to PACU/ICU with O2, vital signs stable,"
                        f"{ts(cohorts[c][0] + cohorts[c][1] + 5, 0)},\n" for c in list(cohorts)[:10]))]
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members:
            b = data.encode()
            ti = tarfile.TarInfo(name)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./mover_fixture")
    ap.add_argument("--cases", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # cohorts must be known before both archives so windows line up
    cohorts = {}
    for c in range(1, a.cases + 1):
        cid = f"{c:016x}"
        cohorts[cid] = (int(RNG.integers(0, 600)), int(RNG.integers(45, 260)))

    fl = out / "Epic_flowsheets_cleaned.tar.gz"
    em = out / "EPIC_EMR.tar.gz"
    n = build_flowsheets(fl, a.cases)
    build_emr(em, cohorts)
    print(f"fixture written:\n  {fl}  ({fl.stat().st_size/1e3:.1f} KB)\n"
          f"  {em}  ({em.stat().st_size/1e3:.1f} KB)\n  cases: {n}")


if __name__ == "__main__":
    main()
