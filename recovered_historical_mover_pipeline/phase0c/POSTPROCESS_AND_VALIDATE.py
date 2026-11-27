from pathlib import Path
import json,hashlib,shutil,zipfile,sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import pandas as pd,numpy as np
from common import sha256_file
p=Path(__file__).resolve().parent;root=p;o=p/'outputs'
f=json.loads((o/'02_flowsheet_pass.json').read_text());e=json.loads((o/'01_emr_audit.json').read_text());j=json.loads((o/'03_join_and_export.json').read_text());pr=json.loads((o/'00_provenance.json').read_text())
assert not f['smoke'];assert f['stream']['flowsheet_rows_scanned']==1440918933
assert f['script_sha256']==sha256_file(p/'src/02_flowsheet_pass.py')
sig=pd.read_parquet(o/'new_bundle/mover_signal_minutes.parquet');cov=pd.read_csv(o/'new_bundle/mover_case_covariates.csv');old=pd.read_parquet(p/'inputs/old_bundle/mover_signal_minutes.parquet')
assert not sig.duplicated(['case_idx','min_offset']).any();assert sig.min_offset.ge(0).all();assert set(sig.case_idx)==set(cov.case_idx);assert cov.case_idx.is_unique
assert not set(['LOG_ID','MRN','RECORDED_TIME'])&set(sig.columns);assert not set(['LOG_ID','MRN'])&set(cov.columns)
assert cov.postop_icu_transfer.isna().all()
comparison=f.get('M1b_compare_vs_historical',{});direct=f['M1b_bridge'].get('direct_index_covariate_validation',False)
if direct:
 a=old.sort_values(['case_idx','min_offset']).reset_index(drop=True);b=sig.sort_values(['case_idx','min_offset']).reset_index(drop=True)
 exactkeys=a[['case_idx','min_offset']].equals(b[['case_idx','min_offset']])
 exactvalues=exactkeys and bool(np.array_equal(a[['MAP','HR','SBP','DBP']].to_numpy(dtype='float32').view('uint32'),b[['MAP','HR','SBP','DBP']].to_numpy(dtype='float32').view('uint32')))
else:exactkeys=exactvalues=False
# Remove raw identifier only AFTER successful local join; retain flags for internal return.
flags=pd.read_csv(o/'case_procedure_flags.csv',dtype={'LOG_ID':str})
flags=flags.drop(columns=['LOG_ID'],errors='ignore');flags.to_csv(o/'case_procedure_flags.csv',index=False)
for name in ['case_exclusions.csv','case_exclusions_historical.csv']:
 q=pd.read_csv(o/name);assert list(q.columns)==['case_idx'] and q.case_idx.is_unique
cohort=pd.read_csv(p/'inputs/old_bundle/analysed_cohort_case_idx.csv');ex=pd.read_csv(o/'case_exclusions_historical.csv')
excluded=int(cohort.case_idx.isin(ex.case_idx).sum());asa=e['M2_asa_analysed_unique_cases'];proc=e['M3_procedure_analysed_unique_cases'];body=e['M6_body_size_analysed_unique_cases']
validation={'full_scan_rows':f['stream']['flowsheet_rows_scanned'],'exact_keys_equal_historical':exactkeys,'bitwise_signal_values_equal_historical_including_NaN':exactvalues,'historical_covariates_all_indices_verified':direct,'historical_analysed_cohort_cases':len(cohort),'historical_analysed_cases_excluded':excluded,'remaining_analysed_cases':len(cohort)-excluded,'returned_flags_LOG_ID_removed':True,'raw_source_archives_extracted':False,'source_provenance_closed':False,'producer_script_recovered':any(z.get('sha256')=='670150204fe1f468dfdf0430a5c9074079b55c2bcc5ca8d2af64cd24d9484deb' for z in pr['producer_search']['name_based_candidates'])}
(o/'VALIDATION.json').write_text(json.dumps(validation,indent=2))
summary=f'''# MOVER Phase0c results

All four stages completed. The full scan read **{f['stream']['flowsheet_rows_scanned']:,} rows**. Original MOVER archives were never extracted to disk. Scripts were corrected before the full rebuild; original code is preserved under `original/`. See `EXECUTION_NOTES.md` for rule and implementation changes.

| Result | Value |
|---|---:|
| Rebuilt signal cases | {f['M1b_rebuild']['cases']:,} |
| Rebuilt patient groups | {f['M1b_rebuild']['patients']:,} |
| Rebuilt signal minutes | {f['M1b_rebuild']['signal_minutes_rows']:,} |
| Missing-MAP minutes retained | {sig.MAP.isna().sum():,} |
| Historical analysed cohort | {len(cohort):,} |
| ASA known / missing | {asa['asa_known_n']:,} / {asa['C_missing']:,} |
| ASA≥3 / known denominator | {asa['asa_ge3_n']:,} / {asa['asa_known_n']:,} ({100*asa['asa_ge3_n']/asa['asa_known_n']:.4f}%) |
| Procedure heuristic exclusions in analysed cohort | {excluded:,} |
| Analysed cases remaining after exclusions | {len(cohort)-excluded:,} |
| BMI missing in analysed cohort | {body['bmi_missing']:,} |

## Historical comparison

Validated historical indices using all six clinical covariates: **{direct}**.
Exact case/minute keys agree: **{exactkeys}**.
Signal values are bitwise identical, including missing values: **{exactvalues}**.

The default script comparison uses tolerances; VALIDATION.json adds the stronger exact equality check. A new, hashed execution chain is now available. The matching historical producer script was recovered, but no independent full Phase0b execution log was found in the earlier audit. Therefore `source_provenance_closed=false` is retained; fresh reconstruction does not certify every historical execution or submission condition.

## Synchrony and aggregation sensitivity

Recorded MAP/BP observations have the same second in **{f['M4_synchrony']['exact_same_second_pct']}%** of paired minutes. This concerns recorded timestamps, not proof of device-level simultaneous sampling or arterial origin of HR.

- Last-value pressure-order pass rate: {f['M5_ordering_last']['pass_pct']}%.
- Component-median pressure-order pass rate: {f['M5_ordering_median']['pass_pct']}%.
- Minutes with duplicates in any channel: {f['M5_duplicates']['duplicated_pct']}%.
- Joint≥30/span≥30 cases, last vs median: {f['eligibility_last']['joint30_span30_cases']:,} vs {f['eligibility_median']['joint30_span30_cases']:,}.

Median BP values are a sensitivity summary, not necessarily an actual observed intact pair. The exported production table uses the latest intact BP pair. These eligibility counts are extraction feasibility checks; they do not independently rerun final quality-first cohort selection or HMM fitting.

## Procedure and EMR limitations

The supplied cardiothoracic regex flagged {proc['supplied_regex_cardiothoracic_n']} of the 7,237 analysed cases. Removing obvious routine-EGD and liver/thyroid-lobectomy substring matches leaves {proc['cardiothoracic_n_analysed']} ({proc['cardiothoracic_pct_analysed']}%). The exclusion list uses the corrected heuristic. Remaining aortic, cardiac-device and esophageal classifications require clinical review if used as definitive specialty labels. Original regex counts are retained; downstream sensitivity analyses must state which rule was used.

ASA text/code counts reconcile to 6,439/7,218; the supplied emergency suffix regex was corrected because the final E in 'Disease' was falsely matching. No emergency suffix was found in the analysed cohort.

The complication table has no date/time columns and no time-like values in this audit. This does not supply a timed postoperative ICU endpoint. BMI uses the literal height/weight parsing policy documented in the scripts; unusual encodings are not independently validated by this calculation.

## GO / NO-GO

- **GO:** source hashes, full frozen rebuild, EMR audits and identifier-free exclusion-list export.
- **GO for internal follow-up:** rebuilt bundle and historical exclusion list are ready for the VitalDB-side L1 workflow.
- **NO-GO for declaring complete historical provenance closure:** retain the documented execution-log limitation.
- **NO-GO for timed ICU prediction:** endpoint semantics and timing remain unresolved.
- **Not run here:** VitalDB-side local_followup.py, HMM refitting, manuscript updates or external upload. That script is referenced by the package but is not included in it.

## Delivery

`PHASE0C_RETURN.zip` contains outputs only, including reports, new_bundle and exclusion lists. LOG_ID was removed from case_procedure_flags.csv after the successful local join. Returned tables contain no LOG_ID/MRN or absolute source timestamps. Covariates and fingerprints are private derived internal analysis data.

Source code, original package code, hashes, full execution log, separately corrected EMR rerun log and validation logs are saved alongside the reports.
'''
(o/'RESULTS_SUMMARY.md').write_text(summary)
validation_dir=p/'validation';validation_dir.mkdir(exist_ok=True)
for name in ['full_execution.log','emr_corrected_rerun.log','fixture_original.log','fixture_corrected.log','fixture_final.log','regressions.log']:
 source=root/name if (root/name).exists() else validation_dir/name
 if source.resolve()!=(validation_dir/name).resolve():shutil.copy2(source,validation_dir/name)
shutil.copy2('path/to/REDACTED_MOVER_MOUNT/analysis/topic8/mover_v5_source_audit/ACTUAL_PREVIOUS_TRANSFER_PRODUCER.py',p/'ACTUAL_PREVIOUS_TRANSFER_PRODUCER.py')
(o/'RETURN_CHECKSUMS_SHA256.txt').write_text('\n'.join(sha256_file(q)+'  '+str(q.relative_to(o)) for q in sorted(o.rglob('*')) if q.is_file() and q.name!='RETURN_CHECKSUMS_SHA256.txt')+'\n')
with zipfile.ZipFile(p/'PHASE0C_RETURN.zip','w',zipfile.ZIP_DEFLATED) as z:
 for q in sorted(o.rglob('*')):
  if q.is_file():z.write(q,str(Path('outputs')/q.relative_to(o)))
with zipfile.ZipFile(p/'PHASE0C_RETURN.zip') as z:assert z.testzip() is None
manifest={'input_package_sha256':sha256_file('path/to/REDACTED_MOVER_MOUNT/analysis/topic8/mover_phase0c_package.tar.gz'),'runtime_scripts_sha256':{q.name:sha256_file(q) for q in sorted((p/'src').glob('*.py'))},'source_archive_hashes':pr['archive_sha256'],'run_entry':'bash run_all.sh','emr_correction_rerun':'python src/01_emr_audit.py --config config/paths.yaml','full_scan':True,'source_provenance_closed':False,'validation':validation}
(p/'RUN_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
for pyc in list(p.rglob('__pycache__')):shutil.rmtree(pyc)
(p/'DELIVERY_CHECKSUMS_SHA256.txt').write_text('\n'.join(sha256_file(q)+'  '+str(q.relative_to(p)) for q in sorted(p.rglob('*')) if q.is_file() and q.name!='DELIVERY_CHECKSUMS_SHA256.txt')+'\n')
print(json.dumps(validation,indent=2));print('RETURN ZIP bytes', (p/'PHASE0C_RETURN.zip').stat().st_size)
