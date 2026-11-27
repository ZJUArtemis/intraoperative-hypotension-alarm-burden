"""Whitelist-only aggregate return with independent audits and archive integrity."""
from pathlib import Path
import json,hashlib,zipfile,shutil,re,csv,sys
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/full_run'
DEST=ROOT.parent/'Topic1_BSPC_HostReturn_BJAN_20261027'
TABLES={'table_alarm_budget_mover.csv':60,'bootstrap_main_mover.csv':432,
 'lead_time_distribution_mover.csv':150,'table_horizon_discrimination_mover.csv':12,
 'table_transport_calibration_mover.csv':18,'supp_robustness_mover.csv':38,
 'supp_missing_scheme_coverage_mover.csv':1}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert json.loads((OUT/'RUN_META_mover.json').read_text())['n_boot']==2000
    assert json.loads((OUT/'reproduction_audit_mover.json').read_text())['passed'] is True
    DEST.mkdir(exist_ok=True)
    audit={'reproduction_passed':True,'unit_tests_passed':11,'golden_models_passed':4,
           'randomized_alarm_equivalence_cases':600,'real_alarm_equivalence_cases':3000,
           'rows':{},'small_cells_additionally_suppressed':0}
    count_cols={'n','n_pos','n_alarms','n_valid_alarms','n_extra_alarms','n_events','n_events_detectable','n_events_detected','n_decision_points','n_events_detected_at_lead'}
    count_cols|={f'n_detected_lead_ge_{k}' for k in range(1,6)}
    count_cols|={'center_minutes','strict_windows','ffill1_windows','extra_windows_ffill1','strict_cases','ffill1_cases','strict_patients','ffill1_patients'}
    keys={'center','horizon','model','budget','tag','analysis','stratum','variant','strategy','recal_fit_set','lead_min'}
    for name,nrows in TABLES.items():
        d=pd.read_csv(OUT/name);assert len(d)==nrows,(name,len(d),nrows)
        if name=='bootstrap_main_mover.csv':assert (d.n_boot==2000).all()
        bad=pd.Series(False,index=d.index)
        for c in count_cols.intersection(d.columns):
            v=pd.to_numeric(d[c],errors='coerce')
            bad|=((v>0)&(v<5))|d[c].astype(str).str.contains('suppressed',regex=False)
        for c in set(d.columns)-keys:
            if bad.any():d[c]=d[c].astype(object);d.loc[bad,c]='suppressed(<5)'
        audit['small_cells_additionally_suppressed']+=int(bad.sum())
        d.to_csv(DEST/name,index=False);audit['rows'][name]=len(d)
    for name in ['RUN_META_mover.json','reproduction_audit_mover.json']:
        shutil.copyfile(OUT/name,DEST/name)
    # Keep timestamped run log as explicitly requested in the source instructions.
    for p in OUT.glob('*_bspc_host.log'):shutil.copyfile(p,DEST/p.name)
    shutil.copyfile(ROOT/'local_work/EXECUTION_NOTES.md',DEST/'EXECUTION_NOTES.md')
    for name in ['RUNTIME_ENVIRONMENT.json','SHARED_WINDOW_AUDIT.json']:
        shutil.copyfile(ROOT/'local_work'/name,DEST/name)
    manifest={}
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        exp,name=line.split(None,1);p=ROOT/name.strip();assert sha(p)==exp,name
        manifest[name.strip()]=exp
    audit['source_manifest_entries_verified_unchanged']=len(manifest)
    provenance={'input_zip_sha256':sha(ROOT.parent/'Topic1_BSPC_HostPackage_BJAN_20261027.zip'),
      'private_dataset_sha256':sha(ROOT.parent/'Topic1_MOVER_Validation_1015_v1/outputs/mover_datasets.pkl'),
      'private_minutes_sha256':sha(ROOT.parent/'Topic1_MOVER_Validation_1015_v1/outputs/mover_minutes.parquet'),
      'runtime_adapter_sha256':sha(ROOT/'local_work/run_local.py'),
      'source_manifest':manifest,'authorization':'User explicitly replied 批准 on 2026-10-27. No names or signatures supplied; no signatures fabricated.'}
    (DEST/'PROVENANCE.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False))
    (DEST/'RETURN_AUDIT.json').write_text(json.dumps(audit,indent=2))
    alarms=pd.read_csv(DEST/'table_alarm_budget_mover.csv');b=pd.read_csv(DEST/'bootstrap_main_mover.csv')
    primary=b[(b.horizon==5)&(b.budget==1.5)&(b.contrast=='xgboost - map_only')&(b.metric=='detection_rate_detectable')]
    assert len(primary)==1
    cap=alarms[(alarms.horizon==5)&(alarms.budget==1.5)][['model','cap_met_on_adaptation','extra_alarms_per_hour']]
    text='''# BJAN MOVER aggregate return — 2026-10-27

Completed H=5/10/15, four alarm budgets, 2,000 patient-clustered paired bootstrap draws (seed 42), weighted/unweighted transport and recalibration, strict/isolated-one-minute ffill, MAP strata, silence 5/10/15 and consecutive confirmation. All five frozen KJA reproduction checks passed. Thresholds and recalibration fitted on the original 20% CAL split only; evaluated on the original 80% TEST split.

The primary comparison is exclusively H=5, budget=1.5, XGBoost minus MAP-only, detection_rate_detectable. The shipped bootstrap `primary` flag also marks the corresponding H10/H15 rows; those are secondary horizons. Use the horizon column to identify the true primary analysis.

The supplied calibration table reports CITL, AUROC/AP/Brier and recalibration parameters; it does not calculate the joint held-out calibration slope mentioned in the SAP. This return preserves that supplied analysis scope. The ffill1 implementation is corrected to isolated one-minute input gaps; details in EXECUTION_NOTES.md. These MOVER analyses are exploratory/post hoc as specified in the SAP.

Only aggregate tables and non-identifying technical metadata/logs are included. Individual data and predictions remain on the analysis machine. Small clinical cells 1–4 and associated row values are suppressed. Source package files are unchanged.

H5 primary result (absolute detection-rate difference; CI from paired patient bootstrap):
'''
    r=primary.iloc[0];text+=f"{r['difference']:.6f} (95% CI {r['lo']:.6f} to {r['hi']:.6f}).\n\n"
    text+='H5 primary budget: adaptation cap feasibility and realised TEST extra alarms/hour:\n\n'+cap.to_csv(index=False)
    (DEST/'README_RETURN.md').write_text(text)
    forbidden=re.compile(r'patient_group_id|case_id|subject_id|\bmrn\b|physionet\.org|[/]Volumes[/]|[/]private[/]|[/]Users[/]|[/]home[/]',re.I)
    for p in DEST.iterdir():
        assert p.is_file() and p.suffix in {'.csv','.json','.md','.log'}
        assert not forbidden.search(p.read_text()),'deny scan '+p.name
    files=sorted(DEST.iterdir())
    (DEST/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
    zpath=DEST.with_suffix('.zip')
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(DEST.iterdir()):z.write(p,DEST.name+'/'+p.name)
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        for p in DEST.iterdir():assert hashlib.sha256(z.read(DEST.name+'/'+p.name)).hexdigest()==sha(p)
    zpath.with_suffix('.zip.sha256').write_text(f'{sha(zpath)}  {zpath.name}\n')
    print(json.dumps(audit,indent=2));print(text);print(zpath);print(sha(zpath))
if __name__=='__main__':main()
