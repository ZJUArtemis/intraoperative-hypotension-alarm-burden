"""Bounded-memory Phase 0b. Source archives are forward-read, not extracted.
SQLite holds only integer-indexed, derived minute signals. No raw IDs on disk.
"""
import argparse,io,json,re,sqlite3,tarfile,time,zipfile,hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd

LABELS={'MAP-ART A-line':0,'Heart Rate':1,'BP-ART A-line':2}
PAIR=r'^\s*(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)\s*$'
BOUNDS={'MAP':(20,200),'SBP':(30,250),'DBP':(10,150),'PP':(5,150)}
class Forward(io.RawIOBase):
 def __init__(self,f):self.f=f
 def readable(self):return True
 def readinto(self,b):
  d=self.f.read(len(b));b[:len(d)]=d;return len(d)
def buffered(f):return io.BufferedReader(Forward(f))
def jswrite(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
def csv_chunks(tf,m,cols=None,n=500000):
 with tf.extractfile(m) as raw:
  with buffered(raw) as f:yield from pd.read_csv(f,dtype=str,low_memory=False,chunksize=n,usecols=(lambda c:c in cols) if cols else None,on_bad_lines='error')

def read_emr(emr):
 pi=None;ev=None
 with tarfile.open(emr,'r|gz') as tf:
  for m in tf:
   if not m.isfile() or not m.name.endswith('.csv'):continue
   normalized=re.sub(r'[\s_]+','_',m.name.lower())
   if 'patient_information' in normalized:pi=pd.concat(csv_chunks(tf,m),ignore_index=True)
   elif 'patient_procedure_events' in normalized:ev=pd.concat(csv_chunks(tf,m,{'LOG_ID','EVENT_DISPLAY_NAME','EVENT_TIME'}),ignore_index=True)
 assert pi is not None and ev is not None,'Required patient/procedure events tables not found'
 return pi,ev

def prepare_cases(pi,ev):
 pi=pi.copy()
 for c in ['IN_OR_DTTM','OUT_OR_DTTM']:pi[c]=pd.to_datetime(pi[c],format='mixed',errors='coerce')
 g=pi.groupby('LOG_ID',sort=True);conf=g[['IN_OR_DTTM','OUT_OR_DTTM','MRN']].nunique();bad=set(conf.loc[(conf>1).any(axis=1)].index)
 case=g.first().reset_index();case['case_idx']=np.arange(len(case),dtype=np.int32)
 ids=case.LOG_ID.to_numpy();index=pd.Series(case.case_idx.to_numpy(),index=ids)
 valid=~case.LOG_ID.isin(bad) & case.IN_OR_DTTM.notna() & case.OUT_OR_DTTM.notna() & (case.OUT_OR_DTTM>case.IN_OR_DTTM)
 t0=pd.Series(case.IN_OR_DTTM.to_numpy(),index=ids);t1=pd.Series(case.OUT_OR_DTTM.to_numpy(),index=ids)
 t0.loc[~valid.to_numpy()]=pd.NaT;t1.loc[~valid.to_numpy()]=pd.NaT
 event=ev.copy();event['_t']=pd.to_datetime(event.EVENT_TIME,format='mixed',errors='coerce');nm=event.EVENT_DISPLAY_NAME.fillna('')
 anyicu=nm.str.contains(r'\bICU\b|intensive care|critical care',case=False,regex=True)
 ambiguous=anyicu & nm.str.contains(r'PACU|recovery|\bor\b',case=False,regex=True)
 dedicated=anyicu & ~ambiguous & nm.str.contains(r'(?:to|into)\s+(?:the\s+)?(?:ICU|intensive care|critical care)|(?:ICU|intensive care)\s+(?:admission|arrival)',case=False,regex=True) & ~nm.str.contains(r'from\s+(?:the\s+)?ICU',case=False,regex=True)
 end=event.LOG_ID.map(t1);delta=(event['_t']-end).dt.total_seconds()/60
 comparable=event['_t'].notna() & end.notna();post=comparable & (delta>=0)
 positive_ids=set(event.loc[dedicated & post,'LOG_ID']);ambig_ids=set(event.loc[ambiguous & post,'LOG_ID'])
 yes_ids=set(case.loc[case.ICU_ADMIN_FLAG.eq('Yes'),'LOG_ID'])
 u1={'event_rows':len(event),'icu_event_rows':int(anyicu.sum()),'icu_event_name_counts':{str(k):int(v) for k,v in nm[anyicu].value_counts().items()},'icu_events_with_parsable_time':int((anyicu & event['_t'].notna()).sum()),'icu_events_matched_to_valid_surgery_end':int((anyicu & comparable).sum()),'icu_containing_events_at_or_after_surgery_end':int((anyicu & post).sum()),'ambiguous_PACU_ICU_event_rows':int(ambiguous.sum()),'ambiguous_PACU_ICU_postop_rows':int((ambiguous & post).sum()),'dedicated_ICU_destination_rows':int(dedicated.sum()),'dedicated_ICU_postop_rows':int((dedicated & post).sum()),'cases_with_dedicated_postop_ICU_evidence':len(positive_ids),'cases_with_ambiguous_postop_PACU_ICU_event':len(ambig_ids),'visit_ICU_Yes_cases':len(yes_ids),'visit_ICU_Yes_cases_with_ambiguous_postop_event':len(yes_ids&ambig_ids),'visit_ICU_Yes_cases_with_dedicated_postop_ICU_evidence':len(yes_ids&positive_ids),'delta_min_quantiles_ambiguous':{str(q):float(delta[ambiguous & comparable].quantile(q)) for q in [.1,.5,.9]} if (ambiguous & comparable).any() else {},'verdict':'UNRESOLVED','reason':'PACU/ICU text does not identify ICU as destination. Absence of an explicit transfer is not a negative ICU label. Positive-only direct evidence does not establish a complete binary endpoint.','postop_icu_transfer_missing_means':'unknown, not zero','invalid_fallback':'LOS is hospital stay, not ICU length of stay; ICU>=2 days cannot be reconstructed from LOS + ICU_ADMIN_FLAG.','dictionary_source':'https://mover.ics.uci.edu/patient-info-table.html'}
 # Clinical fields are derived only; direct IDs stay in RAM.
 ht=case.HEIGHT.astype('string').str.extract(r'^\s*(\d+)\s*\x27\s*((?:\d+(?:\.\d*)?|\.\d+))?\s*"?\s*$')
 height=(pd.to_numeric(ht[0],errors='coerce')*12+pd.to_numeric(ht[1],errors='coerce').fillna(0))*.0254
 cov=pd.DataFrame({'case_idx':case.case_idx,'patient_idx':pd.factorize(case.MRN,sort=True)[0].astype('int32'),'age':pd.to_numeric(case.BIRTH_DATE,errors='coerce'),'sex_male':case.SEX.str.lower().map({'male':1,'female':0}),'height_m':height,'weight_kg':pd.to_numeric(case.WEIGHT,errors='coerce')*.028349523125,'asa':pd.to_numeric(case.ASA_RATING_C,errors='coerce'),'duration_min':(case.OUT_OR_DTTM-case.IN_OR_DTTM).dt.total_seconds()/60,'icu_admin_flag':case.ICU_ADMIN_FLAG,'postop_icu_transfer':pd.array([1 if lid in positive_ids else pd.NA for lid in case.LOG_ID],dtype='Int8'),'ambiguous_pacu_icu_postop_event':case.LOG_ID.isin(ambig_ids).astype('int8'),'general_anesthesia':case.PRIMARY_ANES_TYPE_NM.eq('General').astype('int8'),'valid_unambiguous_surgery_window':valid})
 audit={'patient_rows':len(pi),'case_ids':len(case),'patient_ids':int(pi.MRN.nunique()),'duplicate_case_ids':int((pi.LOG_ID.value_counts()>1).sum()),'conflicting_surgery_window_or_patient_case_ids':len(bad),'valid_unambiguous_window_cases':int(valid.sum()),'height_parsed_cases':int(height.notna().sum()),'height_decimal_inches_policy':'Literal feet+inches; leading-dot decimals are parsed as fractional inches, without an assumed extra scale. Confirm unusual encodings before final BMI use.','covariates_policy':'first nonmissing patient-table value per LOG_ID; conflicting windows or MRN excluded from signals; clinical value conflicts are separately counted','clinical_field_conflict_case_counts':{c:int((g[c].nunique()>1).sum()) for c in ['BIRTH_DATE','SEX','HEIGHT','WEIGHT','ASA_RATING_C','ICU_ADMIN_FLAG','PRIMARY_ANES_TYPE_NM']}}
 # A conflicting core clinical field is not silently resolved by first-value choice.
 for src,dst in [('BIRTH_DATE','age'),('SEX','sex_male'),('HEIGHT','height_m'),('WEIGHT','weight_kg'),('ASA_RATING_C','asa'),('ICU_ADMIN_FLAG','icu_admin_flag'),('PRIMARY_ANES_TYPE_NM','general_anesthesia')]:
  conflict_ids=set(g[src].nunique().loc[lambda s:s>1].index);cov.loc[case.LOG_ID.isin(conflict_ids),dst]=np.nan
 return index,t0,t1,cov,u1,audit

def ingest(a,con,index,t0,t1,out):
 counts=Counter();members=[];start=time.time();next_report=5_000_000
 sqls={0:'INSERT INTO signals(case_idx,m,tmap,MAP) VALUES(?,?,?,?) ON CONFLICT(case_idx,m) DO UPDATE SET MAP=excluded.MAP,tmap=excluded.tmap WHERE signals.tmap IS NULL OR excluded.tmap>=signals.tmap',1:'INSERT INTO signals(case_idx,m,thr,HR) VALUES(?,?,?,?) ON CONFLICT(case_idx,m) DO UPDATE SET HR=excluded.HR,thr=excluded.thr WHERE signals.thr IS NULL OR excluded.thr>=signals.thr',2:'INSERT INTO signals(case_idx,m,tbp,SBP,DBP) VALUES(?,?,?,?,?) ON CONFLICT(case_idx,m) DO UPDATE SET SBP=excluded.SBP,DBP=excluded.DBP,tbp=excluded.tbp WHERE signals.tbp IS NULL OR excluded.tbp>=signals.tbp'}
 with tarfile.open(a.flowsheets,'r|gz') as tf:
  for mem in tf:
   if not mem.isfile() or not mem.name.endswith('.csv'):continue
   part_rows=0
   for ch in csv_chunks(tf,mem,{'LOG_ID','RECORDED_TIME','FLO_DISPLAY_NAME','MEAS_VALUE','RECORD_TYPE'},a.chunksize):
    counts['source_rows_scanned']+=len(ch);part_rows+=len(ch)
    ch=ch[ch.FLO_DISPLAY_NAME.isin(LABELS) & ch.RECORD_TYPE.eq('INTRA-OP')].copy();counts['selected_intraop_rows']+=len(ch)
    if len(ch):
     ch['t']=pd.to_datetime(ch.RECORDED_TIME,format='mixed',errors='coerce');s=ch.LOG_ID.map(t0);e=ch.LOG_ID.map(t1);ok=ch.t.notna() & s.notna() & e.notna() & (ch.t>=s) & (ch.t<=e)
     counts['within_valid_surgery_rows']+=int(ok.sum());ch=ch.loc[ok].copy();s=s.loc[ok]
     ch['case']=ch.LOG_ID.map(index).astype('int64');ch['sec']=ch.t.astype('int64')//10**9;ch['m']=(ch.t.dt.floor('min')-s.dt.floor('min')).dt.total_seconds().astype('int64')//60
     for label,kind in LABELS.items():
      d=ch.loc[ch.FLO_DISPLAY_NAME.eq(label)].copy()
      if not len(d):continue
      if kind<2:
       d['v']=pd.to_numeric(d.MEAS_VALUE,errors='coerce');d=d[np.isfinite(d.v)];counts[label+'_finite_rows']+=len(d)
       con.executemany(sqls[kind],((int(c),int(m),int(t),float(v)) for c,m,t,v in zip(d['case'],d.m,d.sec,d.v)))
      else:
       v=d.MEAS_VALUE.str.extract(PAIR);d['v1']=pd.to_numeric(v[0],errors='coerce');d['v2']=pd.to_numeric(v[1],errors='coerce');d=d[np.isfinite(d.v1)&np.isfinite(d.v2)];counts[label+'_finite_rows']+=len(d)
       con.executemany(sqls[kind],((int(c),int(m),int(t),float(v1),float(v2)) for c,m,t,v1,v2 in zip(d['case'],d.m,d.sec,d.v1,d.v2)))
     con.commit()
    if counts['source_rows_scanned']>=next_report:
     print('[0b]',f"{counts['source_rows_scanned']:,}",'source rows; derived DB',round(Path(a.db).stat().st_size/1e6,1),'MB; elapsed',round(time.time()-start),'s',flush=True);next_report=counts['source_rows_scanned']+5_000_000
   members.append({'name':mem.name,'rows':part_rows,'uncompressed_bytes_not_written':mem.size});jswrite(out/'phase0b_scan_checkpoint.json',{'counts':dict(counts),'members':members,'scan_complete':False})
   print('[0b] finished member',len(members),mem.name,flush=True)
   if a.max_parts and len(members)>=a.max_parts:break
 state={'counts':dict(counts),'members':members,'scan_complete':not bool(a.max_parts),'elapsed_sec':round(time.time()-start,1)};jswrite(out/'phase0b_scan_checkpoint.json',state);return state

def summarize_export(con,cov,out):
 import pyarrow as pa,pyarrow.parquet as pq
 xfer=out/'transfer';xfer.mkdir(exist_ok=True)
 map_cases={r[0] for r in con.execute('SELECT DISTINCT case_idx FROM signals WHERE MAP IS NOT NULL')}
 metrics=[];audit=Counter();writer=None;export_rows=0;current=None;points=[]
 def finish(k,rows):
  nonlocal audit
  if k is None:return
  x=np.asarray(rows,dtype='float64');m=x[:,0].astype('int64');v=x[:,1:];present=np.isfinite(v);joint=present.all(axis=1);jm=m[joint];span=int(m[-1]-m[0]);maxcover=0
  if len(jm):maxcover=int(np.max(np.searchsorted(jm,jm+30,side='left')-np.arange(len(jm))))
  eligible=len(jm)>=30 and span>=30 and maxcover>=21
  pp=v[:,2]-v[:,3];bounds=(v[:,0]>=20)&(v[:,0]<=200)&(v[:,2]>=30)&(v[:,2]<=250)&(v[:,3]>=10)&(v[:,3]<=150)&(pp>=5)&(pp<=150)
  paired=present[:,[0,2,3]].all(axis=1);order=(v[:,3]<=v[:,0])&(v[:,0]<=v[:,2]);audit['joint_rows']+=int(joint.sum());audit['joint_ordering_pass']+=int((joint&order).sum());audit['joint_rows_in_bounds']+=int((joint&bounds).sum());audit['joint_in_bounds_ordering_pass']+=int((joint&bounds&order).sum());audit['MAP_BP_paired_rows']+=int(paired.sum());audit['MAP_BP_paired_ordering_pass']+=int((paired&order).sum());audit['MAP_BP_paired_in_bounds_rows']+=int((paired&bounds).sum());audit['MAP_BP_paired_in_bounds_ordering_pass']+=int((paired&bounds&order).sum())
  allvalid=joint & bounds & order;am=m[allvalid];maxclean=int(np.max(np.searchsorted(am,am+30,side='left')-np.arange(len(am)))) if len(am) else 0
  metrics.append({'case_idx':int(k),'minutes':len(m),'map_minutes':int(present[:,0].sum()),'hr_minutes':int(present[:,1].sum()),'bp_pair_minutes':int((present[:,2]&present[:,3]).sum()),'joint_minutes':int(joint.sum()),'span_min':span,'joint_cov':len(jm)/(span+1),'max_joint_minutes_in_30min':maxcover,'eligible_joint30_cov70':eligible,'original_whole_span_eligible':len(jm)>=30 and len(jm)/max(span,1)>=.7,'bounds_and_ordering_valid_joint_minutes':int(allvalid.sum()),'max_clean_joint_minutes_in_30min':maxclean,'eligible_clean_joint30_cov70':int(allvalid.sum())>=30 and span>=30 and maxclean>=21})
 cursor=con.execute('SELECT case_idx,m,MAP,HR,SBP,DBP FROM signals ORDER BY case_idx,m')
 while True:
  rows=cursor.fetchmany(200000)
  if not rows:break
  frame=pd.DataFrame(rows,columns=['case_idx','min_offset','MAP','HR','SBP','DBP'])
  for row in rows:
   k=row[0]
   if k!=current:finish(current,points);current=k;points=[]
   points.append(tuple(np.nan if p is None else p for p in row[1:]))
  exp=frame.loc[frame.case_idx.isin(map_cases)].copy()
  if len(exp):
   exp['case_idx']=exp.case_idx.astype('int32');exp['min_offset']=exp.min_offset.astype('int32')
   for c in ['MAP','HR','SBP','DBP']:exp[c]=exp[c].astype('float32')
   table=pa.Table.from_pandas(exp,preserve_index=False)
   if writer is None:writer=pq.ParquetWriter(xfer/'mover_signal_minutes.parquet',table.schema,compression='zstd')
   writer.write_table(table);export_rows+=len(exp)
 finish(current,points)
 if writer:writer.close()
 else:raise RuntimeError('No MAP-containing signals to export')
 g=pd.DataFrame(metrics);g.to_csv(out/'phase0b_case_coverage.csv',index=False)
 c=cov.loc[cov.case_idx.isin(map_cases)].copy();c=c.merge(g[['case_idx','eligible_joint30_cov70','eligible_clean_joint30_cov70']],on='case_idx',how='left');c.to_csv(xfer/'mover_case_covariates.csv',index=False)
 pct=lambda a,b:100*a/b if b else None
 u3={**dict(audit),'map_within_dbp_sbp_pct':pct(audit['joint_ordering_pass'],audit['joint_rows']),'map_within_dbp_sbp_pct_in_bounds':pct(audit['joint_in_bounds_ordering_pass'],audit['joint_rows_in_bounds']),'paired_MAP_BP_ordering_pct':pct(audit['MAP_BP_paired_ordering_pass'],audit['MAP_BP_paired_rows']),'paired_MAP_BP_in_bounds_ordering_pct':pct(audit['MAP_BP_paired_in_bounds_ordering_pass'],audit['MAP_BP_paired_in_bounds_rows']),'verdict':'MEASURED','note':'Per-minute latest numeric observation for each channel; exact timestamp synchrony not established. SBP/DBP always retained as an intact pair. Bounds do not constrain HR.'}
 u2={'case_minutes_total':int(g.minutes.sum()),'cases_with_any_signal':len(g),'MAP_containing_cases':len(map_cases),'cases_with_any_joint':int((g.joint_minutes>0).sum()),'cases_joint_minutes_ge30':int((g.joint_minutes>=30).sum()),'eligible_cases_joint_ge30_cov70':int(g.eligible_joint30_cov70.sum()),'original_whole_span_eligible_cases':int(g.original_whole_span_eligible.sum()),'eligible_cases_after_bounds_and_ordering':int(g.eligible_clean_joint30_cov70.sum()),'median_joint_minutes_per_MAP_case':float(g.loc[g.case_idx.isin(map_cases),'joint_minutes'].median()),'eligibility_definition':'>=30 joint minutes in case; observed span >=30min; >=21 occupied joint bins in some 30-consecutive-minute window; finite MAP/HR/SBP/DBP; unambiguous valid OR window. Not final A1 cohort or five-minute rolling-CV eligibility.','coverage_denominator_note':'whole-span diagnostic uses number of bins=span_min+1; primary eligibility uses a real rolling 30-bin window','U3_ordering':u3}
 n=u2['eligible_cases_joint_ge30_cov70'];u2['signal_feasibility_verdict']='GO' if n>=3000 else 'MARGINAL' if n>=1500 else 'NO-GO'
 xreport={'signal_minutes_rows':export_rows,'cases':len(c),'patient_groups':int(c.patient_idx.nunique()),'signal_parquet_MB':round((xfer/'mover_signal_minutes.parquet').stat().st_size/1e6,2),'covariates_MB':round((xfer/'mover_case_covariates.csv').stat().st_size/1e6,2),'direct_identifiers_removed':['LOG_ID','MRN','absolute timestamps'],'min_offset_definition':'minutes from floor(IN_OR_DTTM); int32 prevents overflow','missing_signal_minutes':'retained if any selected signal observed; absent whole minutes must be reindexed downstream without silent forward fill','postop_icu_transfer':'positive dedicated evidence only; all other values unknown, never inferred as zero'}
 (xfer/'TRANSFER_README.md').write_text('# MOVER derived bundle\n\nInteger case/patient indices replace LOG_ID/MRN; absolute dates are omitted. This is a local derived bundle; it has not been sent or uploaded.\n\n- mover_signal_minutes.parquet: case_idx int32, min_offset int32, MAP/HR/SBP/DBP float32. Includes missing MAP/HR/BP rows for quality audit in MAP-containing cases.\n- mover_case_covariates.csv: matched cases, patient_idx for grouped CV, clinical fields and eligibility flags. This is a candidate set, not A1 final cohort.\n\nOffsets are minutes from floor(IN_OR_DTTM), not first observation. Reindex missing minute gaps for downstream quality audit; do not silently fill. SBP/DBP are from an intact latest BP pair.\n\npostop_icu_transfer is unknown unless a dedicated post-surgery ICU destination event is present. PACU/ICU combined text is ambiguous, not ICU evidence. Missing event documentation does not establish a negative outcome. LOS is hospital LOS and cannot supply ICU days.\n\nNo procedure-category matching, rolling CV, HMM, or external predictive validation has been performed. Height leading-dot decimals use literal fractional inches; confirm unusual encodings before final BMI modeling.\n')
 return u2,u3,xreport

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--flowsheets',required=True);ap.add_argument('--emr',required=True);ap.add_argument('--out',required=True);ap.add_argument('--max-parts',type=int,default=0);ap.add_argument('--chunksize',type=int,default=500000);ap.add_argument('--resume-summary',action='store_true');a=ap.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);a.db=str(out/'_derived_signal_minutes.sqlite');start=time.time()
 pi,ev=read_emr(a.emr);index,t0,t1,cov,u1,meta=prepare_cases(pi,ev);del pi,ev
 rep={'generated':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'mode':'smoke' if a.max_parts else 'full','U1_postop_icu':u1,'patient_table_audit':meta,'source_metadata':{p:{'bytes':Path(p).stat().st_size,'mtime_ns':Path(p).stat().st_mtime_ns} for p in [a.flowsheets,a.emr]},'methods':['forward tar-member stream; no source CSV extraction','valid unambiguous IN_OR_DTTM/OUT_OR_DTTM windows','latest numeric value per channel and case-minute; intact SBP/DBP pair; exact-timestamp ties resolved by physical archive order','finite values kept before QC; no gap imputation','anonymous integer-keyed SQLite derived signals, removed after validated export']}
 jswrite(out/'phase0b_U1_audit.json',rep)
 if a.resume_summary and not Path(a.db).exists():raise FileNotFoundError('Retained derived index is needed for resume')
 con=sqlite3.connect(a.db);con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF');con.execute('PRAGMA cache_size=-131072')
 con.execute('CREATE TABLE IF NOT EXISTS signals(case_idx INTEGER,m INTEGER,MAP REAL,HR REAL,SBP REAL,DBP REAL,tmap INTEGER,thr INTEGER,tbp INTEGER,PRIMARY KEY(case_idx,m)) WITHOUT ROWID')
 if a.resume_summary:
  scan=json.loads((out/'phase0b_scan_checkpoint.json').read_text());assert scan['scan_complete']
 else:
  con.execute('DELETE FROM signals');scan=ingest(a,con,index,t0,t1,out)
 rep['flowsheet_rows_scanned']=scan['counts']['source_rows_scanned'];rep['scan']=scan
 if not a.max_parts:
  assert len(scan['members'])==19 and rep['flowsheet_rows_scanned']==1440918933,'Unexpected full dataset scope'
 print('[0b] full scan done, summarize and export',flush=True)
 rep['U2_joint_coverage'],rep['U3_ordering'],rep['transfer_bundle']=summarize_export(con,cov,out)
 con.close();rep['execution_status']='COMPLETE';rep['elapsed_sec']=round(time.time()-start,1);rep['overall_decision']={'signal_mechanism_feasibility':rep['U2_joint_coverage']['signal_feasibility_verdict'],'postoperative_ICU_prediction':'NO-GO_PENDING_VALID_ENDPOINT','A1_final_cohort':'NOT_YET_BUILT','A4_A6_HMM_analysis':'NOT_PERFORMED'}
 jswrite(out/'phase0b_report.json',rep)
 (out/'phase0b_report.md').write_text('# MOVER Phase 0b report\n\n'+json.dumps(rep,indent=2,allow_nan=False)+'\n')
 # The compact transfer ZIP contains only intended derived files, not the local index.
 with zipfile.ZipFile(out/'mover_transfer_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted((out/'transfer').iterdir()):z.write(p,'transfer/'+p.name)
 # Independent export checks before discarding the temporary index.
 import pyarrow.parquet as pq
 schema=pq.read_schema(out/'transfer/mover_signal_minutes.parquet');assert not {'LOG_ID','MRN','minute','RECORDED_TIME'} & set(schema.names)
 assert pq.read_metadata(out/'transfer/mover_signal_minutes.parquet').num_rows==rep['transfer_bundle']['signal_minutes_rows']
 c=pd.read_csv(out/'transfer/mover_case_covariates.csv');assert c.case_idx.is_unique and not {'LOG_ID','MRN'} & set(c.columns)
 if not rep['U1_postop_icu']['cases_with_dedicated_postop_ICU_evidence']:assert c.postop_icu_transfer.isna().all()
 rep['validation']={'parquet_rows_and_schema':'passed','case_indices_unique':'passed','no_direct_identifiers_in_transfer_columns':'passed','unknown_outcome_not_encoded_zero':'passed','source_archives_size_mtime_unchanged':all(Path(p).stat().st_size==v['bytes'] and Path(p).stat().st_mtime_ns==v['mtime_ns'] for p,v in rep['source_metadata'].items())}
 assert rep['validation']['source_archives_size_mtime_unchanged'];Path(a.db).unlink();rep['temporary_derived_index_removed']=True;jswrite(out/'phase0b_report.json',rep)
 print(json.dumps(rep['overall_decision'],indent=2),flush=True);print('[0b] COMPLETE',rep['U2_joint_coverage']['eligible_cases_joint_ge30_cov70'],'joint-eligible cases',flush=True)
if __name__=='__main__':main()
