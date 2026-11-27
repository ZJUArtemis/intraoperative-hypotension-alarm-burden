"""Targeted tests for exact boundaries, conflicts, finite-value ties and collisions."""
import io,tarfile,tempfile,sys,importlib.util
from pathlib import Path
import pandas as pd,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import build_bridge
spec=importlib.util.spec_from_file_location('flow',Path(__file__).resolve().parents[1]/'src/02_flowsheet_pass.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
def archive(p,name,df):
 b=df.to_csv(index=False).encode()
 with tarfile.open(p,'w:gz') as t:
  m=tarfile.TarInfo(name);m.size=len(b);t.addfile(m,io.BytesIO(b))
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);rows=[]
 for lid,mrn,start,end in [('A','P1','2021-01-01 07:00:30','2021-01-01 08:00:30'),('B','P2','2021-01-01 07:00:00','2021-01-01 08:00:00'),('B','P3','2021-01-01 07:00:00','2021-01-01 08:00:00')]:
  rows.append(dict(LOG_ID=lid,MRN=mrn,IN_OR_DTTM=start,OUT_OR_DTTM=end,BIRTH_DATE='50',SEX='Male',HEIGHT="5' 10",WEIGHT='2800',ASA_RATING_C='3',ICU_ADMIN_FLAG='No',PRIMARY_ANES_TYPE_NM='General'))
 archive(p/'emr.tar.gz','patient_information.csv',pd.DataFrame(rows));win=f.load_surgery_windows(p/'emr.tar.gz');assert win.log_id.tolist()==['A']
 rs=[]
 for time,label,val in [('07:00:10','MAP-ART A-line','777'),('07:00:40','MAP-ART A-line','90'),('07:00:40','MAP-ART A-line','95'),('07:00:41','MAP-ART A-line','inf'),('07:01:10','Heart Rate','75'),('08:00:40','MAP-ART A-line','888'),('07:00:40','BP-ART A-line','130/70'),('07:00:40','BP-ART A-line','140/80')]:
  rs.append(dict(LOG_ID='A',RECORDED_TIME='2021-01-01 '+time,FLO_DISPLAY_NAME=label,MEAS_VALUE=val,RECORD_TYPE='INTRA-OP'))
 archive(p/'flow.tar.gz','part.csv',pd.DataFrame(rs));parts,meta=f.stream_flowsheets(p/'flow.tar.gz',win,chunksize=2);d=f.aggregate(parts);assert meta['within_window_rows']==6
 assert d.loc[d.n_MAP.notna(),'MAP_last'].item()==95;assert d.loc[d.n_SBP.notna(),'SBP_last'].item()==140;assert d.loc[d.n_DBP.notna(),'DBP_last'].item()==80
 assert d.MAP_last.isna().sum()==1;assert len(d)==2
 cov=pd.DataFrame(dict(age=[50.,50.],sex_male=[1.,1.],height_m=[1.7,1.7],weight_kg=[70.,70.],asa=[3.,3.],duration_min=[60.,60.]))
 bridge,stats=build_bridge(cov,cov,pd.Series([100,101]));assert bridge.historical_case_idx.isna().all()
 print('PASS: exact OR seconds, conflicting MRN exclusion, latest finite value, physical ties, intact BP, missing MAP retention, collision rejection')
spec=importlib.util.spec_from_file_location('emr',Path(__file__).resolve().parents[1]/'src/01_emr_audit.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
assert e.classify_procedure('EGD (ESOPHAGOGASTRODUODENOSCOPY)')!='cardiothoracic'
assert e.classify_procedure('LOBECTOMY, LIVER, RIGHT, TOTAL')!='cardiothoracic'
assert e.classify_procedure('LOBECTOMY, THYROID')!='cardiothoracic'
assert e.classify_procedure('LOBECTOMY, LUNG, ROBOT-ASSISTED')=='cardiothoracic'
assert e.classify_procedure('CABG (CORONARY ARTERY BYPASS GRAFT)')=='cardiothoracic'
t=pd.DataFrame({'LOG_ID':['A','B'],'ASA_RATING_C':['3','3'],'ASA_RATING':['Severe Systemic Disease','3E']});assert e.m2_asa(t,set())['text_with_E_suffix']==1
print('PASS: E suffix token detection and obvious procedure false-match corrections')
