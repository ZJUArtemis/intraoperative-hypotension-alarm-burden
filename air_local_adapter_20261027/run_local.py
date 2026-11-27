"""Local runtime adapter. Shipped driver/evaluation/constants remain unchanged."""
import sys, os, json, pickle, hashlib, subprocess, logging, ctypes, shutil
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import bspc_host_run as D
import bspc_evallib as E
from common import events, predictors as P
CACHE=Path('path/to/LOCAL_CACHE');CACHE.mkdir(exist_ok=True)
OLD=ROOT.parent/'Topic1_MOVER_Validation_1015_v1/outputs'

def ffill_one(vals,obs):
    vals=vals.copy(); original=np.asarray(obs,bool)
    missing=~original
    fill=missing & np.r_[False,original[:-1]]
    ii=np.flatnonzero(fill);vals[ii]=vals[ii-1]
    return vals,bool((original|fill).all())
events._ffill_one=ffill_one
assert not ffill_one(np.array([70.,np.nan,np.nan]),np.array([1,0,0]))[1]
assert ffill_one(np.array([70.,np.nan,72.]),np.array([1,0,1]))[1]

build_orig=D.build_dataset
def build(df,spec,allow_ffill=False):
    key=f'windows_{len(df)}_H{spec.horizon}_ff{int(allow_ffill)}.pkl'
    path=CACHE/key
    if path.exists():return pickle.load(path.open('rb'))
    logging.info('building '+key)
    ds=build_orig(df,spec,allow_ffill=allow_ffill)
    if spec.horizon==5 and not allow_ffill:
        prior=pickle.load((OLD/'mover_datasets.pkl').open('rb'))
        subset='cal' if len(ds['y'])==len(prior['cal']['y']) else 'test'
        for k in ['X_map','X_hr','y','case_id','patient_group_id','t']:
            assert np.array_equal(ds[k],prior[subset][k]),('strict rebuild mismatch',subset,k)
        for k,v in ds['event_starts'].items():assert np.array_equal(v,prior[subset]['event_starts'][k])
        logging.info('H5 rebuild exactly matches original '+subset)
    with path.open('wb') as f:pickle.dump(ds,f);f.flush();os.fsync(f.fileno())
    return ds
D.build_dataset=build

predict_orig=P.predict
def predict(mdir,name,bundle,ds):
    h=hashlib.sha256()
    for k in ['X_map','X_hr']:h.update(np.ascontiguousarray(ds[k]).tobytes())
    dh=h.hexdigest(); mh=hashlib.sha256(json.dumps(bundle,sort_keys=True).encode())
    for k in ['model_file','state_file']:
        if k in bundle:mh.update((Path(mdir)/bundle[k]).read_bytes())
    path=CACHE/f'pred_{dh}_{mh.hexdigest()}.npy'
    if path.exists():return np.load(path)
    logging.info(f'inference {Path(mdir).name}/{name}: {len(ds["y"])} windows')
    if name=='sequence':
        inp=CACHE/f'input_{dh}.npz';np.savez(inp,X_map=ds['X_map'],X_hr=ds['X_hr'])
        subprocess.run([sys.executable,str(ROOT/'local_work/sequence_worker.py'),str(Path(mdir).resolve()),str(inp),str(path)],check=True)
        inp.unlink();p=np.load(path)
    else:
        p=predict_orig(mdir,name,bundle,ds)
        with path.open('wb') as f:np.save(f,p);f.flush();os.fsync(f.fileno())
    assert len(p)==len(ds['y']) and np.isfinite(p).all()
    assert np.array_equal(p,np.load(path))
    return p
P.predict=predict

lib=ctypes.CDLL(str(ROOT/'local_work/alarm_fast.dylib'))
ptr=np.ctypeslib.ndpointer
lib.simulate.argtypes=[ptr(np.int64,flags='C_CONTIGUOUS'),ptr(np.float64,flags='C_CONTIGUOUS'),ctypes.c_int,ptr(np.int64,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_double,ctypes.c_int,ctypes.c_int,ptr(np.int64,flags='C_CONTIGUOUS'),ptr(np.int64,flags='C_CONTIGUOUS')]
sim_orig=E._sim_prepared
checks=0
def sim(pack,thr,silence=10,match_window=5):
    global checks
    t,s,es=pack
    if not len(t):return None
    t=np.ascontiguousarray(t,dtype=np.int64);s=np.ascontiguousarray(s,dtype=np.float64);es=np.ascontiguousarray(es,dtype=np.int64)
    out=np.zeros(8,np.int64);leads=np.empty(len(t),np.int64)
    lib.simulate(t,s,len(t),es,len(es),float(thr),silence,match_window,out,leads)
    ll=leads[:out[2]].tolist()
    keys=['n_decision_points','n_alarms','n_valid_alarms','n_extra_alarms','n_events','n_events_detectable','n_events_detected']
    r={k:int(v) for k,v in zip(keys,out)};r['leads']=ll
    r.update({f'n_detected_lead_ge_{k}':sum(v>=k for v in ll) for k in E.LEAD_KS})
    if checks<3000:
        assert r==sim_orig(pack,thr,silence,match_window),'native simulator mismatch'
        checks+=1
    return r
E._sim_prepared=sim

# Repeated budgets use identical candidates; memoize only the current CAL sweep.
select_orig=E.select_threshold_fast
last_packs=None;last_cache={}
def select(packs,cap_extra_per_hour,**kwargs):
    global last_packs,last_cache
    if packs is not last_packs:last_packs=packs;last_cache={}
    sig=tuple(sorted(kwargs.items()))
    if sig not in last_cache:
        orig=E._sim_prepared; results={}
        def memo(pack,thr,silence=10,match_window=5):
            key=(id(pack),thr,silence,match_window)
            if key not in results:results[key]=orig(pack,thr,silence,match_window)
            return results[key]
        E._sim_prepared=memo
        try:ans={b:select_orig(packs,b,**kwargs) for b in E.BUDGETS}
        finally:E._sim_prepared=orig
        last_cache[sig]=ans
    return last_cache[sig][cap_extra_per_hour]
E.select_threshold_fast=select

if __name__=='__main__':
    minutes_path=CACHE/'mover_minutes_by_subset.pkl'
    if not minutes_path.exists():
        m=pd.read_parquet(OLD/'mover_minutes.parquet');p=np.array(sorted(m.patient_group_id.unique()))
        p=p[np.random.default_rng(42).permutation(len(p))];cal=set(p[:round(.2*len(p))])
        ds=pickle.load((OLD/'mover_datasets.pkl').open('rb'))
        for sub,subset in [('cal',cal),('test',set(p)-cal)]:assert set(ds[sub]['patient_group_id'])<=subset
        mm={'cal':m[m.patient_group_id.isin(cal)],'test':m[~m.patient_group_id.isin(cal)]}
        with minutes_path.open('wb') as f:pickle.dump(mm,f)
        del m,mm,ds
    sys.argv=[str(ROOT/'bspc_host_run.py'),'--datasets',str(OLD/'mover_datasets.pkl'),'--minutes_pickle',str(minutes_path),'--models_bspc',str(ROOT/'models_bspc'),'--models_frozen',str(ROOT/'models'),'--out',str(ROOT/'outputs/full_run')]
    D.main()
