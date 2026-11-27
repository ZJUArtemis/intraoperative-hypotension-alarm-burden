import sys,pickle,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).parent))
import run_local as L
rng=np.random.default_rng(27)
for i in range(600):
    n=int(rng.integers(1,300));t=np.sort(rng.choice(600,n,replace=False)).astype(np.int64)
    s=rng.uniform(size=n);es=np.sort(rng.choice(600,int(rng.integers(0,60)),replace=False)).astype(np.int64)
    sil=int(rng.choice([5,10,15]));thr=float(rng.uniform())
    assert L.sim((t,s,es),thr,sil,5)==L.sim_orig((t,s,es),thr,sil,5)
print('600 randomized native-vs-original alarm cases passed',flush=True)
F=L.ROOT.parent/'Topic1_MOVER_Validation_1015_v1/fixtures'
ds=pickle.load((F/'synthetic_test_ds.pkl').open('rb'));gold=pd.read_csv(F/'expected_predictions.csv')
for nm in ['map_only','trend_lr','xgboost','sequence']:
    p=L.predict(L.ROOT/'models',nm,L.P.load_bundle(L.ROOT/'models',nm),ds)
    assert np.allclose(p,gold['p_'+nm].to_numpy(),atol=1e-5),nm
    print('golden inference passed: '+nm,flush=True)
