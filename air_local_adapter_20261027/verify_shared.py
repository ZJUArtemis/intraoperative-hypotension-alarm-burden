import pickle,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
C=Path('path/to/LOCAL_CACHE')
audit={}
for n in [624290,2577574]:
    a=pickle.load((C/f'windows_{n}_H5_ff0.pkl').open('rb'))
    b=pickle.load((C/f'windows_{n}_H5_ff1.pkl').open('rb'))
    ai=pd.MultiIndex.from_arrays([a['case_id'],a['t']]);bi=pd.MultiIndex.from_arrays([b['case_id'],b['t']])
    assert ai.is_unique and bi.is_unique
    ix=bi.get_indexer(ai);assert (ix>=0).all()
    for k in ['X_map','X_hr','y','case_id','patient_group_id','t']:assert np.array_equal(a[k],b[k][ix]),k
    for cid in a['event_starts']:assert np.array_equal(a['event_starts'][cid],b['event_starts'][cid])
    audit['cal' if n==624290 else 'test']={'shared_strict_windows':len(ix),'ffill_windows':len(b['y']),'all_shared_inputs_labels_events_identical':True}
    print(audit,flush=True)
root=Path(__file__).resolve().parents[1]
(root/'local_work/SHARED_WINDOW_AUDIT.json').write_text(json.dumps(audit,indent=2))
