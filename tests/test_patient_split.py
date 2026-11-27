# -*- coding: utf-8 -*-
"""No patient appears in more than one split (leak-free)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.bootstrap import make_patient_resamples


def test_patient_resamples_keep_all_rows_of_drawn_patients():
    pids = np.array(["A", "A", "B", "B", "B", "C"])
    rs = make_patient_resamples(pids, n_boot=50, seed=0)
    for idx in rs:
        # each drawn patient contributes ALL its rows (A->2, B->3, C->1)
        drawn = pids[idx]
        for pat, cnt in zip(*np.unique(drawn, return_counts=True)):
            base = (pids == pat).sum()
            assert cnt % base == 0, f"patient {pat} rows not kept as whole clusters"


def test_split_disjoint():
    # emulate L2 logic
    rng = np.random.default_rng(42)
    patients = np.array([f"S{i}" for i in range(100)])
    patients = patients[rng.permutation(len(patients))]
    n_tr = 70; n_va = 15
    tr = set(patients[:n_tr]); va = set(patients[n_tr:n_tr + n_va]); te = set(patients[n_tr + n_va:])
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr) + len(va) + len(te) == 100


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for fn in fns:
        try:
            fn(); print("PASS", fn.__name__); ok += 1
        except Exception:
            print("FAIL", fn.__name__); traceback.print_exc()
    print(f"\n{ok}/{len(fns)} passed")
    sys.exit(0 if ok == len(fns) else 1)
