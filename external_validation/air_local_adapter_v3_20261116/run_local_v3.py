# -*- coding: utf-8 -*-
"""New 2026-11-16 Air adapter. Historical run_local.py is not modified.

Explicitly binds the v3 host driver (R2 export mapping). Intended for a later full host run if needed.
The primary H5 re-export uses bspc/04_host_package/run_h5_primary_reexport.py and
does not require this file to overwrite any historical entry point.
"""
import os, sys, logging, ctypes, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PKG = Path(os.environ.get("BJAN_CODE_PACKAGE") or HERE.parents[1])
HOST_DRIVER = PKG / "external_validation" / "bspc" / "04_host_package"
if not HOST_DRIVER.is_dir():
    HOST_DRIVER = PKG / "bspc" / "04_host_package"
sys.path.insert(0, str(PKG / "src"))
sys.path.insert(0, str(HOST_DRIVER))
sys.path.insert(0, str(HERE))

# Explicit new-driver import (not bspc_host_run).
import bspc_host_run_v3 as D  # noqa: E402
import bspc_evallib as E  # noqa: E402
from common import events  # noqa: E402
from common.ffill1_corrected import ffill_one as ffill_one_corrected  # noqa: E402


def _maybe_patch_ffill(enable: bool):
    """Subsequent ffill1 verification only. Default off for primary re-export."""
    if not enable:
        return {"ffill_patch": "not_applied_primary_strict"}
    events._ffill_one = ffill_one_corrected
    assert not ffill_one_corrected(np.array([70.0, np.nan, np.nan]), np.array([1, 0, 0]))[1]
    assert ffill_one_corrected(np.array([70.0, np.nan, 72.0]), np.array([1, 0, 1]))[1]
    return {"ffill_patch": "ffill1_corrected_subsequent_verification"}


def resolve_simulator():
    """Return (sim_fn_or_None, record). Never pretend a dylib was found."""
    rec = {"simulator": None, "dylib_path": None, "compiled": False, "source": None}
    env = os.environ.get("BJAN_ALARM_DYLIB", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.extend([
        HERE / "alarm_fast.dylib",
        Path(os.environ.get("BJAN_HIST_HOST_PACKAGE", "")) / "local_work" / "alarm_fast.dylib",
    ])
    dylib = next((p for p in candidates if p and p.is_file() and p.stat().st_size > 0), None)
    cpp = HERE / "alarm_fast.cpp"
    rec["source"] = str(cpp) if cpp.is_file() else None
    if dylib is None and cpp.is_file():
        built = HERE / "alarm_fast_built_20261116.dylib"
        if not built.exists():
            cmd = ["clang++", "-O3", "-shared", "-o", str(built), str(cpp)]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                rec["compiled"] = True
                rec["compile_cmd"] = cmd
            except Exception as e:
                rec["compile_error"] = f"{type(e).__name__}: {e}"
                built = None
        if built is not None and built.is_file():
            dylib = built
    if dylib is not None and dylib.is_file():
        rec["simulator"] = "native_dylib"
        rec["dylib_path"] = str(dylib)
        rec["dylib_bytes"] = dylib.stat().st_size
        rec["note"] = (
            "Using a dylib file that was found or compiled in this session. "
            "This is not automatically the historical 2026-10-27 alarm_fast.dylib "
            "unless the path and hash are shown to match that binary."
        )
        return dylib, rec
    rec["simulator"] = "python_reference_bspc_evallib._sim_prepared"
    rec["note"] = (
        "Historical alarm_fast.dylib was not found. alarm_fast.cpp is available "
        "but no usable dylib was produced. Falling back to the reference Python "
        "simulator in bspc_evallib._sim_prepared."
    )
    return None, rec


def attach_native_simulator(dylib_path: Path):
    lib = ctypes.CDLL(str(dylib_path))
    ptr = np.ctypeslib.ndpointer
    lib.simulate.argtypes = [
        ptr(np.int64, flags="C_CONTIGUOUS"),
        ptr(np.float64, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ptr(np.int64, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ptr(np.int64, flags="C_CONTIGUOUS"),
        ptr(np.int64, flags="C_CONTIGUOUS"),
    ]
    sim_orig = E._sim_prepared
    checks = 0

    def sim(pack, thr, silence=10, match_window=5):
        nonlocal checks
        t, s, es = pack
        if not len(t):
            return None
        t = np.ascontiguousarray(t, dtype=np.int64)
        s = np.ascontiguousarray(s, dtype=np.float64)
        es = np.ascontiguousarray(es, dtype=np.int64)
        out = np.zeros(8, np.int64)
        leads = np.empty(len(t), np.int64)
        lib.simulate(t, s, len(t), es, len(es), float(thr), silence, match_window, out, leads)
        ll = leads[: out[2]].tolist()
        keys = [
            "n_decision_points", "n_alarms", "n_valid_alarms", "n_extra_alarms",
            "n_events", "n_events_detectable", "n_events_detected",
        ]
        r = {k: int(v) for k, v in zip(keys, out)}
        r["leads"] = ll
        r.update({f"n_detected_lead_ge_{k}": sum(v >= k for v in ll) for k in E.LEAD_KS})
        if checks < 3000:
            assert r == sim_orig(pack, thr, silence, match_window), "native simulator mismatch"
            checks += 1
        return r

    E._sim_prepared = sim
    return {"attached": True, "checked_against_python_first_n": 3000}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print("This file is the v3 adapter binder, not the primary H5 re-export entry point.")
    print("Use bspc/04_host_package/run_h5_primary_reexport.py on the Air machine.")
    print("Imported driver:", getattr(D, "__file__", D))
    _maybe_patch_ffill(False)
    _, rec = resolve_simulator()
    print(rec)
