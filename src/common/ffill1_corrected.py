# -*- coding: utf-8 -*-
"""Corrected <=1-minute forward-fill used by the 2026-10-27 Air local adapter.

This module is a 2026-11-16 extraction of air_local_adapter_20261027/run_local.py
`ffill_one`. It is NOT a silent rewrite of the historical shipped
`src/common/events.py::_ffill_one`.

Historical shipped `_ffill_one` marks a just-filled minute as observed and can
therefore propagate fill across a consecutive missing run (a gap of 2+ minutes
may be reported as fully filled). The corrected function fills only minutes
whose immediately preceding minute was originally observed.

To reproduce the Air ffill1 sensitivity path, monkeypatch
`common.events._ffill_one` with `ffill_one` from this module, as the adapter did.
This correction does not apply to the strict primary analysis, labels, or
risk-set construction.
"""
import numpy as np


def ffill_one(vals, obs):
    """Forward-fill isolated 1-minute input gaps only.

    Returns (filled_vals, ok) where ok is True iff every missing minute was
    filled from an originally observed predecessor (no gap longer than 1).
    """
    vals = vals.copy()
    original = np.asarray(obs, bool)
    missing = ~original
    fill = missing & np.r_[False, original[:-1]]
    ii = np.flatnonzero(fill)
    vals[ii] = vals[ii - 1]
    return vals, bool((original | fill).all())
