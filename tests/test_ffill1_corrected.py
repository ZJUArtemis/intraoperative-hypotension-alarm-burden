# -*- coding: utf-8 -*-
"""Document historical shipped _ffill_one behaviour vs the Air-corrected function."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.events import _ffill_one as shipped_ffill_one
from common.ffill1_corrected import ffill_one as corrected_ffill_one


def test_corrected_rejects_two_minute_gap():
    vals, ok = corrected_ffill_one(np.array([70.0, np.nan, np.nan]), np.array([1, 0, 0]))
    assert ok is False


def test_corrected_fills_isolated_one_minute_gap():
    vals, ok = corrected_ffill_one(np.array([70.0, np.nan, 72.0]), np.array([1, 0, 1]))
    assert ok is True
    assert vals[1] == 70.0


def test_historical_shipped_ffill_propagates_across_two_minute_gap():
    """The historical helper incorrectly reports a 2-minute gap as fully filled.

    This asserts the known shipped behaviour so a later silent "fix in place"
    would fail this test. Do not "correct" events.py to make this test fail.
    """
    vals, ok = shipped_ffill_one(np.array([70.0, np.nan, np.nan]), np.array([1, 0, 0]))
    assert ok is True
    assert vals[1] == 70.0 and vals[2] == 70.0
