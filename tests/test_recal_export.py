# -*- coding: utf-8 -*-
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.recal_export import historical_export_fields, recal_export_fields


def test_v3_export_uses_joint_intercept_for_r2():
    a_r1, a2, b2 = -2.9, -1.25, 0.82
    z = recal_export_fields("Z", a_r1, a2, b2)
    r1 = recal_export_fields("R1", a_r1, a2, b2)
    r2 = recal_export_fields("R2", a_r1, a2, b2)
    assert math.isnan(z["recal_a"]) and math.isnan(z["recal_b"])
    assert r1 == {"recal_a": -2.9, "recal_b": 1.0}
    assert r2 == {"recal_a": -1.25, "recal_b": 0.82}


def test_historical_mapping_wrote_r1_intercept_for_r2_and_z():
    a_r1, a2, b2 = -2.9, -1.25, 0.82
    hist_r2 = historical_export_fields("R2", a_r1, a2, b2)
    hist_z = historical_export_fields("Z", a_r1, a2, b2)
    assert hist_r2 == {"recal_a": -2.9, "recal_b": 0.82}
    assert hist_z == {"recal_a": -2.9, "recal_b": 1.0}
    # The historical R2 intercept column is not a2.
    assert hist_r2["recal_a"] != recal_export_fields("R2", a_r1, a2, b2)["recal_a"]
