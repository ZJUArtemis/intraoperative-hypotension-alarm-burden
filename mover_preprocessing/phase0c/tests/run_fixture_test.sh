# End-to-end self-test: build a synthetic MOVER-shaped fixture, point a temp config
# at it, and run 00/01/02. Nothing here touches real MOVER data.
set -euo pipefail

PY="${PY:-python3}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"     # package root
FIX="${FIX:-./mover_phase0c_fixture}"
WORK="${WORK:-./mover_phase0c_selftest}"

echo "=== Phase 0c self-test ==="
echo "  package : $HERE"
echo "  fixture : $FIX"
echo "  workdir : $WORK"

rm -rf "$FIX" "$WORK"
mkdir -p "$WORK"
"$PY" "$HERE/tests/make_fixture.py" --out "$FIX" --cases 40

cat > "$WORK/paths.yaml" <<EOF
flowsheets: $FIX/Epic_flowsheets_cleaned.tar.gz
emr: $FIX/EPIC_EMR.tar.gz
out: $WORK/outputs
work: $WORK/work
EOF

echo
echo "--- 00 provenance ---"
"$PY" "$HERE/src/00_provenance.py" --config "$WORK/paths.yaml" --no-search

echo
echo "--- 01 EMR audit ---"
"$PY" "$HERE/src/01_emr_audit.py" --config "$WORK/paths.yaml"

echo
echo "--- 02 flowsheet pass (smoke: 2 parts) ---"
"$PY" "$HERE/src/02_flowsheet_pass.py" --config "$WORK/paths.yaml" --smoke

echo
echo "--- 03 join and export ---"
"$PY" "$HERE/src/03_join_and_export.py" --config "$WORK/paths.yaml"

echo
echo "--- assertions ---"
"$PY" - "$WORK" <<'PYEOF'
import json, sys
from pathlib import Path
w = Path(sys.argv[1]); ok = True
def check(cond, msg):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok = ok and bool(cond)
p = w / "outputs/00_provenance.json"
check(p.exists(), "00_provenance.json written")
r = json.loads(p.read_text())
check(r["archives"]["flowsheets"]["n_members"] == 3, "fixture flowsheet members == 3")
e = json.loads((w / "outputs/01_emr_audit.json").read_text())
check(e["patient_information_shape"][0] > 40, "patient_information rows read")
check("cardiothoracic_pct_analysed" in e["M3_procedure_full_table"], "M3 cardiothoracic pct present")
check(e["M3_procedure_full_table"]["cardiothoracic_n_analysed"] not in (0, "0"), "some cardiothoracic cases detected")
check("bmi_quantiles" in e["M6_body_size_full_table"], "M6 BMI computed")
check(e["M6_body_size_full_table"]["height_with_leading_dot_inches"] not in (0, "0"), "M6 leading-dot inches found")
check("SMRTDTA_ELEM_VALUE_value_census" in e["M7_complications"], "M7 complication census present")
f = json.loads((w / "outputs/02_flowsheet_pass.json").read_text())
check(f["stream"]["case_minutes"] > 0, f"case-minutes produced ({f['stream']['case_minutes']})")
check("M4_synchrony" in f and f["M4_synchrony"]["minutes_with_both_MAP_and_BP"] > 0, "M4 synchrony measured")
check("M5_duplicates" in f, "M5 duplicates measured")
check(f["M1b_rebuild"]["cases"] > 0, f"rebuild bundle cases={f['M1b_rebuild']['cases']}")
check((w / "outputs/new_bundle/mover_signal_minutes.parquet").exists(), "rebuild parquet written")
check((w / "outputs/new_bundle/FROZEN_RULES.txt").exists(), "FROZEN_RULES.txt written")
import pandas as pd
s = pd.read_parquet(w / "outputs/new_bundle/mover_signal_minutes.parquet")
check(s.groupby("case_idx")["MAP"].apply(lambda x:x.notna().any()).all(), "all exported cases have finite MAP (R8)")
check(s["min_offset"].min() >= 0, "offsets non-negative")
check(list(s.columns) == ["case_idx", "min_offset", "MAP", "HR", "SBP", "DBP"], "rebuild schema exact")
j = json.loads((w / "outputs/03_join_and_export.json").read_text())
check("rebuild_indexing" in j, "03 produced a rebuilt-indexing exclusion")
check(j.get("n_ambiguous_fingerprints_dropped", 0) == 0, "no fingerprint ambiguity in fixture")
check((w / "outputs/case_exclusions.csv").exists(), "case_exclusions.csv written")
check(list(pd.read_csv(w / "outputs/case_exclusions.csv").columns) == ["case_idx"], "exclusion file is case_idx only")
bridge = pd.read_csv(w / "outputs/new_bundle/case_index_bridge.csv")
check("fingerprint" in bridge.columns, "bridge carries fingerprints")
check(not any(c.upper() in ("LOG_ID", "MRN") for c in bridge.columns), "bridge carries no identifiers")
print("\nSELF-TEST:", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
PYEOF
