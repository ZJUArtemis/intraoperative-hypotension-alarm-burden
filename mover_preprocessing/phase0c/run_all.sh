# MOVER Phase 0c runner — streams the archives, never decompresses.
#
#   bash run_all.sh --status   show what each step needs and what it costs
#   bash run_all.sh --probe    provenance only (fast, no flowsheet scan)
#   bash run_all.sh --emr      EMR audit only (M2/M3/M6/M7 + index reconstruction)
#   bash run_all.sh --flow     full flowsheet pass (M1b/M4/M5) — hours
#   bash run_all.sh --smoke    everything on 2 flowsheet parts (fixture-scale check)
#   bash run_all.sh --join     join outputs into the local exclusion lists
#   bash run_all.sh            probe + emr + flow + join, in order
set -euo pipefail
export PYTHONPATH="path/to/REDACTED_MOVER_MOUNT/analysis/topic8/.mover_phase0b_deps${PYTHONPATH:+:$PYTHONPATH}"

PY="${PY:-python3}"          # <-- edit for this server (must have pandas + pyarrow)
HERE="$(cd "$(dirname "$0")" && pwd)"
CFG="$HERE/config/paths.yaml"
get() { grep -E "^$1:" "$CFG" | head -1 | sed -E "s/^$1:[[:space:]]*//" | sed -E 's/^"(.*)"$/\1/' | sed -E "s/^'(.*)'$/\1/"; }
FLOW="$(get flowsheets)"; EMR="$(get emr)"

echo "=== MOVER Phase 0c ==="
echo "  python     : $PY"
echo "  flowsheets : $FLOW"
echo "  emr        : $EMR"
echo

case "${1:-}" in
  --status)
    echo "Steps, cost, and what each one settles:"
    echo
    echo "  00_provenance.py   archive hashes + member list + search for the old producer"
    echo "                     cost: SHA256 over both archives (minutes), search is I/O bound"
    echo "                     settles: M1a — input provenance; may FIND the missing producer"
    echo
    echo "  01_emr_audit.py    ASA raw audit, procedure/cardiothoracic flag, height/weight,"
    echo "                     complications census, case_idx/patient_idx rule reconstruction"
    echo "                     cost: minutes (reads <=231 MB tables, not the 171 GB archive)"
    echo "                     settles: M2, M3, M6, M7"
    echo
    echo "  02_flowsheet_pass.py  one forward pass over the 19-part flowsheet archive"
    echo "                     cost: ~20-40 min per the historical Phase 0b run (1.4B rows)"
    echo "                     settles: M1b (frozen rebuild + diff), M4, M5"
    ;;
  --probe)
    "$PY" "$HERE/src/00_provenance.py" --config "$CFG"
    ;;
  --emr)
    "$PY" "$HERE/src/01_emr_audit.py" --config "$CFG" ${2:-}
    ;;
  --flow)
    "$PY" "$HERE/src/02_flowsheet_pass.py" --config "$CFG" ${2:-}
    ;;
  --smoke)
    echo "[smoke] 2 flowsheet parts only. Requires tests/make_fixture.py output or a real"
    echo "        config pointing at a small archive. Point config/paths.yaml at the fixture"
    echo "        first, or pass --fixture to build one in a temporary directory and use it."
    bash "$HERE/tests/run_fixture_test.sh"
    ;;
  --join)
    "$PY" "$HERE/src/03_join_and_export.py" --config "$CFG"
    ;;
  *)
    "$PY" "$HERE/src/00_provenance.py" --config "$CFG"
    echo
    "$PY" "$HERE/src/01_emr_audit.py" --config "$CFG"
    echo
    "$PY" "$HERE/src/02_flowsheet_pass.py" --config "$CFG"
    echo
    "$PY" "$HERE/src/03_join_and_export.py" --config "$CFG"
    echo
    echo "=== DONE — send back everything under outputs/ ==="
    echo "  00_provenance.json / .md"
    echo "  01_emr_audit.json / .md   +  case_procedure_flags.csv"
    echo "  02_flowsheet_pass.json / .md  +  outputs/new_bundle/ (zipped)"
    echo "  03_join_and_export.json   +  case_exclusions.csv"
    ;;
esac
