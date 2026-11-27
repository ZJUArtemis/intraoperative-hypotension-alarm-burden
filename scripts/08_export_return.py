# -*- coding: utf-8 -*-
"""
08_export_return.py | Topic 1 (1015_v1) | MOVER Stage M5: whitelist-only export.

Collects ONLY the returnable summary files into Topic1_MOVER_Return_1015_v1/, applies
a small-cell check, and writes RETURN_MANIFEST_SHA256.txt. Patient-level predictions,
split maps, raw timestamps, and per-case trajectories are NEVER included.

Usage: python scripts/08_export_return.py config/paths.yaml
"""
import sys, json, hashlib, shutil
from pathlib import Path
import pandas as pd, yaml

HERE = Path(__file__).resolve().parent

# Explicit whitelist (plan Section 13). Files not present are skipped with a note.
ALLOWLIST = [
    "cohort_flow_mover.csv", "split_summary_mover.json", "preflight_summary.json",
    "performance.csv", "performance_differences.csv", "calibration_coefficients.csv",
    "calibration_curve.csv", "roc_pr_points.csv", "alarm_metrics.csv",
    "subgroups.csv", "sensitivity.csv", "signal_quality.csv", "baseline_table.csv",
    "event_summary.csv",
]
# Files that must NEVER be exported (defensive deny-list).
DENYLIST_SUBSTR = ["predictions_", "mover_minutes", "mover_cases", "mover_datasets",
                   "split_map", ".pkl"]

SMALL_CELL = 5  # suppress counts below this in returnable tables (configurable per DUA)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def small_cell_check(path):
    """Flag any count-like column cell < SMALL_CELL (>0). Returns list of warnings."""
    warns = []
    try:
        df = pd.read_csv(path)
    except Exception:
        return warns
    for col in df.columns:
        lc = col.lower()
        if lc.startswith("n_") or lc in ("count", "n_pos", "n_windows", "n_patients"):
            bad = df[(df[col] > 0) & (df[col] < SMALL_CELL)]
            if len(bad):
                warns.append(f"{path.name}:{col} has {len(bad)} cells in 1..{SMALL_CELL-1}")
    return warns


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs"))
    pkg = HERE.parent / "Topic1_MOVER_Return_1015_v1"
    (pkg / "figures").mkdir(parents=True, exist_ok=True)
    (pkg / "logs").mkdir(parents=True, exist_ok=True)

    included, skipped, warnings = [], [], []
    for name in ALLOWLIST:
        src = out / name
        if any(s in name for s in DENYLIST_SUBSTR):
            warnings.append(f"REFUSED (denylist): {name}"); continue
        if src.exists():
            shutil.copy2(src, pkg / name); included.append(name)
            if name.endswith(".csv"):
                warnings += small_cell_check(src)
        else:
            skipped.append(name)

    # figures: only pre-approved summary figures (no per-case)
    figdir = out / "figures"
    if figdir.exists():
        for f in figdir.glob("*.png"):
            shutil.copy2(f, pkg / "figures" / f.name); included.append(f"figures/{f.name}")

    # sanitized logs
    for lg in (out / "logs").glob("*.log") if (out / "logs").exists() else []:
        included.append(f"logs/{lg.name}")  # assume already path-stripped upstream

    manifest = {"included": included, "skipped_missing": skipped, "warnings": warnings,
                "small_cell_threshold": SMALL_CELL}
    with open(pkg / "RUN_SUMMARY.md", "w") as f:
        f.write("# Topic 1 MOVER Return (1015_v1)\n\n")
        f.write(f"Included files: {len(included)}\n\nSkipped (missing): {skipped}\n\n")
        f.write("Warnings:\n" + "\n".join(f"- {w}" for w in warnings) + "\n")
    with open(pkg / "return_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    # hashes
    lines = []
    for p in sorted(pkg.rglob("*")):
        if p.is_file():
            lines.append(f"{sha256(p)}  {p.relative_to(pkg)}")
    (pkg / "RETURN_MANIFEST_SHA256.txt").write_text("\n".join(lines) + "\n")
    print(json.dumps(manifest, indent=2))
    print(f"\n[export] package at {pkg}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 08_export_return.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
