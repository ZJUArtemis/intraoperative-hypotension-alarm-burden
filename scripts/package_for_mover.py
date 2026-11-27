# -*- coding: utf-8 -*-
"""
package_for_mover.py | Topic 1 (1015_v1) | Build the transferable MOVER bundle.

Copies ONLY what the MOVER server needs (code, frozen models, config, tests, fixtures,
docs) into a staging dir, writes MANIFEST_SHA256.txt, and tars it to
Topic1_MOVER_Validation_1015_v1.tar.gz.

EXCLUDED (never shipped): any VitalDB data/outputs, the dry_run scratch, raw data,
__pycache__, and the return package. Verified by an explicit deny-scan before tarring.

Usage: python scripts/package_for_mover.py
"""
import sys, shutil, hashlib, tarfile, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "Topic1_MOVER_Validation_1015_v1"
STAGE = ROOT / "_package" / PKG_NAME

# Directories/files to INCLUDE (relative to ROOT).
INCLUDE_DIRS = ["src", "scripts", "config", "tests", "fixtures", "models"]
INCLUDE_FILES = ["README.md", "PROTOCOL_1015_v1.md", "requirements-lock.txt",
                 "run_preflight.sh", "run_validation.sh", "run_export.sh"]
# MOVER server-only scripts: the L* local scripts are not needed there, but shipping
# them is harmless and documents provenance. We DROP L1 (needs VitalDB) + L5 scratch.
DROP_SCRIPTS = {"L1_rebuild_vitaldb.py"}
# Deny patterns: if any staged file matches, refuse to package.
DENY_SUBSTR = ["vitaldb_minutes", "vitaldb_cases", "vitaldb_split",
               "physionet.org", "dry_run", "predictions_", "mover_minutes",
               "mover_cases", "mover_datasets"]
# Known-safe code paths exempt from the deny-scan (pure code / synthetic only).
# L5_dry_run.py trips "dry_run" by name but ships no data; it re-verifies frozen
# inference against the synthetic golden predictions on the MOVER server too.
ALLOW_PATHS = {"scripts/L5_dry_run.py"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_tree(src, dst):
    for p in src.rglob("*"):
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        if p.is_file():
            rel = p.relative_to(src)
            if src.name == "scripts" and rel.name in DROP_SCRIPTS:
                continue
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)


def main():
    if not (ROOT / "models" / "model_manifest.json").exists():
        raise SystemExit("models/ not frozen (run L3) — refusing to package")
    if not (ROOT / "models" / "thresholds.json").exists():
        raise SystemExit("models/thresholds.json missing (run L4) — refusing to package")

    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    for d in INCLUDE_DIRS:
        src = ROOT / d
        if src.exists():
            copy_tree(src, STAGE / d)
    for f in INCLUDE_FILES:
        src = ROOT / f
        if src.exists():
            shutil.copy2(src, STAGE / f)

    # provide a ready-to-edit paths.yaml name hint
    ex = STAGE / "config" / "paths.example.yaml"
    if ex.exists():
        shutil.copy2(ex, STAGE / "config" / "paths.yaml")

    # deny-scan
    bad = []
    for p in STAGE.rglob("*"):
        if p.is_file() and any(s in str(p.relative_to(STAGE)) for s in DENY_SUBSTR):
            bad.append(str(p.relative_to(STAGE)))
    # fixtures are synthetic -> allowed even though names contain 'mover'
    bad = [b for b in bad if not b.startswith("fixtures/")]
    # known-safe code paths (ship code, not data)
    bad = [b for b in bad if b not in ALLOW_PATHS]
    if bad:
        raise SystemExit(f"DENY-SCAN tripped, refusing to ship: {bad}")

    # manifest
    lines = []
    for p in sorted(STAGE.rglob("*")):
        if p.is_file():
            lines.append(f"{sha256(p)}  {p.relative_to(STAGE)}")
    (STAGE / "MANIFEST_SHA256.txt").write_text("\n".join(lines) + "\n")

    # tar
    tar_path = ROOT / f"{PKG_NAME}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(STAGE, arcname=PKG_NAME)

    n_files = sum(1 for p in STAGE.rglob("*") if p.is_file())
    size_mb = tar_path.stat().st_size / 1e6
    print(json.dumps({"package": str(tar_path), "staged_files": n_files,
                      "tar_size_mb": round(size_mb, 2),
                      "manifest": "MANIFEST_SHA256.txt"}, indent=2))
    print(f"\n[package] verify after transfer with:  sha256sum -c MANIFEST_SHA256.txt")


if __name__ == "__main__":
    main()
