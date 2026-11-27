# -*- coding: utf-8 -*-
"""
make_v11_host_package.py | Topic 1 (1015_v1) | Build the v11 host-analysis zip.

Stages ONLY what the MOVER host needs to run the four v11 external analyses on its
already-present outputs/mover_datasets.pkl:
  - scripts/v11_host_run.py          (driver)
  - scripts/v11_host_mover_analyses.py (reference/spec of the same analyses)
  - models_ablation/{xgboost_unweighted,sequence_unweighted}/  (frozen UNWEIGHTED bundles)
  - src/common/ required modules (predictors, alarms, models, events, windows, metrics, ...)
  - HOST_RUN_INSTRUCTIONS.md, supplementary/S7_host_server_analyses.md
  - requirements-lock.txt, config/paths.example.yaml

NEVER ships: any MOVER/VitalDB data, outputs/, *.parquet data, physionet paths,
predictions, the frozen WEIGHTED models/ (already on the host from the validation bundle),
__pycache__. A deny-scan refuses to build if any data-like file is staged.

Usage: python3 scripts/make_v11_host_package.py
"""
import shutil, hashlib, zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "Topic1_MOVER_v11_HostAnalyses_1015v1"
STAGE = ROOT / "_package_v11host" / PKG

INCLUDE_FILES = [
    "scripts/v11_host_run.py",
    "scripts/v11_host_mover_analyses.py",
    "HOST_RUN_INSTRUCTIONS.md",
    "requirements-lock.txt",
    "manuscripts/kja/supplementary/S7_host_server_analyses.md",
]
INCLUDE_DIRS = [
    "models_ablation",
    "src/common",     # driver only needs src/common; deny-scan guards against data
]
# src files the driver imports (sanity-checked to exist after staging)
REQUIRED_SRC = ["src/common/predictors.py", "src/common/alarms.py", "src/common/models.py",
                "src/common/events.py", "src/common/windows.py", "src/common/metrics.py",
                "src/common/__init__.py"]

DENY_SUBSTR = ["physionet.org", "vitaldb_minutes", "vitaldb_cases", "vitaldb_split",
               "mover_minutes", "mover_cases", "mover_datasets", "mover_signal",
               "predictions_", "dry_run", ".parquet", "/outputs/"]
# synthetic fixtures are not shipped at all (src only); nothing exempt needed.


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_file(rel):
    src = ROOT / rel
    if not src.exists():
        raise SystemExit(f"missing required file: {rel}")
    dst = STAGE / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def stage_dir(rel):
    src = ROOT / rel
    if not src.exists():
        raise SystemExit(f"missing required dir: {rel}")
    for p in src.rglob("*"):
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        if p.is_file():
            dst = STAGE / p.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    for f in INCLUDE_FILES:
        stage_file(f)
    for d in INCLUDE_DIRS:
        stage_dir(d)

    for r in REQUIRED_SRC:
        if not (STAGE / r).exists():
            raise SystemExit(f"required src module not staged: {r}")

    # deny-scan: refuse to ship any data-like file
    bad = []
    for p in STAGE.rglob("*"):
        if p.is_file():
            rel = str(p.relative_to(STAGE))
            if any(s in rel for s in DENY_SUBSTR):
                bad.append(rel)
            else:
                # also scan small text files for raw physionet paths
                if p.suffix in (".py", ".md", ".yaml", ".txt") and p.stat().st_size < 200_000:
                    try:
                        if "physionet.org" in p.read_text(errors="ignore"):
                            bad.append(rel + " (contains physionet.org path)")
                    except Exception:
                        pass
    if bad:
        raise SystemExit(f"DENY-SCAN tripped, refusing to ship:\n  " + "\n  ".join(bad))

    # manifest
    lines = []
    for p in sorted(STAGE.rglob("*")):
        if p.is_file():
            lines.append(f"{sha256(p)}  {p.relative_to(STAGE)}")
    (STAGE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")

    stamp = datetime.now().strftime("%Y%m%d")
    zip_path = ROOT / f"{PKG}_{stamp}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(STAGE.rglob("*")):
            if p.is_file():
                z.write(p, Path(PKG) / p.relative_to(STAGE))

    n = sum(1 for p in STAGE.rglob("*") if p.is_file())
    print(f"PACKAGE: {zip_path}")
    print(f"files: {n}  size: {zip_path.stat().st_size/1e3:.1f} KB")
    print(f"sha256: {sha256(zip_path)}")


if __name__ == "__main__":
    main()
