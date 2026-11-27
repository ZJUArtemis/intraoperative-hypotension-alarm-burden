# -*- coding: utf-8 -*-
"""
Script: 00_provenance.py | Phase 0c / M1a | Purpose:
    Establish a closure on *input* provenance for the MOVER extraction.

    Nothing here reads the flowsheets for values. It answers, on the machine
    that actually holds the archives:
      1. What exactly are the input archives? (path, bytes, mtime, SHA256)
      2. What is inside them? (member list + sizes, shard manifests)
      3. Which shard-generation date do the flowsheets carry?
      4. Is any previously-recorded hash (script / package) present on this
         machine? Can the historical producer be located or ruled out?

    Writes small JSON/MD only. Never writes inside the archive directories.

Usage:
    python 00_provenance.py --config config/paths.yaml
    python 00_provenance.py --config config/paths.yaml --no-hash   # skip SHA256 (fast)
"""
import argparse
import os
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (HEX16, PKG, cfg_paths, git_free_env, log, read_config, sha256_file, write_json)

# Hashes recorded in the historical Phase 0b report and package manifest.
# Used ONLY to search this machine for the missing producer; never asserted as truth.
RECORDED = {
    "phase0b_code_sha256": "670150204fe1f468dfdf0430a5c9074079b55c2bcc5ca8d2af64cd24d9484deb",
    "phase0b_input_package_sha256": "121338e79a2a998fa46239589e4b3275fb49b7a9221cdcd868b926341b6a4871",
    "local_copy_sha256_prefix": "7bae8042c2cc5239",
}
SEARCH_ROOTS = ['path/to/REDACTED_MOVER_MOUNT/MOVER', 'path/to/REDACTED_MOVER_MOUNT/analysis/topic8', 'path/to/REDACTED_TMP/mover_phase0c_20261014']
SEARCH_SUFFIXES = (".py", ".json", ".log", ".md", ".txt", ".yaml", ".yml", ".sh", ".zip", ".tar.gz")


def inventory(path):
    p = Path(path)
    out = {"path": str(p), "exists": p.exists()}
    if not p.exists():
        return out
    st = p.stat()
    out.update(bytes=st.st_size, mtime=st.st_mtime, mtime_iso=__import__("datetime").datetime.fromtimestamp(st.st_mtime).isoformat())
    try:
        with tarfile.open(p, "r|gz") as tf:
            members = []
            for m in tf:
                if m.isfile():
                    members.append({"name": m.name, "bytes": m.size})
            out["n_members"] = len(members)
            out["members"] = members[:400]
            out["members_truncated"] = len(members) > 400
            out["total_uncompressed_bytes"] = int(sum(m["bytes"] for m in members))
    except Exception as e:
        out["tar_error"] = repr(e)
    return out


def find_producer():
    """Search this machine for the historical producer script and inputs."""
    hits, by_hash = [], {}
    for root in SEARCH_ROOTS:
        if not Path(root).exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", "node_modules", "proc", "sys"}]
            if dirpath.startswith("/proc") or dirpath.startswith("/sys"):
                continue
            for fn in filenames:
                fp = Path(dirpath) / fn
                try:
                    if fp.stat().st_size > 400 * (1 << 20):
                        continue
                    if re.search(r"phase0b|phase_0b|producer|manifest|execution", fn, re.I) and fn.lower().endswith(SEARCH_SUFFIXES) and fp.stat().st_size < 2*(1<<20):
                        try:
                            txt = fp.read_bytes()
                        except Exception:
                            continue
                        found = [h for h in (RECORDED["phase0b_code_sha256"], RECORDED["phase0b_input_package_sha256"]) if h in txt.decode("utf-8", "ignore")]
                        for h in found:
                            if h.startswith(RECORDED["phase0b_code_sha256"][:16]) or \
                               h.startswith(RECORDED["phase0b_input_package_sha256"][:16]):
                                by_hash.setdefault(h, []).append(str(fp))
                    # name-based candidates for the producer itself
                    if fn in ("phase0b_joint_coverage.py", "phase0b_report.json", "TRANSFER_README.md") or \
                       re.search(r"phase0b|phase_0b|phase0b_full", fn, re.I):
                        try:
                            hits.append({"file": str(fp), "bytes": fp.stat().st_size,
                                         "sha256": sha256_file(fp) if fp.stat().st_size < 40 * (1 << 20) else None,
                                         "mtime_iso": __import__("datetime").datetime.fromtimestamp(
                                             fp.stat().st_mtime).isoformat()})
                        except Exception:
                            pass
                except Exception:
                    continue
    return {"hash_reference_hits": by_hash, "name_based_candidates": hits[:200],
            "n_name_based_candidates": len(hits), "search_roots": [r for r in SEARCH_ROOTS if Path(r).exists()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PKG / "config/paths.yaml"))
    ap.add_argument("--no-hash", action="store_true", help="skip SHA256 (fast; provenance incomplete)")
    ap.add_argument("--no-search", action="store_true", help="skip the filesystem search for the old producer")
    a = ap.parse_args()

    cfg = read_config(a.config)
    out, work = cfg_paths(cfg)
    out.mkdir(parents=True, exist_ok=True)
    log(f"package root : {PKG}")
    log(f"output dir   : {out}")

    rep = {"generated": __import__("datetime").datetime.now().isoformat(), "environment": git_free_env(),
           "package_root": str(PKG), "config_file": str(a.config), "recorded_hashes": RECORDED}

    log("=== 1/3 archive inventory ===")
    rep["archives"] = {}
    for key in ("flowsheets", "emr"):
        p = cfg.get(key)
        log(f"  {key}: {p}")
        rep["archives"][key] = inventory(p) if p else {"error": "not set in config"}

    if not a.no_hash:
        log("=== 2/3 archive SHA256 (slow: full read) ===")
        rep["archive_sha256"] = {}
        for key in ("flowsheets", "emr"):
            p = cfg.get(key)
            if p and Path(p).exists() and not rep["archives"][key].get("tar_error"):
                log(f"  hashing {key} ...")
                rep["archive_sha256"][key] = sha256_file(p)
                log(f"  {key} sha256 = {rep['archive_sha256'][key]}")

    if not a.no_search:
        log("=== 3/3 searching this machine for the historical producer ===")
        rep["producer_search"] = find_producer()
        rep["producer_search"]["scope_note"] = "Targeted search of MOVER and topic8 plus current package; not a machine-wide proof of absence."
        log(f"  name-based candidates: {rep['producer_search']['n_name_based_candidates']}")
    else:
        rep["producer_search"] = {"skipped": True}

    write_json(out / "00_provenance.json", rep)

    md = ["# MOVER Phase 0c — input provenance", "", f"Generated: {rep['generated']}", "",
          "## Archives", ""]
    for k, v in rep["archives"].items():
        md += [f"### `{k}`", "", f"- path: `{v.get('path')}`",
               f"- exists: {v.get('exists')}", f"- bytes: {v.get('bytes')}",
               f"- mtime: {v.get('mtime_iso')}",
               f"- members: {v.get('n_members')} (uncompressed {v.get('total_uncompressed_bytes')} bytes)",
               f"- error: {v.get('tar_error')}", ""]
        for m in (v.get("members") or [])[:40]:
            md.append(f"  - `{m['name']}` — {m['bytes']:,} B")
        if v.get("members_truncated"):
            md.append("  - … (truncated)")
        md.append("")
    if "archive_sha256" in rep:
        md += ["## Archive SHA256", ""] + [f"- `{k}`: `{v}`" for k, v in rep["archive_sha256"].items()] + [""]
    md += ["## Where the historical producer hash was looked for", ""]
    ps = rep.get("producer_search", {})
    md += [f"- roots searched: {ps.get('search_roots')}",
           f"- name-based candidates: {ps.get('n_name_based_candidates')}",
           f"- reference-hash hits: {ps.get('hash_reference_hits')}"]
    (out / "00_provenance.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== PROVENANCE SUMMARY ===")
    for k, v in rep["archives"].items():
        print(f"  {k}: exists={v.get('exists')} bytes={v.get('bytes')} members={v.get('n_members')}")
    if "archive_sha256" in rep:
        for k, v in rep["archive_sha256"].items():
            print(f"  {k} sha256 = {v}")
    print(f"\nSend back: {out/'00_provenance.json'} and {out/'00_provenance.md'}")


if __name__ == "__main__":
    main()
