# -*- coding: utf-8 -*-
"""Shared helpers for MOVER Phase 0c. Standard library + numpy/pandas only."""
import hashlib, io, json, re, sys, tarfile, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]

MAP_LABEL = "MAP-ART A-line"
HR_LABEL = "Heart Rate"
BP_LABEL = "BP-ART A-line"
CHANNELS = {MAP_LABEL: 0, HR_LABEL: 1, BP_LABEL: 2}
BP_RE = r"^\s*(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)\s*$"

# v3 quality rules (common_v2.invalid); must stay identical to the VitalDB pipeline
BOUNDS = dict(MAP=(20, 200), SBP=(30, 250), DBP=(10, 150), PP=(5, 150), HR=(20, 200))

HEX16 = re.compile(r"\b[0-9a-f]{16}\b")
_T0 = time.time()


def log(msg):
    print(f"[{datetime.now():%H:%M:%S} +{time.time() - _T0:7.0f}s] {msg}", flush=True)


def read_config(path):
    """Minimal YAML subset: `key: value` and `key:` followed by `- item` lines."""
    cfg, key = {}, None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        if line.lstrip().startswith("- ") and key:
            cfg.setdefault(key, [])
            if not isinstance(cfg[key], list):
                cfg[key] = []
            cfg[key].append(_unquote(line.lstrip()[2:].strip()))
            continue
        k, _, v = line.partition(":")
        key = k.strip()
        v = _unquote(v.strip())
        cfg[key] = v if v != "" else []
    return cfg


def _unquote(s):
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    return s


def cfg_paths(cfg):
    out = Path(cfg.get("out") or "outputs")
    out = out if out.is_absolute() else PKG / out
    work = Path(cfg.get("work") or "work")
    work = work if work.is_absolute() else PKG / work
    return out, work


def sha256_file(p, bufsize=8 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_jsonable), encoding="utf-8")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jsonable(z):
    if isinstance(z, (np.integer,)):
        return int(z)
    if isinstance(z, (np.floating,)):
        return None if not np.isfinite(z) else float(z)
    if isinstance(z, (np.bool_,)):
        return bool(z)
    if isinstance(z, np.ndarray):
        return z.tolist()
    return str(z)


def norm_name(s):
    return re.sub(r"[\s_]+", "_", str(s).lower())


class _ForwardReader(io.RawIOBase):
    """Non-seekable adapter so pandas accepts a tar stream member."""

    def __init__(self, f):
        self._f = f

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, b):
        chunk = self._f.read(len(b))
        n = len(chunk)
        b[:n] = chunk
        return n


def iter_tar_csv(path, max_members=0):
    """Single forward pass over CSV members in physical archive order; nothing is
    extracted to disk. Physical order is part of rule R5 (ties broken by archive
    order), so members are never re-sorted."""
    n = 0
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.lower().endswith(".csv")):
                continue
            n += 1
            yield m, io.BufferedReader(_ForwardReader(tf.extractfile(m)), buffer_size=8 << 20)
            if max_members and n >= max_members:
                return


def parse_dt(s, fmt):
    """Parse with an explicit format; fall back to flexible parsing for leftovers only."""
    t = pd.to_datetime(s, format=fmt, errors="coerce")
    left = t.isna() & s.notna() & (s.astype(str).str.strip() != "")
    if left.any():
        t.loc[left] = pd.to_datetime(s[left], errors="coerce", format="mixed")
    return t


def epoch_seconds(t):
    """datetime64 Series -> int64 seconds; NaT -> INT64_MIN sentinel."""
    v = t.values.astype("datetime64[s]").astype(np.int64)
    return v


NAT_I64 = np.iinfo(np.int64).min


def suppress(n, k):
    n = int(n)
    return n if (n == 0 or n >= k) else f"<{k}"


def vc_suppressed(series, k, top=None):
    vc = series.fillna("<missing>").astype(str).value_counts()
    if top:
        vc = vc.head(top)
    return {str(i): suppress(v, k) for i, v in vc.items()}


def crosstab_suppressed(a, b, k):
    ct = pd.crosstab(a.fillna("<missing>").astype(str), b.fillna("<missing>").astype(str))
    return {r: {c: suppress(ct.loc[r, c], k) for c in ct.columns if ct.loc[r, c] > 0} for r in ct.index}


def runs(mask):
    idx = np.flatnonzero(mask)
    return np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1) if len(idx) else []


def invalid(d):
    """Exact copy of v3 common_v2.invalid(): (bp_bad, hr_bad)."""
    pp = d.SBP - d.DBP
    bp = (~d.MAP.between(*BOUNDS["MAP"]) | ~d.SBP.between(*BOUNDS["SBP"]) |
          ~d.DBP.between(*BOUNDS["DBP"]) | ~pp.between(*BOUNDS["PP"]) |
          (d.DBP > d.MAP) | (d.MAP > d.SBP))
    return bp, ~d.HR.between(*BOUNDS["HR"])


def parse_dt_fast(s, formats):
    """Try each explicit format over the whole column, filling in only what the
    previous format could not parse. Real MOVER is mixed: RECORDED_TIME is
    ISO-with-seconds while IN_OR_DTTM is US month/day, so no single format and no
    naive mixed parse is right for both. Explicit formats are ~10x faster than the
    per-element mixed parser, which matters at 1.4B rows."""
    s = s.astype(str)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    todo = s.notna() & (s.str.strip() != "") & ~s.str.lower().isin(("nan", "nat", "none", ""))
    if not todo.any():
        return out
    for fmt in formats:
        if not todo.any():
            break
        t = pd.to_datetime(s[todo], format=fmt, errors="coerce")
        hit = t.notna()
        if hit.any():
            out.loc[t[hit].index] = t[hit].to_numpy()
            todo = todo.copy()
            todo.loc[t[hit].index] = False
    if todo.any():
        t = pd.to_datetime(s[todo], format="mixed", errors="coerce")
        hit = t.notna()
        if hit.any():
            out.loc[t[hit].index] = t[hit].to_numpy()
    return out


# Formats seen in the real archives, most common first (order matters for speed).
DT_FORMATS = ("%Y-%m-%d %H:%M:%S", "%m/%d/%y %H:%M", "%Y-%m-%d %H:%M",
              "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S")


def to_epoch(t):
    """datetime64 Series -> int64 seconds; NaT -> NAT_I64."""
    return t.values.astype("datetime64[s]").astype(np.int64)


def git_free_env():
    import platform
    v = {"python": sys.version.split()[0], "platform": platform.platform(),
         "pandas": pd.__version__, "numpy": np.__version__}
    try:
        import pyarrow
        v["pyarrow"] = pyarrow.__version__
    except Exception as e:
        v["pyarrow"] = f"MISSING ({e!r})"
    return v


# ---------------------------------------------------------------- covariate derivation
# These reproduce exactly what the historical phase0b export_transfer() computed from
# patient_information, so the historical case_idx can be recovered by matching on them.
def derive_covariates(d):
    """d: frame with raw MOVER patient_information fields -> canonical covariate frame."""
    out = pd.DataFrame(index=d.index)
    out["age"] = pd.to_numeric(d.get("birth_date"), errors="coerce")

    sex = d.get("sex")
    out["sex_male"] = (sex.astype(str).str.lower().map({"male":1.0,"female":0.0})
                       if sex is not None else np.nan)

    def h2m(s):
        m = re.match(r"\s*(\d+)\s*'\s*([\d.]*)\s*\"?\s*$", str(s))
        if not m:
            return np.nan
        ft = float(m.group(1))
        inch = float(m.group(2)) if m.group(2) not in ("", ".") else 0.0
        return (ft * 12 + inch) * 0.0254
    out["height_m"] = d.get("height").map(h2m) if d.get("height") is not None else np.nan

    out["weight_kg"] = (pd.to_numeric(d.get("weight"), errors="coerce") * 0.028349523125
                        if d.get("weight") is not None else np.nan)
    out["asa"] = pd.to_numeric(d.get("asa_rating_c"), errors="coerce")

    a_in, a_out = d.get("_in"), d.get("_out")
    if a_in is not None and a_out is not None:
        a_in, a_out = pd.Series(a_in), pd.Series(a_out)
        if pd.api.types.is_numeric_dtype(a_in) and pd.api.types.is_numeric_dtype(a_out):
            mins = (a_out.astype("float64") - a_in.astype("float64")) / 60.0
        else:
            mins = (pd.to_datetime(a_out, errors="coerce")
                    - pd.to_datetime(a_in, errors="coerce")).dt.total_seconds() / 60.0
        out["duration_min"] = np.asarray(mins, dtype="float64")
    else:
        out["duration_min"] = np.nan
    return out


FINGERPRINT_COLS = ["age", "sex_male", "height_m", "weight_kg", "asa", "duration_min"]


def fingerprint(cov):
    """Stable non-identifying key for a covariate row (identifiers never enter it).

    Quantised to the precision the historical bundle published, so a value that
    round-tripped through CSV still matches. Collisions are possible and are
    reported rather than silently resolved.
    """
    q = pd.DataFrame(index=cov.index)
    q["age"] = pd.to_numeric(cov["age"], errors="coerce").round(0)
    q["sex_male"] = pd.to_numeric(cov["sex_male"], errors="coerce").round(0)
    q["height_m"] = pd.to_numeric(cov["height_m"], errors="coerce").round(4)
    q["weight_kg"] = pd.to_numeric(cov["weight_kg"], errors="coerce").round(4)
    q["asa"] = pd.to_numeric(cov["asa"], errors="coerce").round(0)
    q["duration_min"] = pd.to_numeric(cov["duration_min"], errors="coerce").round(1)
    key = q.astype(str).agg("|".join, axis=1)
    return key.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:16])


def build_bridge(cov_new, cov_historical, hist_case_idx):
    """Join rebuilt cases to the historical case_idx via the covariate fingerprint."""
    hn = fingerprint(cov_new)
    hh = fingerprint(cov_historical)
    lut = {}
    dup = set()
    for k, ci in zip(hh, hist_case_idx):
        if k in lut and lut[k] != ci:
            dup.add(k)
        lut[k] = ci
    mapped = hn.map({k:v for k,v in lut.items() if k not in dup})
    mapped.loc[hn.duplicated(keep=False)] = np.nan
    res = pd.DataFrame({"fingerprint": hn, "historical_case_idx": mapped})
    stats = {
        "n_new_cases": int(len(res)),
        "n_matched": int(mapped.notna().sum()),
        "match_pct": round(100 * float(mapped.notna().mean()), 3) if len(res) else None,
        "n_ambiguous_fingerprints_in_history": len(dup),
        "n_duplicate_new_fingerprints": int(hn.duplicated().sum()),
    }
    return res, stats
