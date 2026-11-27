# -*- coding: utf-8 -*-
"""
Script: make_consort_fig.py | Topic: 1 | Purpose: Supplementary Fig S1 CONSORT flow
(VitalDB development + MOVER external). READ-ONLY on inputs; writes only to manuscripts/kja/figures.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

WORK = Path("path/to/topic1_1015_v1_workdir")
L1 = json.loads((WORK / "outputs/audit/L1_cohort_flow.json").read_text())
OUT = WORK / "manuscripts/kja/figures/consort_flow_S1.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# --- read MOVER flow csv (no pandas needed) ---
mv = {}
for ln in (WORK / "mover_results/Topic1_MOVER_Return_1015_v1/cohort_flow_mover.csv").read_text().splitlines()[1:]:
    parts = ln.split(",")
    step, val = parts[0], parts[1]
    mv[step] = int(val) if val.strip() != "" else None

# ---- panel definitions: (main boxes), (exclusion annotations) ----
ex = L1["excluded"]
vit_main = [
    f"VitalDB clinical cases\nn = {L1['n_clinical_cases']:,}",
    f"Eligible cases\nn = {L1['n_final_cases']:,}  ({L1['n_final_patients']:,} patients)",
]
vit_excl = (
    f"Excluded (n = {L1['n_clinical_cases']-L1['n_final_cases']:,}):\n"
    f"  short procedure: {ex['excl_short']:,}\n"
    f"  no arterial MAP: {ex['excl_no_art_map']:,}\n"
    f"  non-general anaesthesia: {ex['excl_nonGA']:,}\n"
    f"  age out of range: {ex['excl_age']:,}"
)

def mvget(k):
    return mv.get(k)

mv_excl_lines = [f"Excluded (n = {mvget('n_cases_raw')-mvget('n_final_cases'):,}):"]
for key, lab in [("excl_age","age out of range"),("excl_short","short procedure"),
                 ("excl_nonGA","non-general anaesthesia"),("excl_no_art_map","no arterial MAP"),
                 ("excl_unknown_age","unknown age"),("excl_unknown_GA","unknown anaesthesia"),
                 ("excl_unknown_duration","unknown duration")]:
    v = mvget(key)
    txt = "suppressed (<5)" if v is None else f"{v:,}"
    mv_excl_lines.append(f"  {lab}: {txt}")
mv_main = [
    f"MOVER operating-room cases\nn = {mvget('n_cases_raw'):,}",
    f"Eligible cases\nn = {mvget('n_final_cases'):,}  ({mvget('n_final_patients'):,} patients)",
]
mv_excl = "\n".join(mv_excl_lines)

def draw_panel(ax, title, main, excl_text):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    box_kw = dict(boxstyle="round,pad=0.3", linewidth=1.2, edgecolor="#333333",
                  facecolor="#eef3fb")
    ys = [8.3, 3.4]
    centers = []
    for text, y in zip(main, ys):
        b = FancyBboxPatch((1.2, y-0.9), 5.0, 1.8, **box_kw)
        ax.add_patch(b)
        ax.text(3.7, y, text, ha="center", va="center", fontsize=9.5)
        centers.append((3.7, y))
    # arrow top->bottom
    ax.add_patch(FancyArrowPatch((3.7, ys[0]-0.95), (3.7, ys[1]+0.95),
                                 arrowstyle="-|>", mutation_scale=14, color="#333333"))
    # exclusion box to the right, with elbow connector
    eb_kw = dict(boxstyle="round,pad=0.3", linewidth=1.0, edgecolor="#999999",
                 facecolor="#fdf3ee")
    ymid = (ys[0]+ys[1])/2
    eb = FancyBboxPatch((6.6, ymid-1.4), 3.2, 2.8, **eb_kw)
    ax.add_patch(eb)
    ax.text(8.2, ymid, excl_text, ha="left", va="center", fontsize=7.6, family="monospace")
    ax.add_patch(FancyArrowPatch((3.7, ymid), (6.6, ymid),
                                 arrowstyle="-|>", mutation_scale=12, color="#999999"))

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
draw_panel(axes[0], "A  VitalDB (development, Korea)", vit_main, vit_excl)
draw_panel(axes[1], "B  MOVER (external validation, USA)", mv_main, mv_excl)
fig.suptitle("Supplementary Figure S1. Cohort selection (CONSORT-style)",
             fontsize=13, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print(f"wrote {OUT}")

