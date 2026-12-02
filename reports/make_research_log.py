"""
Fog Forecasting - research log (detailed edition): methods, one chapter per run, synthesis, glossary.

Builds reports/FogNet_ERA5_Research_Log.pdf from the run folders in base_case_output/ (not in git, so
this runs only where the results are) and the figures in reports/book_figures/. Figures of Runs 2-5 and
the domain map were made once by an earlier script and are reused as they are; Run 6, Run 7, the
comparison and synthesis figures are regenerated here.

Usage:  python reports/make_research_log.py
To add a run: load its folder in the data section, add a chapter() before Part III, and update the
overview table, synthesis and Appendix D.
"""
import os, re, glob, json as _json, shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether, CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as PILImage

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BO = os.path.join(REPO, "base_case_output")
OUT = os.path.join(REPO, "reports")
FIG = os.path.join(OUT, "book_figures")      # figures of Runs 2-5 and the domain map are reused as they are
os.makedirs(FIG, exist_ok=True)
PDF = os.path.join(OUT, "FogNet_ERA5_Research_Log.pdf")
BLUE, ORANGE, GREEN, GREY, RED = "#2a6fb0", "#e08a2c", "#3c9a5f", "#9aa0a6", "#c0392b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# ======================= helpers =======================
def read_report(path):
    out = {}
    for line in open(path):
        k, _, v = line.partition(":")
        try:
            out[k.strip()] = float(v.split("(")[0])
        except ValueError:
            pass
    return out

def reports(folder, name="BaseCase_S3"):
    return {s: read_report(os.path.join(folder, f"{name}_{s}_report.txt")) for s in ("training", "validation", "testing")}

def prob_stats(folder):
    out = {}
    for s, f in [("training", "VIS_Prob_TRAIN.csv"), ("validation", "VIS_Prob_VALID.csv"), ("testing", "VIS_Prob_TEST.csv")]:
        p = pd.read_csv(os.path.join(folder, f))["C0_Prob"]
        out[s] = (p.median(), p.max())
    return out

def mean_sd(df, split, score="HSS"):
    d = df[df.split == split][score]; return d.mean(), d.std()

# ======================= data =======================
R0 = os.path.join(BO, "before_rsp");               r0 = reports(R0)
R1 = os.path.join(BO, "Run_02_10_2026_1");         r1 = reports(R1); p1 = prob_stats(R1)
R2 = os.path.join(BO, "Run_20261002_142357")
r2_runs = pd.read_csv(os.path.join(R2, "seed_summary_per_run.csv")); r2_ref = pd.read_csv(os.path.join(R2, "reference_baselines.csv"))
R3 = os.path.join(BO, "Diag_no_regularisation");   r3 = reports(R3, "Diag"); p3 = prob_stats(R3)
R4 = os.path.join(BO, "Grid_20261007_154036")
r4_grid = pd.read_csv(os.path.join(R4, "grid_summary.csv")); r4_runs = pd.read_csv(os.path.join(R4, "seed_summary_per_run.csv"))
R5 = os.path.join(BO, "Run_20261009_131113");      r5_ls = pd.read_csv(os.path.join(R5, "lead_summary.csv"))
R6 = os.path.join(BO, "Grid_20261010_203348")
r6_grid = pd.read_csv(os.path.join(R6, "grid_summary.csv")); r6_pr = pd.read_csv(os.path.join(R6, "grid_summary_per_run.csv"))
r6_runs = pd.read_csv(os.path.join(R6, "seed_summary_per_run.csv")); r6_ref = pd.read_csv(os.path.join(R6, "reference_baselines.csv"))
r6_st = pd.read_csv(os.path.join(R6, "seed_summary_stations.csv"), header=[0, 1], index_col=[0, 1])
LEADS = [0, 6, 12, 24]
r5 = {}
for L in LEADS:
    pr = pd.read_csv(os.path.join(R5, f"lead_{L}h", "seed_summary_per_run.csv"))
    for split, g in pr.groupby("split"):
        r5[(L, split)] = {k: (g[k].mean(), g[k].std()) for k in ["HSS", "PSS", "POD", "FAR", "CSI"]}

def ref2(method, split, score="HSS"):
    r = r2_ref[(r2_ref.method == method) & (r2_ref.split == split)]; return float(r[score].iloc[0])

def r5ref(method, L, split, station="all", score="HSS"):
    r = r5_ls[(r5_ls.method == method) & (r5_ls.lead == L) & (r5_ls.split == split) & (r5_ls.station == station)]
    return float(r[f"{score}_mean"].iloc[0]) if len(r) else np.nan

def r5st(L, split, st, score="HSS"):
    r = r5_ls[(r5_ls.method == "FogNet") & (r5_ls.lead == L) & (r5_ls.split == split) & (r5_ls.station == st)]
    return float(r[f"{score}_mean"].iloc[0]), float(r[f"{score}_std"].iloc[0])

def r6ref(method, split, station="all", score="HSS"):
    r = r6_ref[(r6_ref.method == method) & (r6_ref.split == split) & (r6_ref.station == station)]
    return float(r[score].iloc[0]) if len(r) else np.nan

def r6st(split, st, score="HSS"):
    return float(r6_st.loc[(split, st), (score, "mean")]), float(r6_st.loc[(split, st), (score, "std")])

# ======================= new figures (Run 6 and comparisons) =======================
g = r6_grid.copy()
g["label"] = [("none" if wp == 0 else f"L2 {wp:g}") + f"\nd {d:g}" for wp, d in zip(g.weight_penalty, g.dropout)]
g = g.sort_values(["weight_penalty", "dropout"]).reset_index(drop=True)
cols = [RED if not ok else (BLUE if not (wp == 1e-5 and d == 0.4) else GREEN) for wp, d, ok in zip(g.weight_penalty, g.dropout, g.in_paper_ranges)]
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.0))
x = np.arange(len(g))
axes[0].bar(x, g.val_loss_mean, yerr=g.val_loss_std, capsize=3, color=cols)
axes[0].set_ylim(0.145, 0.168); axes[0].set_title("Best validation loss (mean ± sd, 2 seeds)", fontsize=9.5)
axes[1].bar(x, g.val_HSS_mean, yerr=g.val_HSS_std, capsize=3, color=cols)
axes[1].set_title("Validation HSS (mean ± sd, 2 seeds)", fontsize=9.5)
for a in axes:
    a.set_xticks(x); a.set_xticklabels(g.label, fontsize=6.3, rotation=35, ha="right"); a.grid(axis="y", alpha=0.3)
fig.text(0.5, 0.005, "green: selected setting; red: no-regularisation diagnostic (outside paper ranges)", ha="center", fontsize=7.5)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(FIG, "r6_grid.png"), dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.4, 3.0))
cmap = plt.get_cmap("tab10")
for k, d in enumerate(sorted(glob.glob(os.path.join(R6, "stage1", "*")))):
    h = pd.read_csv(os.path.join(d, "training_history.csv"))
    name = os.path.basename(d)
    setting = name.rsplit("_seed_", 1)[0]
    ci = sorted({os.path.basename(p).rsplit("_seed_", 1)[0] for p in glob.glob(os.path.join(R6, "stage1", "*"))}).index(setting)
    ax.plot(h.epoch, h.val_loss, "-" if name.endswith("1") else "--", lw=1.1, color=cmap(ci),
            label=setting.replace("l2_", "L2 ").replace("_dropout_", ", d ") if name.endswith("1") else None)
    b = h.val_loss.idxmin(); ax.plot(h.epoch[b], h.val_loss[b], "o", ms=4, color=cmap(ci))
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation loss"); ax.grid(alpha=0.3)
ax.set_title("Stage 1 validation loss (solid: seed 1, dashed: seed 2; dot: epoch kept)", fontsize=9.5)
ax.legend(frameon=False, fontsize=6.5, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r6_stage1_curves.png"), dpi=200); plt.close(fig)

ST6 = [("EICK", "Cork"), ("EIKN", "Knock"), ("EIDW", "Dublin")]
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.0), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation"), (axes[1], "testing", "Test 2022")]:
    xx = np.arange(len(ST6) + 1); w = 0.27
    fogv = [r6st(split, s)[0] for s, _ in ST6] + [mean_sd(r6_runs, split)[0]]
    foge = [r6st(split, s)[1] for s, _ in ST6] + [mean_sd(r6_runs, split)[1]]
    lr = [r6ref("Logistic regression", split, s) for s, _ in ST6] + [r6ref("Logistic regression", split)]
    pe = [r6ref("Persistence", split, s) for s, _ in ST6] + [r6ref("Persistence", split)]
    ax.bar(xx - w, fogv, w, yerr=foge, capsize=3, color=BLUE, label="FogNet (5 seeds)")
    ax.bar(xx, lr, w, color=ORANGE, label="Logistic regression")
    ax.bar(xx + w, pe, w, color=GREEN, label="Persistence")
    ax.set_xticks(xx); ax.set_xticklabels([n for _, n in ST6] + ["Pooled"]); ax.set_title(title, fontsize=9.5)
    ax.axhline(0, color="k", lw=0.8); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("HSS (24 h)"); axes[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r6_stations.png"), dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.0, 2.9))
lab = ["Cork", "Knock", "3rd station", "Pooled"]
v5 = [r5st(24, "validation", "EICK")[0], r5st(24, "validation", "EIKN")[0], r5st(24, "validation", "EIWF")[0], r5[(24, "validation")]["HSS"][0]]
v6 = [r6st("validation", "EICK")[0], r6st("validation", "EIKN")[0], r6st("validation", "EIDW")[0], mean_sd(r6_runs, "validation")[0]]
xx = np.arange(4)
ax.bar(xx - 0.2, v5, 0.4, color=GREY, label="Run 5: Cork, Knock, Waterford (paper setting, 3 seeds)")
ax.bar(xx + 0.2, v6, 0.4, color=BLUE, label="Run 6: Cork, Knock, Dublin (selected setting, 5 seeds)")
ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylabel("Validation HSS (24 h)"); ax.legend(frameon=False, fontsize=7.5)
ax.set_title("Cork and Knock are unchanged; the pooled score falls with Dublin", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r5_vs_r6.png"), dpi=200); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
for k, sd in enumerate((1, 2, 3, 4, 5)):
    h = pd.read_csv(os.path.join(R6, "stage2", f"seed_{sd}", "training_history.csv"))
    c = plt.get_cmap("viridis")(k / 5)
    axes[0].plot(h.epoch, h.loss, "-o", ms=2.5, color=c, label=f"seed {sd}")
    axes[1].plot(h.epoch, h.val_loss, "-o", ms=2.5, color=c)
    b = h.val_loss.idxmin(); axes[1].plot(h.epoch[b], h.val_loss[b], "*", ms=10, color=c)
for a, t in zip(axes, ["Training loss", "Validation loss (star: epoch kept)"]):
    a.set_title(t, fontsize=9.5); a.set_xlabel("Epoch"); a.grid(alpha=0.3)
axes[0].set_ylabel("Cross-entropy loss"); axes[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r6_stage2_loss.png"), dpi=200); plt.close(fig)

dub = pd.DataFrame({"year": range(2012, 2023), "fog": [24, 17, 36, 22, 23, 19, 28, 15, 20, 30, 16],
                    "mist": [97, 88, 108, 91, 79, 92, 84, 80, 87, 95, 93]})
fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.bar(dub.year - 0.2, dub.fog, 0.4, color=BLUE, label="visibility < 1000 m (fog day)")
ax.bar(dub.year + 0.2, dub.mist, 0.4, color=GREY, label="visibility < 5000 m (fog or mist)")
ax.axhline(32.3, color=ORANGE, ls="--", lw=1.2); ax.text(2011.6, 34, "Met Éireann 1991-2020 average: 32.3 fog days", color=ORANGE, fontsize=7.5)
ax.set_xticks(dub.year); ax.set_ylabel("Days per year"); ax.legend(frameon=False, fontsize=7.5, loc="upper right")
ax.set_title("Dublin Airport: days with low visibility in the METAR record", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "dublin_climatology.png"), dpi=200); plt.close(fig)

# ======================= Run 7 data and figures =======================
R7 = os.path.join(BO, "Run_20261013_104853")
r7_ls = pd.read_csv(os.path.join(R7, "lead_summary.csv"))
WINDOWS = [0, 3]

def r7row(method, L, w, split, thr="global", station="all", boot=False):
    d = r7_ls[(r7_ls.method == method) & (r7_ls.lead == L) & (r7_ls.window == w) & (r7_ls.split == split)
              & (r7_ls.station == station) & r7_ls.thresholds.isin([thr, "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None

def r7fn(L, w, split, thr="global", station="all", score="HSS"):
    r = r7row("FogNet", L, w, split, thr, station)
    return "-" if r is None else pm(r[f"{score}_mean"], r[f"{score}_std"])

def r7ref(method, L, w, split, thr="global", station="all"):
    r = r7row(method, L, w, split, thr, station)
    return "-" if r is None else f"{r.HSS_mean:.3f}"

def r7diff(method, L, w, split, thr="global", bold=True):
    r = r7row(f"FogNet - {method}", L, w, split, thr, boot=True)
    if r is None:
        return "-"
    s = f"{r.HSS_mean:+.3f} [{r.HSS_ci_low:+.2f}, {r.HSS_ci_high:+.2f}]"
    return f"<b>{s}</b>" if bold and r.HSS_ci_low > 0 else s

def r7ci(method, L, w, split, thr="global"):
    r = r7row(method, L, w, split, thr, boot=True)
    return "" if r is None else f" [{r.HSS_ci_low:.2f}, {r.HSS_ci_high:.2f}]"

r7_runs = []
for L in LEADS:
    for w in WINDOWS:
        for sd in (1, 2, 3):
            d = os.path.join(R7, f"lead_{L}h_w{w}", f"seed_{sd}")
            s = _json.load(open(os.path.join(d, "run_summary.json")))
            h = pd.read_csv(os.path.join(d, "training_history.csv"))
            r7_runs.append({"lead": L, "window": w, "seed": sd, "best_epoch": s["best_epoch"], "epochs": s["epochs_run"],
                            "threshold": s["threshold"], "st_thr": s["station_thresholds"], "val_loss": s["best_val_loss"],
                            "hist": h})
r7_runs = pd.DataFrame(r7_runs)

# Persistence with the +/-3 h labels before the correction (labels at the input time looked 3 h ahead)
R7_PERS_OLD = {(6, "validation"): 0.420, (6, "testing"): 0.358, (12, "validation"): 0.112, (12, "testing"): 0.073,
               (24, "validation"): 0.178, (24, "testing"): 0.125}

for name in ["hss_vs_lead_w0.png", "hss_vs_lead_w3.png", "hss_vs_lead_windows.png"]:
    shutil.copy(os.path.join(R7, name), os.path.join(FIG, "r7_" + name))

# Differences with 95% intervals (global threshold)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation (2018, 2020)"), (axes[1], "testing", "Test (2022)")]:
    ypos, labels = 0, []
    for L in LEADS:
        for w, mk in [(0, "o"), (3, "s")]:
            for method, col, off in [("Logistic regression", ORANGE, -0.13), ("Persistence", GREEN, 0.13)]:
                r = r7row(f"FogNet - {method}", L, w, split, boot=True)
                if r is None:
                    continue
                ax.errorbar(r.HSS_mean, ypos + off, xerr=[[r.HSS_mean - r.HSS_ci_low], [r.HSS_ci_high - r.HSS_mean]],
                            fmt=mk, color=col, capsize=2.5, ms=5)
            labels.append(f"{L} h, {'exact' if w == 0 else '±3 h'}")
            ypos += 1
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("HSS difference (FogNet minus reference)"); ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.3, axis="x")
handles = [plt.Line2D([], [], color=ORANGE, marker="o", ls="", label="FogNet − logistic regression"),
           plt.Line2D([], [], color=GREEN, marker="o", ls="", label="FogNet − persistence"),
           plt.Line2D([], [], color="k", marker="o", ls="", label="exact-time labels"),
           plt.Line2D([], [], color="k", marker="s", ls="", label="±3 h labels")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FIG, "r7_differences.png"), dpi=200); plt.close(fig)

# Validation loss curves (exact-time labels), star at the epoch kept
fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), sharey=False)
for ax, L in zip(axes, LEADS):
    for (_, r), col in zip(r7_runs[(r7_runs.lead == L) & (r7_runs.window == 0)].iterrows(), [BLUE, ORANGE, GREEN]):
        h = r["hist"]
        ax.plot(h.epoch, h.val_loss, color=col, lw=1.2, label=f"seed {r.seed}")
        ax.plot(r.best_epoch, h.val_loss[h.epoch == r.best_epoch].iloc[0], "*", color=col, ms=9)
    ax.set_title(f"{L} h", fontsize=9.5); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Validation loss"); axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r7_val_curves.png"), dpi=200); plt.close(fig)

# Run 5 (Cork, Knock, Waterford) against Run 7 (Cork, Knock), exact-time labels, pooled HSS
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation"), (axes[1], "testing", "Test")]:
    m5 = [r5[(L, split)]["HSS"][0] for L in LEADS]; s5 = [r5[(L, split)]["HSS"][1] for L in LEADS]
    rr = [r7row("FogNet", L, 0, split) for L in LEADS]
    ax.errorbar(LEADS, m5, yerr=s5, color=GREY, marker="o", capsize=3, label="Run 5: Cork, Knock, Waterford")
    ax.errorbar(LEADS, [r.HSS_mean for r in rr], yerr=[r.HSS_std for r in rr], color=BLUE, marker="o", capsize=3,
                label="Run 7: Cork, Knock")
    ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.3)
axes[0].set_ylabel("FogNet HSS (pooled)"); axes[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r5_vs_r7.png"), dpi=200); plt.close(fig)

# Seed ensemble (re-evaluation of Run 7 from the saved predictions, 18 October)
def r7ens(L, w, split, thr="global"):
    r = r7row("FogNet ensemble", L, w, split, thr, boot=True)
    return None if r is None else r.HSS_mean

def r7ensdiff(method, L, w, split, thr="global"):
    r = r7row(f"FogNet ensemble - {method}", L, w, split, thr, boot=True)
    if r is None:
        return "-"
    s = f"{r.HSS_mean:+.3f} [{r.HSS_ci_low:+.2f}, {r.HSS_ci_high:+.2f}]"
    return f"<b>{s}</b>" if r.HSS_ci_low > 0 else s

R7_ENS_GAIN = [r7ens(L, w, sp) - r7row("FogNet", L, w, sp).HSS_mean
               for L in LEADS for w in WINDOWS for sp in ("validation", "testing")]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation"), (axes[1], "testing", "Test")]:
    for w, ls in [(0, "-"), (3, "--")]:
        lab = "exact" if w == 0 else "±3 h"
        single = [r7row("FogNet", L, w, split) for L in LEADS]
        ax.errorbar(LEADS, [r.HSS_mean for r in single], yerr=[r.HSS_std for r in single], color=BLUE, ls=ls, marker="o",
                    capsize=3, alpha=0.6, label=f"single model (mean of 3), {lab}")
        ax.plot(LEADS, [r7ens(L, w, split) for L in LEADS], color="#123a6b", ls=ls, marker="D", label=f"ensemble of 3, {lab}")
        ax.plot(LEADS, [r7row("Logistic regression", L, w, split).HSS_mean for L in LEADS], color=ORANGE, ls=ls, marker="s",
                alpha=0.8, label=f"logistic regression, {lab}")
    ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.3)
axes[0].set_ylabel("HSS (pooled, single threshold)")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(os.path.join(FIG, "r7_ensemble.png"), dpi=200); plt.close(fig)

# Dew-point rule (re-evaluation of Run 7, 8 November): references recomputed in a copy of the run folder;
# all earlier Run 7 numbers in that copy are identical (checked when building this log).
R7RE = os.path.join(BO, "Run_20261013_104853_re_evaluated")
r7re_ls = pd.read_csv(os.path.join(R7RE, "lead_summary.csv"))
for _d in glob.glob(os.path.join(R7, "lead_*h_w*")):
    _a = pd.read_csv(os.path.join(_d, "bootstrap_ci.csv"))
    _b = pd.read_csv(os.path.join(R7RE, os.path.basename(_d), "bootstrap_ci.csv"))
    _m = _a.merge(_b, on=["split", "station", "thresholds", "quantity"], suffixes=("_o", "_n"))
    assert len(_m) == len(_a) and np.allclose(_m.HSS_o, _m.HSS_n) and np.allclose(_m.ci_low_o, _m.ci_low_n)

def r7re(method, L, w, split, thr="global", boot=False):
    d = r7re_ls[(r7re_ls.method == method) & (r7re_ls.lead == L) & (r7re_ls.window == w) & (r7re_ls.split == split)
                & (r7re_ls.station == "all") & r7re_ls.thresholds.isin([thr, "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None

def r7dpddiff(quantity, L, w, split):
    r = r7re(f"{quantity} - Dew-point rule", L, w, split, boot=True)
    s_ = f"{r.HSS_mean:+.3f} [{r.HSS_ci_low:+.2f}, {r.HSS_ci_high:+.2f}]"
    return f"<b>{s_}</b>" if r.HSS_ci_low > 0 or r.HSS_ci_high < 0 else s_

R7_DPD_K = {(L, w): _json.load(open(os.path.join(R7RE, f"lead_{L}h_w{w}", "reference_thresholds.json")))["Dew-point rule"]
            for L in LEADS for w in WINDOWS}

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation (2018, 2020)"), (axes[1], "testing", "Test (2022)")]:
    for w, ls in [(0, "-"), (3, "--")]:
        lab = "exact" if w == 0 else "±3 h"
        ax.plot(LEADS, [r7re("FogNet ensemble", L, w, split, boot=True).HSS_mean for L in LEADS], color="#123a6b", ls=ls,
                marker="D", label=f"FogNet ensemble, {lab}")
        ax.plot(LEADS, [r7re("Dew-point rule", L, w, split).HSS_mean for L in LEADS], color="#8e44ad", ls=ls, marker="v",
                label=f"dew-point rule, {lab}")
        ax.plot(LEADS, [r7re("Logistic regression", L, w, split).HSS_mean for L in LEADS], color=ORANGE, ls=ls, marker="s",
                alpha=0.7, label=f"logistic regression, {lab}")
        ax.plot(LEADS[1:], [r7re("Persistence", L, w, split).HSS_mean for L in LEADS[1:]], color=GREEN, ls=ls, marker="^",
                alpha=0.7, label=f"persistence, {lab}")
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=9.5)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("HSS (pooled, single threshold)")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(os.path.join(FIG, "r7_dewpoint.png"), dpi=200); plt.close(fig)

# --- permutation importance (12 h run, then 0/6/24 h run; exact-time labels) ---
r7_pi = pd.concat([pd.read_csv(os.path.join(R7RE, f, "importance_summary.csv"))
                   for f in ["permutation_importance_12h", "permutation_importance"]], ignore_index=True)
r7_pi = r7_pi[r7_pi.window == 0]
assert sorted(r7_pi.lead.unique()) == LEADS, "permutation importance missing a lead"
PI_GROUPS = ["G1 wind", "G2 humidity (levels)", "G3 thermodynamic profile", "G4 moisture / microphysics", "G5 sea surface"]
PI_TIMES = ["input time t-12 h", "input time t-6 h", "input time t"]
# the unshuffled ensemble HSS must reproduce the bootstrap scores of the re-evaluated run
for _L in LEADS:
    for _sp in ["validation", "testing"]:
        _b = r7_pi[(r7_pi.lead == _L) & (r7_pi.split == _sp) & (r7_pi.model == "ensemble")].HSS_base.iloc[0]
        assert abs(_b - r7re("FogNet ensemble", _L, 0, _sp, boot=True).HSS_mean) < 0.0015, (_L, _sp, _b)


def r7pi(var, L, split, model="ensemble", col="drop_mean"):
    return r7_pi[(r7_pi.variable == var) & (r7_pi.lead == L) & (r7_pi.split == split) & (r7_pi.model == model)][col].iloc[0]


def r7pi_cell(var, L, split):
    return f"{r7pi(var, L, split):+.3f} ± {r7pi(var, L, split, col='drop_sd'):.3f}"


fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.3), sharey=True)
PI_COL = {"G1 wind": BLUE, "G2 humidity (levels)": GREY, "G3 thermodynamic profile": RED,
          "G4 moisture / microphysics": ORANGE, "G5 sea surface": GREEN,
          "input time t-12 h": "#8e44ad", "input time t-6 h": "#16a085", "input time t": "#123a6b"}
for k, (vars_, split, title) in enumerate([(PI_GROUPS, "validation", "Groups, validation"), (PI_GROUPS, "testing", "Groups, test"),
                                           (PI_TIMES, "validation", "Input times, validation"), (PI_TIMES, "testing", "Input times, test")]):
    ax = axes[k]
    for v in vars_:
        ax.errorbar(LEADS, [r7pi(v, L, split) for L in LEADS], yerr=[r7pi(v, L, split, col="drop_sd") for L in LEADS],
                    color=PI_COL[v], marker="o", ms=3.5, capsize=2, lw=1.3, label=v)
    ax.plot(LEADS, [r7re("FogNet ensemble", L, 0, split, boot=True).HSS_mean for L in LEADS], color="k", ls=":", lw=1,
            label="ensemble HSS (unshuffled)")
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=9.5)
    ax.grid(alpha=0.3)
    if k in (1, 3):
        ax.legend(frameon=False, fontsize=6.5, loc="upper right")
axes[0].set_ylabel("Drop in ensemble HSS when shuffled")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r7_permutation.png"), dpi=200); plt.close(fig)

# ======================= Run 8 data and figures (training variants) =======================
R8 = {"hss": os.path.join(BO, "Run_20261026_142000_hss"), "hss_cw": os.path.join(BO, "Run_20261028_002302_hss_cw")}
R8_NAME = {"hss": "epoch by val. HSS", "hss_cw": "epoch by val. HSS + class weights"}
r8_cmp = {k: pd.read_csv(os.path.join(v, "comparison_vs_Run_20261013_104853.csv")) for k, v in R8.items()}
r8_ls = {k: pd.read_csv(os.path.join(v, "lead_summary.csv")) for k, v in R8.items()}

def r8cmp(k, L, w, split, quantity="ensemble", thr="global"):
    c = r8_cmp[k]
    return c[(c.lead == L) & (c.window == f"w{w}") & (c.split == split) & (c.quantity == quantity) & (c.thresholds == thr)].iloc[0]

def r8diff(k, L, w, split, quantity="ensemble"):
    r = r8cmp(k, L, w, split, quantity)
    s = f"{r.difference:+.3f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
    return f"<b>{s}</b>" if r.ci_low > 0 or r.ci_high < 0 else s

def r8row(k, method, L, w, split, thr="global", boot=False):
    d = r8_ls[k]
    d = d[(d.method == method) & (d.lead == L) & (d.window == w) & (d.split == split) & (d.station == "all")
          & d.thresholds.isin([thr, "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None

def r8ensdiff(k, method, L, w, split="testing"):
    r = r8row(k, f"FogNet ensemble - {method}", L, w, split, boot=True)
    if r is None:
        return "-"
    s = f"{r.HSS_mean:+.3f} [{r.HSS_ci_low:+.2f}, {r.HSS_ci_high:+.2f}]"
    return f"<b>{s}</b>" if r.HSS_ci_low > 0 else s

r8_runs, r8_gap = {}, {}
for k, d0 in R8.items():
    rows, gaps = [], []
    for d in sorted(glob.glob(os.path.join(d0, "lead_*h_w*"))):
        for sd in sorted(glob.glob(os.path.join(d, "seed_*", ""))):
            s = _json.load(open(os.path.join(sd, "run_summary.json")))
            h = pd.read_csv(os.path.join(sd, "training_history.csv"))
            rows.append({"best_epoch": s["best_epoch"], "epochs": s["epochs_run"], "threshold": s["threshold"]})
            gaps.append(abs(int(h.epoch[h.val_loss.idxmin()]) - s["best_epoch"]))
    r8_runs[k], r8_gap[k] = pd.DataFrame(rows), np.array(gaps)
R8_SIG = {k: {sp: (int((c[(c.thresholds == "global") & (c.split == sp)].ci_low > 0).sum()),
                   int((c[(c.thresholds == "global") & (c.split == sp)].ci_high < 0).sum()),
                   len(c[(c.thresholds == "global") & (c.split == sp)])) for sp in ("validation", "testing")}
          for k, c in r8_cmp.items()}

# Differences variant minus benchmark (ensemble and single models), test and validation
fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation (also used to choose the epoch)"), (axes[1], "testing", "Test (2022)")]:
    labels, ypos = [], 0
    for L in LEADS:
        for w in WINDOWS:
            for k, col, off in [("hss", BLUE, -0.15), ("hss_cw", RED, 0.15)]:
                for q, mk, dy in [("ensemble", "D", -0.05), ("mean of seeds", "o", 0.05)]:
                    r = r8cmp(k, L, w, split, q)
                    ax.errorbar(r.difference, ypos + off + dy, xerr=[[r.difference - r.ci_low], [r.ci_high - r.difference]],
                                fmt=mk, color=col, ms=4, capsize=2, alpha=1 if q == "ensemble" else 0.5)
            labels.append(f"{L} h, {'exact' if w == 0 else '±3 h'}"); ypos += 1
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("HSS difference (variant minus Run 7)"); ax.set_title(title, fontsize=9); ax.grid(alpha=0.3, axis="x")
handles = [plt.Line2D([], [], color=BLUE, marker="s", ls="", label=R8_NAME["hss"]),
           plt.Line2D([], [], color=RED, marker="s", ls="", label=R8_NAME["hss_cw"]),
           plt.Line2D([], [], color="k", marker="D", ls="", label="ensemble of 3"),
           plt.Line2D([], [], color="k", marker="o", ls="", alpha=0.5, label="single models (mean of 3)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FIG, "r8_differences.png"), dpi=200); plt.close(fig)

# Validation loss and validation HSS per epoch (epoch-by-HSS run, exact labels, 12 h)
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
for ax, sd in zip(axes, (1, 2, 3)):
    p = os.path.join(R8["hss"], "lead_12h_w0", f"seed_{sd}")
    h = pd.read_csv(os.path.join(p, "training_history.csv")); kept = _json.load(open(os.path.join(p, "run_summary.json")))["best_epoch"]
    ax.plot(h.epoch, h.val_loss, color=GREY, lw=1.3, label="validation loss")
    ax.axvline(int(h.epoch[h.val_loss.idxmin()]), color=GREY, ls=":", lw=1)
    ax2 = ax.twinx(); ax2.plot(h.epoch, h.val_HSS, color=BLUE, lw=1.3, label="validation HSS")
    ax2.plot(kept, h.val_HSS[h.epoch == kept].iloc[0], "*", color=BLUE, ms=10)
    ax.set_title(f"seed {sd}", fontsize=9); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    if sd == 1: ax.set_ylabel("Validation loss", color=GREY)
    if sd == 3: ax2.set_ylabel("Validation HSS", color=BLUE)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r8_val_hss_curves.png"), dpi=200); plt.close(fig)

# ======================= Run 9 data and figures (no early stopping) =======================
R9 = os.path.join(BO, "Run_20261030_185302_last")
r9_cmp = pd.read_csv(os.path.join(R9, "comparison_vs_Run_20261013_104853.csv"))
r9_ls = pd.read_csv(os.path.join(R9, "lead_summary.csv"))

def r9diff(L, split, quantity):
    r = r9_cmp[(r9_cmp.lead == L) & (r9_cmp.window == "w0") & (r9_cmp.split == split) & (r9_cmp.quantity == quantity)
               & (r9_cmp.thresholds == "global")].iloc[0]
    s = f"{r.difference:+.3f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
    return (f"<b>{s}</b>" if r.ci_low > 0 or r.ci_high < 0 else s), r

def r9row(method, L, split, boot=False):
    d = r9_ls[(r9_ls.method == method) & (r9_ls.lead == L) & (r9_ls.window == 0) & (r9_ls.split == split)
              & (r9_ls.station == "all") & r9_ls.thresholds.isin(["global", "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None

def r9ensdiff(method, L, split):
    r = r9row(f"FogNet ensemble - {method}", L, split, boot=True)
    if r is None:
        return "-"
    s = f"{r.HSS_mean:+.3f} [{r.HSS_ci_low:+.2f}, {r.HSS_ci_high:+.2f}]"
    return f"<b>{s}</b>" if r.HSS_ci_low > 0 else s

def seed_split_hss(run_dir, L, split):
    pr = pd.read_csv(os.path.join(run_dir, f"lead_{L}h_w0", "seed_summary_per_run.csv"))
    g = pr[pr.split == split].HSS
    return g.mean(), g.std()

r9_hist = []
for L in LEADS:
    for sd in (1, 2, 3):
        h9 = pd.read_csv(os.path.join(R9, f"lead_{L}h_w0", f"seed_{sd}", "training_history.csv"))
        h7 = pd.read_csv(os.path.join(R7, f"lead_{L}h_w0", f"seed_{sd}", "training_history.csv"))
        r9_hist.append({"lead": L, "seed": sd, "h9": h9, "h7": h7, "r7_stop": len(h7),
                        "r9_min": int(h9.epoch[h9.val_loss.idxmin()]),
                        "first_drop": int(h9.epoch[h9.learning_rate < 0.0009].min()),
                        "r7_reduced": int((h7.learning_rate < 0.0009).sum()),
                        "same_start": float(np.abs(h7.val_loss.values - h9.val_loss.values[:len(h7)]).max())})
r9_hist = pd.DataFrame(r9_hist)
R9_LATER_MIN = int((r9_hist.r9_min > r9_hist.r7_stop).sum())
R7_ALL_REDUCED = sorted(set(
    int((pd.read_csv(h).learning_rate < 0.0009).sum())
    for h in glob.glob(os.path.join(R7, "lead_*h_w*", "seed_*", "training_history.csv"))))
R7_N_MODELS = len(glob.glob(os.path.join(R7, "lead_*h_w*", "seed_*", "training_history.csv")))

# Validation loss over 50 epochs (Run 9) with the learning rate, against Run 7 (12 h, exact labels)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
for ax, (_, r) in zip(axes, r9_hist[r9_hist.lead == 12].iterrows()):
    ax.plot(r["h9"].epoch, r["h9"].val_loss, color=BLUE, lw=1.3, label="Run 9 (50 epochs)")
    ax.plot(r["h7"].epoch, r["h7"].val_loss, color=ORANGE, lw=1.3, ls="--", label="Run 7 (early stopping)")
    ax.axvline(r["r7_stop"], color=ORANGE, ls=":", lw=1)
    ax.plot(r["r9_min"], r["h9"].val_loss.min(), "*", color=BLUE, ms=9)
    ax2 = ax.twinx(); ax2.semilogy(r["h9"].epoch, r["h9"].learning_rate, color=GREY, lw=0.9, alpha=0.7)
    ax2.set_ylim(1e-9, 1e-2); ax2.set_yticks([1e-8, 1e-6, 1e-4]); ax2.minorticks_off()
    ax2.tick_params(labelsize=7, colors=GREY)
    if r.seed == 3: ax2.set_ylabel("Learning rate (Run 9)", color=GREY)
    ax.set_title(f"12 h, seed {r.seed}", fontsize=9); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    if r.seed == 1: ax.set_ylabel("Validation loss"); ax.legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r9_curves.png"), dpi=200); plt.close(fig)

# Training, validation and test HSS of single models: Run 7 vs Run 9
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
for ax, split, title in zip(axes, ["training", "validation", "testing"], ["Training", "Validation", "Test"]):
    for run_dir, col, lab in [(R7, ORANGE, "Run 7 (early stopping)"), (R9, BLUE, "Run 9 (50 epochs)")]:
        ms = [seed_split_hss(run_dir, L, split) for L in LEADS]
        ax.errorbar(LEADS, [m for m, _ in ms], yerr=[s for _, s in ms], color=col, marker="o", capsize=3, label=lab)
    ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.3)
axes[0].set_ylabel("HSS (single models)"); axes[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r9_splits.png"), dpi=200); plt.close(fig)

# ======================= Run 10 data and figures (no early stopping, +/-3 h labels) =======================
R10 = os.path.join(BO, "Run_20261105_124700_last")
PURPLE_C = "#7d3c98"
r10_cmp = pd.read_csv(os.path.join(R10, "comparison_vs_Run_20261013_104853.csv"))
r10_ls = pd.read_csv(os.path.join(R10, "lead_summary.csv"))
NOES = {0: (R9, r9_cmp), 3: (R10, r10_cmp)}          # no-early-stopping runs per label window

def noes_cmp(w, L, split, quantity):
    c = NOES[w][1]
    return c[(c.lead == L) & (c.window == f"w{w}") & (c.split == split) & (c.quantity == quantity)
             & (c.thresholds == "global")].iloc[0]

def noes_diff(w, L, split, quantity):
    r = noes_cmp(w, L, split, quantity)
    s = f"{r.difference:+.3f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
    return f"<b>{s}</b>" if r.ci_low > 0 or r.ci_high < 0 else s

def r10row(method, L, split, boot=False):
    d = r10_ls[(r10_ls.method == method) & (r10_ls.lead == L) & (r10_ls.window == 3) & (r10_ls.split == split)
               & (r10_ls.station == "all") & r10_ls.thresholds.isin(["global", "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None

def r10ensdiff(method, L, split):
    r = r10row(f"FogNet ensemble - {method}", L, split, boot=True)
    if r is None:
        return "-"
    s = f"{r.HSS_mean:+.3f} [{r.HSS_ci_low:+.2f}, {r.HSS_ci_high:+.2f}]"
    return f"<b>{s}</b>" if r.HSS_ci_low > 0 else s

def seed_split_hss_w(run_dir, L, w, split):
    pr = pd.read_csv(os.path.join(run_dir, f"lead_{L}h_w{w}", "seed_summary_per_run.csv"))
    g = pr[pr.split == split].HSS
    return g.mean(), g.std()

NOES_SIGNS = {}
for w in (0, 3):
    c = NOES[w][1]; c = c[(c.thresholds == "global") & (c.window == f"w{w}")]
    for q in ("mean of seeds", "ensemble"):
        g = c[c.quantity == q]
        NOES_SIGNS[(w, q)] = (int((g.difference >= 0).sum()), len(g), g.difference.min(), g.difference.max())
r10_later, r10_cut, r7w3_reduced = 0, 0, 0
for L in LEADS:
    for sd in (1, 2, 3):
        h7 = pd.read_csv(os.path.join(R7, f"lead_{L}h_w3", f"seed_{sd}", "training_history.csv"))
        h10 = pd.read_csv(os.path.join(R10, f"lead_{L}h_w3", f"seed_{sd}", "training_history.csv"))
        r10_later += int(h10.epoch[h10.val_loss.idxmin()]) > len(h7)
        r10_cut += int((h10.learning_rate < 0.0009 * 0.999).any())
        r7w3_reduced += int((h7.learning_rate < 0.0009 * 0.999).sum())

# Differences to Run 7 of the two no-early-stopping runs (single models and ensembles)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation (2018, 2020)"), (axes[1], "testing", "Test (2022)")]:
    for i, L in enumerate(LEADS):
        for w, col, off in [(0, PURPLE_C, -0.13), (3, GREEN, 0.13)]:
            for q, mk, dy in [("ensemble", "D", -0.05), ("mean of seeds", "o", 0.05)]:
                r = noes_cmp(w, L, split, q)
                ax.errorbar(r.difference, i + off + dy, xerr=[[r.difference - r.ci_low], [r.ci_high - r.difference]],
                            fmt=mk, color=col, ms=4, capsize=2, alpha=1 if q == "ensemble" else 0.55)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"{L} h" for L in LEADS]); ax.invert_yaxis()
    ax.set_xlabel("HSS difference: no early stopping minus Run 7"); ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.3, axis="x")
handles = [plt.Line2D([], [], color=PURPLE_C, marker="s", ls="", label="exact-time labels (Run 9)"),
           plt.Line2D([], [], color=GREEN, marker="s", ls="", label="±3 h labels (Run 10)"),
           plt.Line2D([], [], color="k", marker="D", ls="", label="ensemble of 3"),
           plt.Line2D([], [], color="k", marker="o", ls="", alpha=0.55, label="single models (mean of 3)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "r10_differences.png"), dpi=200); plt.close(fig)

# Training, validation and test HSS of single models, +/-3 h labels: Run 7 vs Run 10
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
for ax, split, title in zip(axes, ["training", "validation", "testing"], ["Training", "Validation", "Test"]):
    for run_dir, col, lab in [(R7, ORANGE, "Run 7 (early stopping)"), (R10, GREEN, "Run 10 (50 epochs)")]:
        ms = [seed_split_hss_w(run_dir, L, 3, split) for L in LEADS]
        ax.errorbar(LEADS, [m for m, _ in ms], yerr=[s for _, s in ms], color=col, marker="o", capsize=3, label=lab)
    ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.3)
axes[0].set_ylabel("HSS (single models, ±3 h labels)"); axes[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "r10_splits.png"), dpi=200); plt.close(fig)

# ======================= Run 11 data and figures (+3 h lead, exact-time labels, 5 seeds) =======================
R11 = os.path.join(BO, "Run_20261117_163345_lead3")
R11_L = os.path.join(R11, "lead_3h_w0")
R11_E3 = os.path.join(R11, "ensemble_seeds_1-3", "lead_3h_w0")     # seeds 1-3 only, comparable with Run 7's 3-seed ensembles
r11_boot = pd.read_csv(os.path.join(R11_L, "bootstrap_ci.csv"))
r11_boot3 = pd.read_csv(os.path.join(R11_E3, "bootstrap_ci.csv"))
r11_ls = pd.read_csv(os.path.join(R11, "lead_summary.csv"))

def r11b(quantity, split, station="all", three=False):
    b = r11_boot3 if three else r11_boot
    return b[(b.quantity == quantity) & (b.split == split) & (b.station == station)
             & b.thresholds.isin(["global", "fixed"])].iloc[0]

def r11diff(quantity, split, station="all", three=False):
    r = r11b(quantity, split, station, three)
    s_ = f"{r.HSS:+.3f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
    return f"<b>{s_}</b>" if r.ci_low > 0 or r.ci_high < 0 else s_

# the bootstrap point scores must reproduce the pipeline's lead summary
for _sp in ("validation", "testing"):
    _ls = r11_ls[(r11_ls.method == "FogNet ensemble") & (r11_ls.split == _sp) & (r11_ls.station == "all")
                 & (r11_ls.thresholds == "global") & (r11_ls.source == "bootstrap")]
    assert len(_ls) == 0 or abs(_ls.HSS_mean.iloc[0] - r11b("FogNet ensemble", _sp).HSS) < 1e-9
# 3-seed folder: copies of seeds 1-3 of the run, identical predictions
for _s in (1, 2, 3):
    assert pd.read_csv(os.path.join(R11_E3, f"seed_{_s}", "predictions.csv")).equals(
        pd.read_csv(os.path.join(R11_L, f"seed_{_s}", "predictions.csv")))

r11_seeds = []
for _s in range(1, 6):
    _j = _json.load(open(os.path.join(R11_L, f"seed_{_s}", "run_summary.json")))
    _h = pd.read_csv(os.path.join(R11_L, f"seed_{_s}", "training_history.csv"))
    r11_seeds.append({"seed": _s, "best": _j["best_epoch"], "run": _j["epochs_run"], "thr": _j["threshold"],
                      "lr_cut": int((_h.learning_rate < 0.0009 * 0.999).sum())})
r11_seeds = pd.DataFrame(r11_seeds)
r11_pr = pd.read_csv(os.path.join(R11_L, "seed_summary_per_run.csv"))

def r11_seed_hss(seed, split):
    return r11_pr[(r11_pr.run == f"seed_{seed}") & (r11_pr.split == split)].HSS.iloc[0]

# samples and fog cases by label hour: 0 h labels (Run 7) and 3 h labels (Run 11), test year
def label_hours(path):
    e = pd.read_csv(path, dtype={"Date": str})
    e = e.assign(hr=e.Date.str[-2:] + " UTC", fog=e.VIS_Cat == 0)
    return e.groupby(["split", "Station", "hr"]).agg(n=("fog", "size"), fog=("fog", "sum")).reset_index()
r11_hours = pd.concat([label_hours(os.path.join(R7, "lead_0h_w0", "seed_1", "predictions.csv")).assign(lead=0),
                       label_hours(os.path.join(R11_L, "seed_1", "predictions.csv")).assign(lead=3)])
R11_TEST_FOG = {L: int(r11_hours[(r11_hours.lead == L) & (r11_hours.split == "testing")].fog.sum()) for L in (0, 3)}
R11_KNOCK_NIGHT = r11_hours[(r11_hours.lead == 3) & (r11_hours.Station == "EIKN") & r11_hours.hr.isin(["03 UTC", "21 UTC"])
                            & (r11_hours.split == "testing")].n.sum()

# Run 11b: the same 3 h task without early stopping (50 epochs, final model), compared with Run 11 by paired bootstrap
R11B = os.path.join(BO, "Run_20261117_233448_last_lead3")
R11B_L = os.path.join(R11B, "lead_3h_w0")
r11b_cmp5 = pd.read_csv(os.path.join(R11B, "comparison_vs_Run_20261117_163345_lead3.csv"))
r11b_cmp3 = pd.read_csv(os.path.join(R11B, "ensemble_seeds_1-3", "comparison_vs_ensemble_seeds_1-3.csv"))
r11b_boot = pd.read_csv(os.path.join(R11B_L, "bootstrap_ci.csv"))
r11b_boot3 = pd.read_csv(os.path.join(R11B, "ensemble_seeds_1-3", "lead_3h_w0", "bootstrap_ci.csv"))
for _s in (1, 2, 3):
    assert pd.read_csv(os.path.join(R11B, "ensemble_seeds_1-3", "lead_3h_w0", f"seed_{_s}", "predictions.csv")).equals(
        pd.read_csv(os.path.join(R11B_L, f"seed_{_s}", "predictions.csv")))

def r11bb(quantity, split, three=False):
    b = r11b_boot3 if three else r11b_boot
    return b[(b.quantity == quantity) & (b.split == split) & (b.station == "all")
             & b.thresholds.isin(["global", "fixed"])].iloc[0]

def r11bdiff_ref(quantity, split, three=False):
    r = r11bb(quantity, split, three)
    s_ = f"{r.HSS:+.3f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
    return f"<b>{s_}</b>" if r.ci_low > 0 or r.ci_high < 0 else s_

def r11bcmp_row(quantity, split, three=False, thr="global"):
    c = r11b_cmp3 if three else r11b_cmp5
    return c[(c.quantity == quantity) & (c.split == split) & (c.thresholds == thr)].iloc[0]

def r11bcmp(quantity, split, three=False, thr="global"):
    r = r11bcmp_row(quantity, split, three, thr)
    s_ = f"{r.benchmark_HSS:.3f} → {r.variant_HSS:.3f}, {r.difference:+.3f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
    return f"<b>{s_}</b>" if r.ci_low > 0 or r.ci_high < 0 else s_

_pr11b = pd.read_csv(os.path.join(R11B_L, "seed_summary_per_run.csv"))
r11b_seeds = []
for _s in range(1, 6):
    _h = pd.read_csv(os.path.join(R11B_L, f"seed_{_s}", "training_history.csv"))
    r11b_seeds.append({"seed": _s, "min_loss": int(_h.epoch[_h.val_loss.idxmin()]),
                       "first_cut": int(_h.epoch[_h.learning_rate < 0.0009 * 0.999].min()),
                       **{sp: _pr11b[(_pr11b.run == f"seed_{_s}") & (_pr11b.split == sp)].HSS.iloc[0]
                          for sp in ("training", "validation", "testing")}})
r11b_seeds = pd.DataFrame(r11b_seeds)
R11B_LATER = int((r11b_seeds.min_loss.values > r11_seeds.run.values).sum())

# HSS against lead time with the new 3 h point (single threshold; Run 7 at 0/6/12 h, Run 11 at 3 h)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
LEADS11 = [0, 3, 6, 12]
for ax, split, title in [(axes[0], "validation", "Validation (2018, 2020)"), (axes[1], "testing", "Test (2022)")]:
    def series(method7, method11, boot=True):
        out = []
        for L in LEADS11:
            if L == 3:
                out.append(r11b(method11, split, three=method11 == "FogNet ensemble").HSS)
            else:
                r = r7re(method7, L, 0, split, boot=boot)
                out.append(np.nan if r is None else r.HSS_mean)
        return out
    for m7, m11, col, mk, lab in [("FogNet ensemble", "FogNet ensemble", "#123a6b", "D", "FogNet ensemble (3 seeds)"),
                                  ("Logistic regression", "Logistic regression", ORANGE, "s", "logistic regression"),
                                  ("Persistence", "Persistence", GREEN, "^", "persistence"),
                                  ("Dew-point rule", "Dew-point rule", "#8e44ad", "v", "dew-point rule")]:
        y = series(m7, m11, boot=(m7 == "FogNet ensemble"))
        ax.plot(LEADS11, y, color=col, marker=mk, lw=1.3, label=lab, alpha=1 if "FogNet" in lab else 0.8)
        ax.plot([3], [y[1]], marker=mk, color=col, ms=10, mfc="none", ls="")
    ax.axvspan(2, 4, color="#eeeeee", zorder=0)
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(LEADS11); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=9.5)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("HSS (pooled, single threshold)")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(os.path.join(FIG, "r11_hss_vs_lead.png"), dpi=200); plt.close(fig)

# ======================= Post-hoc combination of FogNet with the observation at t =======================
RCOMB = os.path.join(BO, "Combination_obs_20261201")
comb = pd.read_csv(os.path.join(RCOMB, "combination.csv"))
comb_k = pd.read_csv(os.path.join(RCOMB, "combination_coefficients.csv"))
COMB_LEADS = [3, 6, 12]

def combr(L, split, q):
    return comb[(comb.lead == L) & (comb.split == split) & (comb.quantity == q)].iloc[0]

def combci(L, split, q):
    r = combr(L, split, q)
    s_ = f"{r.HSS:+.3f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
    return f"<b>{s_}</b>" if r.ci_low > 0 or r.ci_high < 0 else s_

def combk(L, model="Combination"):
    return comb_k[(comb_k.lead == L) & (comb_k.model == model)].iloc[0]

# FogNet ensemble minus persistence on the persistence samples must reproduce the bootstrap files of Runs 7 and 11
for _L, _b in [(3, r11_boot3), (6, pd.read_csv(os.path.join(R7RE, "lead_6h_w0", "bootstrap_ci.csv"))),
               (12, pd.read_csv(os.path.join(R7RE, "lead_12h_w0", "bootstrap_ci.csv")))]:
    for _sp in ("validation", "testing"):
        _d = _b[(_b.quantity == "FogNet ensemble - Persistence") & (_b.split == _sp) & (_b.station == "all")
                & (_b.thresholds == "global")].HSS.iloc[0]
        assert abs((combr(_L, _sp, "FogNet ensemble").HSS - combr(_L, _sp, "Persistence").HSS) - _d) < 1e-9, (_L, _sp)

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), sharey=True)
for ax, split, title in [(axes[0], "validation", "Validation (2018, 2020)"), (axes[1], "testing", "Test (2022)")]:
    for i, (q, col, lab) in enumerate([("Persistence", GREEN, "persistence"), ("FogNet ensemble", "#123a6b", "FogNet ensemble"),
                                       ("Combination", RED, "FogNet + observation at t")]):
        rr = [combr(L, split, q) for L in COMB_LEADS]
        ax.bar([L + (i - 1) * 0.5 for L in COMB_LEADS], [v.HSS for v in rr], width=0.5, color=col, alpha=0.85, label=lab,
               yerr=[[v.HSS - v.ci_low for v in rr], [v.ci_high - v.HSS for v in rr]], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(COMB_LEADS); ax.set_xticklabels([f"{L} h" for L in COMB_LEADS]); ax.set_title(title, fontsize=9.5)
    ax.grid(alpha=0.3, axis="y"); ax.axhline(0, color="k", lw=0.6)
axes[0].set_ylabel("HSS (persistence samples)")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "comb_obs.png"), dpi=200); plt.close(fig)

# synthesis figure across all runs
fig, ax = plt.subplots(figsize=(9.6, 3.0))
names = ["Run 0", "Run 1", "Run 2", "Run 3", "Run 4", "Run 5", "Run 6", "Run 7", "Run 8a", "Run 8b", "Run 9"]
vals = [r0["testing"]["HSS"], r1["testing"]["HSS"], mean_sd(r2_runs, "testing")[0], r3["testing"]["HSS"],
        mean_sd(r4_runs, "testing")[0], r5[(24, "testing")]["HSS"][0], mean_sd(r6_runs, "testing")[0],
        r7row("FogNet", 24, 0, "testing").HSS_mean] + [r8row(k, "FogNet", 24, 0, "testing").HSS_mean for k in R8] + \
       [r9row("FogNet", 24, "testing").HSS_mean]
errs = [0, 0, mean_sd(r2_runs, "testing")[1], 0, mean_sd(r4_runs, "testing")[1], r5[(24, "testing")]["HSS"][1], mean_sd(r6_runs, "testing")[1],
        r7row("FogNet", 24, 0, "testing").HSS_std] + [r8row(k, "FogNet", 24, 0, "testing").HSS_std for k in R8] + \
       [r9row("FogNet", 24, "testing").HSS_std]
ax.bar(range(11), vals, yerr=errs, capsize=3, color=[GREY] * 5 + [BLUE] * 6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
ax.set_xticks(range(11)); ax.set_xticklabels([f"{n}\n{d}" for n, d in zip(names, ["inherited", "1 run", "5 seeds", "no regul.", "grid", "Cork/Knock/\nWaterford", "Cork/Knock/\nDublin", "Cork/\nKnock", "epoch by\nval. HSS", "+ class\nweights", "no early\nstopping"])], fontsize=7)
ax.set_ylabel("Test HSS (24 h, pooled)")
ax.set_title("Headline test HSS per run (grey: wrong region; Run 0 not comparable)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "synthesis2.png"), dpi=200); plt.close(fig)

# ======================= styles and building blocks =======================
ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1d3d5c")
PART = ParagraphStyle("PART", parent=ss["Title"], fontSize=26, leading=32, textColor=NAVY, spaceBefore=6 * cm)
CH = ParagraphStyle("CH", parent=ss["Heading1"], fontSize=19, leading=23, spaceAfter=10, textColor=NAVY)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.2, spaceBefore=9, spaceAfter=3, textColor=NAVY)
H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontSize=10.5, spaceBefore=6, spaceAfter=2, textColor=NAVY)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.7, leading=13.4, spaceAfter=4)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=2)
EQ = ParagraphStyle("EQ", parent=B, fontName="Courier", fontSize=8.8, leading=12, leftIndent=18, spaceAfter=5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.4, leading=11, textColor=colors.HexColor("#555555"), spaceAfter=8)
CELL = ParagraphStyle("CELL", parent=B, fontSize=8.1, leading=10.3, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
GTERM = ParagraphStyle("GTERM", parent=B, fontName="Helvetica-Bold", spaceAfter=0, spaceBefore=4)
GDEF = ParagraphStyle("GDEF", parent=B, leftIndent=12, spaceAfter=3)
W = A4[0] - 3.6 * cm

def status_box(kind, text):
    col = {"valid": ("#e8f5ec", "#3c9a5f"), "withdrawn": ("#fdecea", "#c0392b"), "info": ("#eef3f9", "#2a6fb0"),
           "paper": ("#f5f0fa", "#7d3c98")}[kind]
    st = ParagraphStyle("st" + kind, parent=B, backColor=colors.HexColor(col[0]), borderColor=colors.HexColor(col[1]),
                        borderWidth=0.9, borderPadding=6, spaceBefore=4, spaceAfter=10)
    return Paragraph(text, st)

def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [Paragraph(t, BUL, bulletText="•") for t in items]

def table(rows, widths, shade=True):
    data = [[Paragraph(str(c), CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c7ccd1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf3"))]
    if shade:
        for i in range(2, len(rows), 2):
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fa")))
    t.setStyle(TableStyle(st)); return t

def img(path, width=W, max_h=9.5 * cm):
    w, h = PILImage.open(path).size
    width_ = min(width, max_h * w / h)
    return Image(path, width=width_, height=width_ * h / w)

def figure(path, caption, width=W, max_h=9.5 * cm):
    return KeepTogether([img(path, width, max_h), P(caption, CAP)])

def f3(v): return "-" if v != v else f"{v:.3f}"
def pm(m, s): return f"{m:.3f} ± {s:.3f}"

def scores_table(rs):
    rows = [["Split", "Threshold", "HSS", "PSS", "POD", "FAR", "CSI", "Hits / misses / false alarms / correct rej."]]
    for s, lab in [("training", "Training"), ("validation", "Validation"), ("testing", "Test")]:
        r = rs[s]; thr = r.get("Threshold", r.get("Optimal Threshold", np.nan))
        rows.append([lab, f3(thr), f3(r["HSS"]), f3(r["PSS"]), f3(r["POD"]), f3(r["FAR"]), f3(r["CSI"]),
                     f"{int(r['Hit'])} / {int(r['Miss'])} / {int(r['FA'])} / {int(r['CR'])}"])
    return table(rows, [1.9 * cm, 1.7 * cm] + [1.35 * cm] * 5 + [W - 10.35 * cm])

story = []
chapter_no = [0]
def part(title, subtitle):
    story.append(PageBreak()); story.append(P(title, PART))
    story.append(P(subtitle, ParagraphStyle("PS", parent=B, fontSize=11, alignment=1, textColor=colors.HexColor("#555555"))))
def chapter(title):
    chapter_no[0] += 1
    story.append(PageBreak()); story.append(P(f"Chapter {chapter_no[0]}. {title}", CH))
def appendix(letter, title):
    story.append(PageBreak()); story.append(P(f"Appendix {letter}. {title}", CH))
def paper_notes(items):
    story.append(status_box("paper", "<b>Notes for papers.</b><br/>" + "<br/>".join(f"• {t}" for t in items)))

# ======================= front matter =======================
story += [Spacer(1, 5 * cm),
          P("Fog Forecasting", ParagraphStyle("BT", parent=ss["Title"], fontSize=30, leading=36, textColor=NAVY)),
          P("A research log of the FogNet baseline for fog prediction at Irish airports from ERA5 reanalysis",
            ParagraphStyle("BS", parent=B, fontSize=13, leading=17, alignment=1, textColor=colors.HexColor("#444444"))),
          Spacer(1, 1.2 * cm),
          P("Debjit Majumder<br/>PhD project, University College Dublin, with Met Éireann<br/>29 September - 1 December 2026",
            ParagraphStyle("BA", parent=B, fontSize=11, leading=16, alignment=1)),
          Spacer(1, 2.5 * cm),
          P("Detailed edition. Part I documents the methods shared by all experiments; Part II records each training run as "
            "a chapter, in the order they were carried out; Part III draws the results together. Runs 0-4 were later found to "
            "use the wrong geographic region (Chapter 10) and are kept as a record; Runs 5-11 hold the valid results. "
            "Definitions of all terms are collected in Appendix E.",
            ParagraphStyle("BI", parent=B, fontSize=9.5, leading=13, alignment=1, textColor=colors.HexColor("#555555"))),
          PageBreak(), P("Contents", CH)]
toc = TableOfContents()
toc.levelStyles = [ParagraphStyle("t0", parent=B, fontSize=10.3, leading=15.5, fontName="Helvetica-Bold"),
                   ParagraphStyle("t1", parent=B, fontSize=9.3, leading=12.5, leftIndent=14)]
story.append(toc)

# ======================= Chapter 1 =======================
chapter("Introduction")
story.append(P("1.1 Motivation", H2))
story.append(P("Fog reduces visibility below 1 km and disrupts air, road and sea transport. At Irish airports fog is a "
               "frequent and costly hazard: Met Éireann's 1991-2020 climatology lists about 98 fog days per year at Cork and "
               "more at Knock, the foggiest airport in Ireland. Fog forms through processes - radiative cooling, moist "
               "advection over cooler surfaces, turbulent mixing, aerosol activation - that act on scales smaller than the grid "
               "of operational numerical weather prediction (NWP) models, so NWP visibility forecasts are unreliable. Machine "
               "learning offers a way to learn the relationship between large-scale atmospheric fields and observed fog."))
story.append(P("1.2 Objectives", H2))
story += bullets([
    "Establish a faithful, reproducible implementation of FogNet (Kamangir et al., 2021) as the benchmark for all later "
    "models of this PhD.",
    "Determine how well FogNet, or a variant of it, diagnoses and forecasts fog at Irish airports from <b>reanalysis</b> "
    "(ERA5) rather than from NWP forecasts.",
    "Quantify skill against lead time and against simple reference forecasts, with honest evaluation (no tuning on test data, "
    "several random seeds).",
    "Near-term output: a submission to IGARSS 2027.",
])
story.append(P("1.3 The FogNet paper", H2))
story.append(P("Kamangir, H., Collins, W., Tissot, P., King, S. A., Dinh, H. T. H., Durham, N., Rizzo, J. (2021). FogNet: A "
               "multiscale 3D CNN with double-branch dense block and attention mechanism for fog prediction. <i>Machine "
               "Learning with Applications</i>, 5, 100038."))
story += bullets([
    "<b>Task:</b> binary classification of visibility at Mustang Beach Airport (KRAS, Texas) below 1600, 3200 or 6400 m, at "
    "6, 12 and 24 h lead time (9 classifiers). Low visibility counts only when the station reports fog or mist (FG/BR).",
    "<b>Inputs:</b> 288-384 two-dimensional fields on a 32×32 grid (12 km spacing, about 384 km): NAM analyses and NAM "
    "forecasts valid up to the target time (for 24 h: analysis, +3, +12 and +24 h), plus MUR satellite SST at 1 km.",
    "<b>Architecture:</b> five physics-based predictor groups, each with two parallel branches (variable-wise and spatial-wise "
    "dense blocks with attention), fused by multiscale dilated 3D convolutions (Chapter 3).",
    "<b>Training:</b> Adam, grid search of learning rate, dropout and L2 on validation loss, early stopping with patience 5.",
    "<b>Evaluation:</b> threshold maximising HSS on the calibration (training) data, applied to an independent 2018-2020 test "
    "set; FogNet outperformed the HREF ensemble (24 h, at most 1600 m: HSS 0.50, PSS 0.52, POD 0.54, FAR 0.50).",
    "<b>Key difference to this work:</b> the paper post-processes NWP <i>forecasts</i> of the target time; here the inputs are "
    "reanalysis <i>analyses</i> at and before the input time only.",
])
story.append(P("1.4 Overview of the experiments", H2))
story.append(table([
    ["Run", "Folder", "Dates", "Purpose", "Status"],
    ["0", "before_rsp", "29 Sep", "Inherited pipeline as found", "Not valid"],
    ["1", "Run_02_10_2026_1", "2 Oct", "First run with the paper-faithful FogNet", "Wrong region"],
    ["2", "Run_20261002_142357", "2 Oct", "5 seeds and reference forecasts", "Wrong region"],
    ["3", "Diag_no_regularisation", "6-7 Oct", "Does regularisation limit learning?", "Wrong region"],
    ["4", "Grid_20261007_154036", "7 Oct", "Hyperparameter search", "Wrong region"],
    ["5", "Run_20261009_131113", "9-10 Oct", "Corrected region; Cork, Knock, Waterford; 4 lead times", "<b>Valid</b>"],
    ["6", "Grid_20261010_203348", "10-11 Oct", "Hyperparameter search; Cork, Knock, Dublin; 24 h", "<b>Valid</b>"],
    ["7", "Run_20261013_104853", "13-18 Oct", "Cork and Knock; 4 lead times; exact and ±3 h labels; per-station thresholds; bootstrap intervals; seed ensemble; dew-point rule", "<b>Valid</b>"],
    ["8", "Run_20261026_142000_hss, Run_20261028_002302_hss_cw", "26-29 Oct", "Training variants: epoch by validation HSS; plus class weights", "<b>Valid</b>"],
    ["9", "Run_20261030_185302_last", "30 Oct-2 Nov", "No early stopping (50 epochs, final model); exact-time labels", "<b>Valid</b>"],
    ["10", "Run_20261105_124700_last", "5-8 Nov", "No early stopping with ±3 h labels (confirmation of Run 9)", "<b>Valid</b>"],
    ["11", "Run_20261117_163345_lead3, Run_20261117_233448_last_lead3", "17-18 Nov", "3 h lead time, exact-time labels (labels at 03/09/15/21 UTC), 5 seeds; with early stopping and with 50 epochs", "<b>Valid</b>"],
], [1.0 * cm, 4.3 * cm, 1.7 * cm, W - 9.6 * cm, 2.6 * cm]))
story.append(P("1.5 How to read this log", H2))
story.append(P("Each run chapter follows the same structure: <b>motivation</b> (why the run was made), <b>configuration</b> "
               "(exactly what was run), <b>results</b>, <b>interpretation</b> and <b>notes for papers</b> (statements that can "
               "be reused, with their caveats). A coloured box at the top gives the run's status. Terms in bold are defined in "
               "the glossary (Appendix E)."))

# ======================= PART I =======================
part("Part I - Methods", "Data, model and evaluation protocol shared by all experiments")

chapter("Data")
story.append(P("2.1 Reanalysis inputs", H2))
story.append(P("All inputs come from ERA5, ECMWF's fifth-generation global reanalysis, as stored in the anemoi dataset "
               "<i>aifs-ea-an-oper-0001-mars-n320-1979-2023-6h-v8</i> on the AIHPC S3 store: analyses (not forecasts) on the "
               "N320 reduced Gaussian grid (about 31 km spacing, 542,080 cells), every 6 hours (00, 06, 12, 18 UTC) from 1979 to "
               "2023, 101 variables. Longitudes are stored from 0° to 360° (Chapter 10)."))
story.append(table([
    ["FogNet name", "ERA5 variable", "Description", "Units", "Levels"],
    ["u10, v10", "10u, 10v", "Wind components at 10 m", "m/s", "surface"],
    ["t2m, d2m", "2t, 2d", "Temperature and dew point at 2 m", "K", "surface"],
    ["sp", "sp", "Surface pressure (used for derived humidity)", "Pa", "surface"],
    ["skt", "skt", "Skin temperature (SST over sea)", "K", "surface"],
    ["t, u, v", "t_*, u_*, v_*", "Temperature and wind components", "K, m/s", "1000, 925, 850, 700 hPa"],
    ["q", "q_*", "Specific humidity", "kg/kg", "1000, 925, 850, 700 hPa"],
    ["w", "w_*", "Vertical velocity (pressure tendency)", "Pa/s", "1000, 925, 850, 700 hPa"],
], [2.4 * cm, 2.6 * cm, 5.4 * cm, 1.6 * cm, W - 12.0 * cm]))
story.append(P("Table 2.1. The 26 ERA5 variables read. Levels are those available in the paper's surface-to-700 hPa layer; "
               "the paper used 975-700 hPa every 25 hPa.", CAP))
story.append(P("2.2 Derived predictors", H2))
story.append(P("Paper predictors without an ERA5 equivalent are derived (Bolton, 1980), with T and Td in K and pressures in hPa:"))
story += [P(t, EQ) for t in [
    "e_s(T)  = 6.112 exp( 17.67 (T - 273.15) / (T - 29.65) )      saturation vapour pressure",
    "RH_2m   = 100 e_s(Td_2m) / e_s(T_2m)                          relative humidity at 2 m (%)",
    "e       = q p / (0.622 + 0.378 q)                             vapour pressure on a level",
    "RH_lev  = 100 e / e_s(T_lev)                                  relative humidity on a level (%)",
    "q_2m    = 0.622 e_s(Td_2m) / (p_s - 0.378 e_s(Td_2m))          specific humidity at 2 m (kg/kg)",
    "T_LCL   = 1 / ( 1/(Td_2m - 56) + ln(T_2m/Td_2m)/800 ) + 56    temperature at the LCL (K)",
    "TMP-DPT = T_2m - Td_2m;  DPT-SST = Td_2m - SST;  TMP-SST = T_2m - SST   with SST = skt",
]]
story.append(P("The derivations were checked against known values (saturated air gives RH 100% and T_LCL = T_2m; 10 °C at "
               "1013 hPa gives 7.6 g/kg). Friction velocity, turbulent kinetic energy and visibility have no ERA5 source "
               "in this store and are omitted."))
story.append(P("2.3 Predictor groups", H2))
story.append(table([
    ["Group (paper §2.2)", "Predictors at each input time", "Per time", "Total (3 times)"],
    ["G1 Wind", "u10, u (4 levels), v10, v (4 levels)", "10", "30"],
    ["G2 Turbulence / moisture", "q (4 levels)  [TKE not available]", "4", "12"],
    ["G3 Thermodynamic profile", "t2m, t (4), d2m, RH 2 m, RH (4)", "11", "33"],
    ["G4 Moisture / microphysics", "q 2 m, T-Td 2 m, T_LCL, w (4)  [visibility not available]", "7", "21"],
    ["G5 Sea surface", "SST, Td-SST, T-SST (384×384 inside the model)", "3", "9"],
], [3.9 * cm, W - 8.2 * cm, 1.8 * cm, 2.5 * cm]))
story.append(P("Table 2.2. Groups used from Run 1 onwards (105 channels). Each group stacks its predictors at t - 12 h, t - 6 h "
               "and t along the variable axis, oldest first, as the paper stacks several NAM times; the order within the stack "
               "is not specified in the paper.", CAP))
story.append(P("2.4 Spatial patches", H2))
story.append(P("Inputs are regridded by nearest neighbour to a regular 32×32 grid of 3.4° latitude × 5.6° longitude (about "
               "12 km spacing, 384 km across, the paper's domain size). From Run 5 onward each sample uses a patch <b>centred on "
               "its station</b>; the nearest ERA5 cell is found by great-circle distance on the sphere, which is independent of "
               "the longitude convention. Each patch's matched corners and match distances are saved with the data and the "
               "pipeline stops if any point is more than 50 km from a cell (observed maximum: 21-22 km). Runs 0-4 used a fixed "
               "box (50.12-53.52°N, 11.29-5.69°W) with a flawed lookup (Chapter 10)."))
story.append(table([
    ["Station", "ICAO", "Latitude", "Longitude", "Fog days/yr (Met Éireann 1991-2020)", "Used in"],
    ["Cork", "EICK", "51.84°N", "8.49°W", "97.8", "Runs 1-6"],
    ["Knock (Ireland West)", "EIKN", "53.91°N", "8.82°W", "highest in Ireland", "Runs 5-6"],
    ["Waterford", "EIWF", "52.19°N", "7.09°W", "third highest", "Run 5"],
    ["Dublin", "EIDW", "53.42°N", "6.27°W", "32.3", "Run 6"],
], [3.2 * cm, 1.4 * cm, 1.8 * cm, 1.9 * cm, 4.4 * cm, W - 12.7 * cm]))
story.append(P("2.5 Fog labels", H2))
story += bullets([
    "<b>Source:</b> METAR reports (routine and special) from the Iowa State University Mesonet archive, about 48 per day at "
    "Cork and Dublin.",
    "<b>Fog:</b> a report with visibility below 1000 m, a fog or mist present-weather group (FG, BCFG, MIFG, PRFG, FZFG or BR; "
    "not VCFG, fog in the vicinity) and wind below 15 kt. The FG/BR condition follows the paper (§2.3), so rain or haze alone "
    "are not fog; the wind rule follows Met Éireann advice that fog does not occur with winds of 15-20 kt.",
    "<b>Matching:</b> a 6-hourly label time is fog if any report within ±30 minutes is fog, non-fog if reports exist but none "
    "is fog, and missing otherwise. Missing times are dropped, as in the paper (§3.3).",
    "<b>Lead time:</b> inputs at time t are labelled with the fog state at t + lead (0, 6, 12 or 24 h). Labels for late-December "
    "inputs come from the following January.",
    "<b>Fog window (from Run 7):</b> optionally, a label time is fog if any report within ±h hours is fog (h = 3: the "
    "<b>±3 h labels</b>); h = 0 is the ±30 min matching above (the <b>exact-time labels</b>). Input cubes are shared.",
    "<b>Coverage:</b> Knock does not report at night and was largely closed in 2020-2021; Waterford has no reports for 2011-2012; "
    "Cork and Dublin are nearly complete except early 2011.",
])
story.append(P("2.6 Years and splits", H2))
story.append(P("Training: 2011-2017, 2019, 2021. Validation: 2018, 2020. Test: 2022. Splits are by calendar year so that "
               "autocorrelated weather does not leak between splits within a season. All months are used (Cork fog varies "
               "little through the year, per Met Éireann)."))

chapter("Model")
story.append(P("3.1 Overview", H2))
story.append(P("FogNet is a 3D convolutional network that treats each predictor group as a volume (variables × latitude × "
               "longitude). The implementation (src/FogNet.py, src/FogNetConfig.py, PyTorch) follows Section 2.4 and Fig. 6 of "
               "the paper. Tensors use the layout (batch, channels, variables, 32, 32)."))
story.append(P("3.2 Per-group double branch", H2))
story += bullets([
    "<b>Variable-wise branch.</b> A dense block of 4 layers, each BatchNorm, PReLU and a 1×1×9 convolution (along the "
    "variable axis) with 12 filters; each layer sees the input and all previous outputs, and the block returns the 4 outputs "
    "concatenated (48 maps). A 1×1×Depth convolution then collapses the variable axis to 1 (48 maps), followed by "
    "<b>variable-wise attention</b>: average- and max-pooled descriptors pass through a shared MLP (48 to 3 to 48 units, ReLU), "
    "are summed and passed through a sigmoid to weight the 48 maps.",
    "<b>Spatial-wise branch.</b> A 1×1×Depth convolution collapses the raw input to one 32×32 map; a dense block of 4 layers "
    "with 3×3×1 kernels (48 maps) follows; <b>spatial attention</b> averages and max-pools across the maps, applies a 7×7 "
    "convolution and a sigmoid, and multiplies the maps by the resulting 32×32 weight map.",
    "The two branches run in parallel, as in the paper (which reported that a sequential design lost spatial correlations).",
])
story.append(P("3.3 Fusion and classification", H2))
story.append(P("The five variable-wise outputs are concatenated along the variable axis (48 × 5 × 32 × 32), as are the five "
               "spatial-wise outputs. Each passes through a <b>multiscale dilated block</b>: three parallel 3×3×3 convolutions "
               "with dilation 1, 2 and 3 (48 filters each, BatchNorm and PReLU), concatenated to 144 maps. Global average pooling "
               "gives 144 features per branch; the 288 features pass through dropout and a linear layer to two logits (fog, "
               "non-fog). The softmax is applied in the loss and at prediction time."))
story.append(P("3.4 Group 5 (sea surface)", H2))
story.append(P("Group 5 is stored at 32×32 and resampled inside the model to 384×384 with bicubic interpolation (paper §2.4.7; "
               "done in the model to keep stored data small). Fig. 6 of the paper's reduction then brings it back to 32×32: "
               "max-pooling 2×2 with stride 3 (to 128×128), a 3×3×3 convolution with 32 filters and 2×2 pooling (64×64), a "
               "3×3×3 convolution with 1 filter and 2×2 pooling (32×32). It then enters the standard double branch."))
story.append(P("3.5 Choices not specified in the paper", H2))
story += bullets([
    "Attention reduction ratio 16 and 7×7 spatial-attention kernel, the defaults of CBAM (Woo et al., 2018), which the paper builds on.",
    "BatchNorm and PReLU after the 1×1×Depth reductions, the dilated convolutions and the Group 5 convolutions.",
    "Dense blocks return the concatenation of their 4 layer outputs (48 maps), matching the 48-map sizes stated in the paper.",
    "Ordering of input times within each group (oldest first) and per-variable standardisation (Chapter 4).",
])

chapter("Training and evaluation protocol")
story.append(P("4.1 Normalisation", H2))
story.append(P("Every input variable (per group and per position in the variable axis) is standardised to zero mean and unit "
               "standard deviation using statistics computed over the training samples only, and the same statistics are "
               "applied to validation and test data and saved with each trained model (norm_stats.npz)."))
story.append(P("4.2 Optimisation", H2))
story += bullets([
    "<b>Loss:</b> unweighted cross-entropy between the predicted class probabilities and the labels (see Appendix E). Class "
    "imbalance is handled by the threshold (4.4), as in the paper; a class-weighted loss exists only as an option.",
    "<b>Optimiser:</b> Adam, learning rate 0.0009, batch size 32. The learning rate is reduced 10-fold when validation loss has "
    "not improved for 4 epochs (the paper's 'dynamic learning rate').",
    "<b>L2 penalty:</b> L2 × sum of squared convolution weights added to the loss (paper §2.4.6), implemented as Adam weight "
    "decay of 2 × L2 on convolution weights only. Paper value 0.001.",
    "<b>Dropout:</b> 0.4 on the 288 fused features (paper value for 24 h).",
    "<b>Early stopping:</b> at most 50 epochs; training stops after 5 epochs without improvement in validation loss, and the "
    "model with the lowest validation loss is kept. From Run 8 two options exist outside the paper: epoch selection and early "
    "stopping by validation HSS, and a class-weighted loss (Chapter 14); from Run 9, training without early stopping "
    "(Chapter 15). With patience 5 for stopping and 4 for the learning-rate cut, training ends in the epoch in which the cut "
    "would take effect, so the cut never acted under loss-based early stopping (Chapter 15).",
    "<b>Batching:</b> training data are read one station-year at a time in random order, shuffled within each file, to keep "
    "memory bounded (memory-mapped .npy cubes).",
])
story.append(P("4.3 Reproducibility", H2))
story += bullets([
    "Random seeds fix weight initialisation, data order and dropout; deterministic GPU kernels are enforced where available. "
    "Max-pooling and bicubic-upsampling gradients have no deterministic GPU version, so runs with the same seed agree "
    "closely but not bit-exactly; in practice Run 4 reproduced Run 2 exactly.",
    "Every pipeline run is saved in its own folder with its full log, settings, git commit and any uncommitted code changes.",
    "Hardware: one NVIDIA H100 MIG slice (1g.10gb) on AIHPC; PyTorch 2.11 (CUDA 12.8). A training run takes about 35-45 min "
    "with one station and 1.5-2 h with three stations.",
])
story.append(P("4.4 Decision threshold", H2))
story.append(P("The model outputs P(fog) and P(non-fog). A threshold on P(non-fog) is scanned from 0.000 to 0.999 in steps of "
               "0.001 on the <b>training</b> predictions, and the value maximising HSS is chosen; it is then applied unchanged to "
               "validation and test (paper §3.1). Choosing it on validation or test data would inflate their scores. From Run 7 every "
               "score is also given with <b>per-station thresholds</b>, each chosen on one station's training samples."))
story.append(P("4.5 Scores", H2))
story.append(P("Scores come from the confusion matrix of fog forecasts (hits, misses, false alarms, correct rejections). The "
               "headline score is HSS; PSS, POD, FAR and CSI are also reported (Appendix E). <b>Pooled</b> scores use all "
               "samples of all stations together with one threshold; <b>per-station</b> scores use each station's samples with "
               "the same threshold. Results over several seeds are reported as mean ± standard deviation."))
story.append(P("4.6 Reference forecasts", H2))
story += bullets([
    "<b>Climatology:</b> the training fog rate as a constant probability; HSS 0 by construction (the no-skill anchor).",
    "<b>Persistence:</b> the fog state observed at the input time (exact-time observation, ±30 min) is forecast for "
    "t + lead (not defined at lead 0).",
    "<b>Logistic regression:</b> FogNet's 105 inputs at the grid point at the centre of the patch (the station), standardised "
    "on training data, with the threshold chosen on training data like FogNet.",
    "<b>Dew-point rule (from the Run 7 re-evaluation):</b> fog if the 2 m dew-point depression at the station grid point is at "
    "most a threshold chosen on training data and the 10 m wind is below 15 kt, from ERA5 at the input time.",
    "All references are scored on exactly the same samples as FogNet.",
    "<b>Confidence intervals (from Run 7):</b> 95% day-block bootstrap intervals for each score and paired intervals for the "
    "differences FogNet minus reference, from saved per-sample predictions (Chapter 13).",
    "<b>Seed ensemble (from Run 7):</b> besides the mean score of the single seed models, the seeds' probabilities are "
    "averaged per sample into one forecast, with its own threshold chosen on training data (Chapter 13).",
    "<b>Permutation importance (from the Run 7 re-evaluation):</b> one predictor group, or one input time, is shuffled "
    "across samples within each station and the drop in HSS of the trained models is measured with their training "
    "thresholds; 5 repeats, no retraining (Chapter 13).",
])

# ======================= PART II =======================
part("Part II - Experiments", "One chapter per run, in the order carried out")

chapter("Run 0 - the inherited pipeline (before_rsp)")
story.append(status_box("withdrawn", "<b>Status: not valid.</b> Kept as the starting point. Labels, inputs and evaluation all "
                                     "had defects (Appendix B), and the inputs did not cover Ireland (Chapter 10)."))
story.append(P("Motivation", H2))
story.append(P("This is the output of the pipeline as found at the start of the project (29 September 2026), before any changes. "
               "It documents the starting point and the reasons for the audit that followed."))
story.append(P("Configuration", H2))
story += bullets([
    "<b>Model:</b> a PyTorch port of FogNet with sequential branches, a single-layer attention, 3-layer dense blocks with depth "
    "kernel 7, spatial attention without sigmoid, dilations 1/3/5 and 24 filters.",
    "<b>Inputs:</b> 83 ERA5 variables at 12 levels (1000-100 hPa). Group cubes were formed by truncating one variable list to "
    "fixed channel counts (81, 72, 81, 45, 9), so G1 and G3 were identical and G4 lacked humidity, vertical velocity and "
    "geopotential; the SST branch received 2 m temperature as a 32×32 patch in a zero 383×383 array; no normalisation.",
    "<b>Labels:</b> fog if any of Shannon, Dublin, Knock, Waterford or Belfast reported visibility below 1000 m, at the same time "
    "as the inputs (labelled '24 h' but not shifted); missing reports filled as non-fog.",
    "<b>Training:</b> learning rate 0.0001, dropout 0.3, at most 30 epochs, patience 15, inverse-frequency class weights.",
    "<b>Evaluation:</b> a separate HSS-optimal threshold for each split, including the test set.",
    "<b>Data:</b> 13,148 training samples (769 fog), 2,924 validation (165), 1,460 test (80).",
])
story.append(P("Results", H2))
story.append(scores_table(r0))
story.append(P("Table 5.1. Scores reported by the inherited code (each split with its own threshold).", CAP))
story.append(figure(os.path.join(R0, "loss.png"), "Figure 5.1. Accuracy and loss curves of Run 0.", max_h=6.5 * cm))
story.append(P("Interpretation", H2))
story += bullets([
    "The scores (test HSS 0.104) are not interpretable: the label was taken at the input time and partly from input fields "
    "(leakage), the test threshold was tuned on the test set (optimistic), inputs were unnormalised and duplicated, and the "
    "domain lookup was wrong.",
    "The run triggered a systematic audit of data, model and evaluation (Appendix B).",
])
paper_notes(["Not reportable as a result. Useful only to motivate careful pipeline validation in a methods section."])

chapter("Run 1 - first paper-faithful FogNet (Run_02_10_2026_1)")
story.append(status_box("withdrawn", "<b>Status: wrong region.</b> Model, labels and evaluation are correct; the inputs came from "
                                     "a strip over south-east England (Chapter 10)."))
story.append(P("Motivation", H2))
story.append(P("The first end-to-end run after rebuilding FogNet to the paper's specification and fixing labels, inputs and "
               "evaluation (Part I)."))
story.append(P("Configuration", H2))
story += bullets([
    "Model as in Chapter 3; hyperparameters of paper Table 2 for 24 h (learning rate 0.0009, dropout 0.4, L2 0.001).",
    "Inputs: the five groups of Table 2.2 (105 channels), standardised on training years; fixed (flawed) domain.",
    "Labels: Cork only, at t + 24 h, FG/BR and wind rules, all months, missing times dropped.",
    "Data: 12,215 training samples (659 fog, 5.4%), 2,914 validation (148), 1,455 test (41).",
    "One run without a fixed seed.",
])
story.append(P("Results", H2))
story.append(scores_table(r1))
story.append(P(f"Table 6.1. Run 1 scores; threshold chosen on training data. Median predicted fog probability "
               f"{p1['training'][0]:.3f}, maximum {p1['training'][1]:.2f} (training).", CAP))
story.append(figure(os.path.join(R1, "loss(1).png"), "Figure 6.1. Accuracy and loss curves: 10 epochs, best validation loss "
                    "at epoch 5; accuracy stays at the non-fog share of the data.", max_h=6.5 * cm))
story.append(P("Interpretation", H2))
story += bullets([
    "HSS of about 0.11-0.12 on every split: no overfitting, but little learned. Training loss stayed near the base-rate loss "
    "(always predicting the fog rate) and the model was never confident (fog probability at most about 0.3).",
    "Accuracy (94.6%) equals the non-fog share and is therefore uninformative for this rare-event task.",
])
paper_notes(["Superseded by Run 5. Shows why accuracy must not be used for rare events (Appendix E, 'accuracy')."])

chapter("Run 2 - five seeds and reference forecasts (Run_20261002_142357)")
story.append(status_box("withdrawn", "<b>Status: wrong region</b> (Chapter 10). The protocol introduced here - several seeds, "
                                     "reference forecasts, per-run folders - is used in all later runs."))
story.append(P("Motivation", H2))
story.append(P("A single run cannot separate model skill from random variation. This run measured run-to-run spread with 5 "
               "seeds and placed FogNet's skill in context with reference forecasts on identical samples."))
story.append(P("Configuration", H2))
story.append(P("As Run 1, with seeds 1-5 and deterministic training; climatology, persistence and logistic regression as "
               "references (Chapter 4). Total run time 3.5 h (about 40 min per seed)."))
story.append(P("Results", H2))
rows = [["HSS", "Training", "Validation", "Test"]]
rows.append(["<b>FogNet (5 seeds)</b>"] + [f"<b>{pm(*mean_sd(r2_runs, s))}</b>" for s in ("training", "validation", "testing")])
for m in ["Logistic regression", "Persistence", "Climatology"]:
    rows.append([m] + [f3(ref2(m, s)) for s in ("training", "validation", "testing")])
story.append(table(rows, [4.5 * cm] + [(W - 4.5 * cm) / 3] * 3))
story.append(P("Table 7.1. FogNet (mean ± sd over seeds) and reference forecasts.", CAP))
rows = [["Seed", "Epochs (best)", "HSS train", "HSS val", "HSS test", "Threshold"]]
for _, r in r2_runs[r2_runs.split == "testing"].iterrows():
    tr = r2_runs[(r2_runs.run == r.run) & (r2_runs.split == "training")].iloc[0]
    va = r2_runs[(r2_runs.run == r.run) & (r2_runs.split == "validation")].iloc[0]
    rows.append([r.run.replace("seed_", ""), "", f3(tr.HSS), f3(va.HSS), f3(r.HSS), f3(r.Threshold)])
for i, (ep, best) in enumerate([(17, 12), (8, 3), (11, 6), (13, 8), (7, 2)], start=1):
    rows[i][1] = f"{ep} ({best})"
story.append(table(rows, [1.4 * cm, 2.6 * cm] + [(W - 4.0 * cm) / 4] * 4))
story.append(P("Table 7.2. Per-seed results.", CAP))
story.append(figure(os.path.join(FIG, "r2_hss.png"), "Figure 7.1. HSS of FogNet and the references.", max_h=6 * cm))
story.append(figure(os.path.join(FIG, "r2_loss.png"), "Figure 7.2. Loss per epoch; dashed line: base-rate loss.", max_h=6 * cm))
story.append(P("Interpretation", H2))
story += bullets([
    "FogNet (test 0.085 ± 0.032) was below persistence on validation and below logistic regression on test.",
    "FogNet underfitted: a linear model on one grid point fitted the training data better (HSS 0.174 vs 0.104).",
    "Seed spread (test HSS 0.054-0.136) was as large as differences between methods.",
])
paper_notes(["Methodological point retained: always report several seeds and simple references on identical samples."])

chapter("Run 3 - regularisation diagnostic (Diag_no_regularisation)")
story.append(status_box("withdrawn", "<b>Status: wrong region</b> (Chapter 10). Its conclusion was later re-tested on correct data "
                                     "and not confirmed (Run 6)."))
story.append(P("Motivation", H2))
story.append(P("If FogNet underfits because L2 and dropout suppress learning, removing them should let it fit the training data. "
               "This is a standard 'can the model overfit?' check."))
story.append(P("Configuration", H2))
story.append(P("As Run 2, seed 1, but L2 0, dropout 0 and no early stopping (20 epochs)."))
story.append(P("Results", H2))
r2s1 = {s: r2_runs[(r2_runs.run == "seed_1") & (r2_runs.split == s)].iloc[0] for s in ("training", "validation", "testing")}
story.append(table([
    ["Seed 1, HSS", "Training", "Validation", "Test", "Max P(fog), training"],
    ["Paper settings (Run 2)"] + [f3(r2s1[s]["HSS"]) for s in ("training", "validation", "testing")] + ["0.15"],
    ["<b>No L2, no dropout</b>"] + [f"<b>{f3(r3[s]['HSS'])}</b>" for s in ("training", "validation", "testing")] + [f"{p3['training'][1]:.2f}"],
], [4.6 * cm] + [(W - 4.6 * cm) / 4] * 4))
story.append(figure(os.path.join(FIG, "r3_loss.png"), "Figure 8.1. Seed 1 with and without regularisation: training loss falls "
                    "to 0.170 without it, while validation loss is lowest at epoch 2.", max_h=6 * cm))
story.append(P("Interpretation", H2))
story.append(P("At the time this suggested that the paper's regularisation was too strong for weak ERA5 signals. Because the inputs "
               "were not from Ireland, the finding was withdrawn; on the corrected data (Run 6) removing regularisation gave no "
               "advantage."))
paper_notes(["Do not cite. Illustrates the value of re-testing conclusions after data corrections."])

chapter("Run 4 - hyperparameter search (Grid_20261007_154036)")
story.append(status_box("withdrawn", "<b>Status: wrong region</b> (Chapter 10). The exact reproduction of Run 2 by stage 2 remains a "
                                     "valid reproducibility check."))
story.append(P("Motivation", H2))
story.append(P("To configure FogNet as the paper did (§2.4.6): compare L2 and dropout within Table 2 ranges by validation loss, "
               "then train the best setting with several seeds."))
story.append(P("Configuration", H2))
story.append(P("Stage 1: L2 in {0.00001, 0.0001, 0.001} × dropout in {0.2, 0.4}, learning rate 0.0009, seed 1. Stage 2: best "
               "setting, seeds 1-5. Stage 3: summaries and references. Run time 7.4 h."))
story.append(P("Results", H2))
rows = [["L2", "Dropout", "Best val. loss", "Best epoch / run", "HSS train", "HSS val", "HSS test"]]
for _, r in r4_grid.iterrows():
    rows.append([f"{r.weight_penalty:g}", f"{r.dropout:g}", f"{r.best_val_loss:.4f}", f"{int(r.best_epoch)} / {int(r.epochs_run)}",
                 f3(r.training_HSS), f3(r.validation_HSS), f3(r.testing_HSS)])
story.append(table(rows, [1.6 * cm, 1.6 * cm, 2.4 * cm, 2.6 * cm] + [(W - 8.2 * cm) / 3] * 3))
story.append(P("Table 9.1. Stage 1 ranked by validation loss; the paper's own setting won.", CAP))
story.append(figure(os.path.join(FIG, "r4_grid.png"), "Figure 9.1. Validation loss per setting and HSS per setting.", max_h=6.5 * cm))
story.append(P("Interpretation", H2))
story += bullets([
    "The six settings were within 0.003 in validation loss, less than the epoch-to-epoch noise (0.004-0.008).",
    "Validation loss and HSS disagreed; cross-entropy is dominated by non-fog samples.",
    f"Stage 2 reproduced Run 2 to the last digit (test HSS {pm(*mean_sd(r4_runs, 'testing'))}).",
])
paper_notes(["Reproducibility: identical seeds and settings reproduced results exactly (deterministic pipeline)."])

chapter("The domain error - discovery and fix")
story.append(status_box("info", "<b>Why Runs 0-4 are not valid for Ireland.</b>"))
story.append(P("What went wrong", H2))
story.append(P("The ERA5 store lists longitudes from 0.28° to 359.72°, so Ireland lies at about 349-354°. The pipeline located its "
               "32×32 domain with longitudes from -11.29° to -5.69° using a nearest-neighbour search in (latitude, longitude) "
               "degrees. For every such longitude the nearest stored value was about 0.3°E (distance about 9° versus about 351° "
               "the other way round), so all 32 columns were filled from the same north-south strip over south-east England and "
               "the English Channel."))
story.append(figure(os.path.join(FIG, "domain_error.png"), "Figure 10.1. Intended domain and the strip actually used.", max_h=7.5 * cm))
story.append(P("Discovery", H2))
story.append(P("While writing the station-centred patch extraction, the lookup was compared with the dataset metadata "
               "(<i>area 0.0 to 359.718</i>). The first line of the Run 5 log confirmed it: 'longitudes 0.28 to 359.72'."))
story.append(P("Consequences", H2))
story += bullets([
    "No east-west structure and no Irish information in the inputs of Runs 0-4: hence their weak skill, horizontally banded "
    "saliency maps, and a 'Cork' logistic regression that used data near Greenwich.",
    "All conclusions about Irish fog from those runs are withdrawn.",
])
story.append(P("Fix and safeguards", H2))
story += bullets([
    "Nearest-neighbour search on the unit sphere (great-circle distance), valid for any longitude convention.",
    "Patch corners and match distances saved per station; the pipeline aborts if any point is more than 50 km from a cell.",
    "A synthetic test with 0-360° longitudes confirmed that each patch centres on its station.",
])
paper_notes(["A cautionary methods note: coordinate conventions (0-360 vs -180-180) must be verified when regridding reanalysis."])

chapter("Run 5 - corrected region, three stations, four lead times (Run_20261009_131113)")
story.append(status_box("valid", "<b>Status: valid.</b> First results for Ireland; the station set was revised in Run 6."))
story.append(P("Motivation", H2))
story.append(P("To obtain valid results with the corrected grid, increase the data with more airports, and measure skill "
               "against lead time - from diagnosis at the observation time to a 24 h forecast."))
story.append(P("Configuration", H2))
story += bullets([
    "Station-centred patches (Chapter 2.4) for Cork, Knock and Waterford; lead times 0, 6, 12 and 24 h.",
    "Input cubes built once per station-year (shared by all lead times); label files per lead time select cube rows.",
    "Paper-configured FogNet (learning rate 0.0009, L2 0.001, dropout 0.4), 3 seeds per lead time; references pooled and per station.",
    "Run time 25.7 h including data preparation for 36 station-years.",
])
story.append(table([
    ["Split", "Years", "Cork", "Knock", "Waterford", "Total"],
    ["Training", "2011-2017, 2019, 2021", "12,212 (659 fog)", "7,744 (594 fog)", "5,404 (111 fog)", "25,360 (1,364 fog)"],
    ["Validation", "2018, 2020", "2,914 (148 fog)", "1,540 (94 fog)", "1,492 (37 fog)", "5,946 (279 fog)"],
    ["Test", "2022", "1,455 (41 fog)", "840 (55 fog)", "744 (4 fog)", "3,039 (100 fog)"],
], [1.9 * cm, 3.4 * cm] + [(W - 5.3 * cm) / 4] * 4))
story.append(P("Table 11.1. Samples at 24 h lead (other leads differ by a few samples). Waterford 2011-2012 had no reports.", CAP))
story.append(P("Results", H2))
rows = [["", "Method", "0 h", "6 h", "12 h", "24 h"]]
for split, lab in [("validation", "Validation"), ("testing", "Test 2022")]:
    rows.append([lab, "<b>FogNet</b> (3 seeds)"] + [f"<b>{pm(*r5[(L, split)]['HSS'])}</b>" for L in LEADS])
    rows.append(["", "Logistic regression"] + [f3(r5ref("Logistic regression", L, split)) for L in LEADS])
    rows.append(["", "Persistence"] + [f3(r5ref("Persistence", L, split)) for L in LEADS])
story.append(table(rows, [2.1 * cm, 3.6 * cm] + [(W - 5.7 * cm) / 4] * 4, shade=False))
story.append(P("Table 11.2. Pooled HSS. Persistence is undefined at 0 h.", CAP))
story.append(figure(os.path.join(FIG, "r5_lead.png"), "Figure 11.1. HSS against lead time (shading: ±1 sd over seeds).", max_h=7 * cm))
rows = [["FogNet, test 2022", "0 h", "6 h", "12 h", "24 h"]]
for k, lab in [("PSS", "PSS"), ("POD", "POD"), ("FAR", "FAR"), ("CSI", "CSI")]:
    rows.append([lab] + [pm(*r5[(L, "testing")][k]) for L in LEADS])
story.append(table(rows, [3.0 * cm] + [(W - 3.0 * cm) / 4] * 4))
story.append(P("Table 11.3. Further FogNet scores on the test year.", CAP))
story.append(figure(os.path.join(FIG, "r5_station.png"), "Figure 11.2. Validation HSS per station.", max_h=6 * cm))
rows = [["Test HSS, FogNet", "0 h", "6 h", "12 h", "24 h", "Test fog cases"]]
for st, name, nt in [("EICK", "Cork", 41), ("EIKN", "Knock", 55), ("EIWF", "Waterford", 4)]:
    rows.append([name] + [pm(*r5st(L, "testing", st)) for L in LEADS] + [str(nt)])
story.append(table(rows, [2.8 * cm] + [(W - 5.2 * cm) / 4] * 4 + [2.4 * cm]))
story.append(P("Table 11.4. Per-station test HSS.", CAP))
story.append(figure(os.path.join(FIG, "r5_loss.png"), "Figure 11.3. Training at 24 h lead.", max_h=6 * cm))
story.append(figure(os.path.join(R5, "lead_0h", "seed_1", "XAI_Saliency_Map.png"),
                    "Figure 11.4. Saliency (wind group) for one Cork fog case at lead 0: attention on the Celtic Sea south of Cork. "
                    "A single illustrative example.", width=7.5 * cm, max_h=7.5 * cm))
story.append(P("Interpretation", H2))
story += bullets([
    "Skill decays smoothly with lead time: HSS about 0.40 (diagnosis) to 0.16 (24 h); the 24 h test HSS (0.162 ± 0.024) is "
    "almost double the withdrawn figure.",
    "At 0 h FogNet ties logistic regression: local conditions suffice for diagnosis.",
    "At 6-24 h FogNet is ahead of both references, most clearly at 12 h (test 0.219 vs 0.136): spatial context (upstream "
    "moisture, sea surface) adds skill to forecasts. At 24 h the margin is within the seed spread.",
    "Persistence collapses at 12 h (opposite time of day) and recovers at 24 h: fog follows the diurnal cycle strongly.",
    "Knock is predicted best (highest fog rate); Waterford's few fog cases make its scores unreliable.",
])
paper_notes([
    "Headline (pending confidence intervals): FogNet diagnoses fog from ERA5 with HSS about 0.4 and forecasts it with HSS "
    "0.31 (6 h), 0.24 (12 h) and 0.16 (24 h) on validation; it beats persistence and logistic regression at forecast leads.",
    "Lead 0 is a diagnosis: ERA5 assimilates screen-level temperature and humidity (possibly from these stations) but not visibility.",
    "Pooled scores mix stations with different fog rates; see Run 6.",
])

chapter("Run 6 - hyperparameter search on corrected data with Dublin (Grid_20261010_203348)")
story.append(status_box("valid", "<b>Status: valid.</b> Corrected region; stations Cork, Knock and Dublin; 24 h lead."))
story.append(P("Motivation", H2))
story += bullets([
    "Repeat the paper's hyperparameter search (§2.4.6) on correct data, replacing the withdrawn Runs 3 and 4.",
    "Replace Waterford, which has data gaps and only 4 test fog cases, by Dublin, which reports around the clock.",
    "Use two seeds per setting, report validation HSS alongside validation loss, and include a no-regularisation diagnostic.",
])
story.append(P("Configuration", H2))
story += bullets([
    "Stations: Cork (EICK), Knock (EIKN), Dublin (EIDW); lead time 24 h; data for Dublin prepared within this run (all four "
    "lead times, for later sweeps).",
    "Stage 1: L2 in {0.00001, 0.0001, 0.001} × dropout in {0.2, 0.4} (all within the paper's Table 2 ranges), plus L2 0 / dropout 0 "
    "as a diagnostic outside the ranges; learning rate 0.0009; seeds 1 and 2 (14 runs).",
    "Selection: lowest mean best-validation-loss among settings within the paper's ranges; validation HSS reported alongside.",
    "Stage 2: the selected setting with seeds 1-5. Stage 3: summaries and reference forecasts.",
    "Run time 24.9 h (data preparation for Dublin, 19 training runs).",
])
story.append(table([
    ["Split", "Cork", "Knock", "Dublin", "Total"],
    ["Training", "12,215 (659 fog)", "7,748 (592 fog)", "12,251 (126 fog)", "32,214 (1,377 fog)"],
    ["Validation", "2,914 (148 fog)", "1,538 (96 fog)", "2,924 (31 fog)", "7,376 (275 fog)"],
    ["Test", "1,455 (41 fog)", "840 (55 fog)", "1,458 (19 fog)", "3,753 (115 fog)"],
], [2.2 * cm] + [(W - 2.2 * cm) / 4] * 4))
story.append(P("Table 12.1. Samples at 24 h lead. Dublin has complete records but a fog rate of about 1% of 6-hourly samples "
               "(Appendix C).", CAP))
story.append(P("Results - stage 1", H2))
rows = [["L2", "Dropout", "Seeds", "Best val. loss", "Val HSS", "Train HSS", "Test HSS", "Best epoch", "Note"]]
for _, r in r6_grid.iterrows():
    rows.append([f"{r.weight_penalty:g}", f"{r.dropout:g}", str(int(r.seeds)), pm(r.val_loss_mean, r.val_loss_std),
                 pm(r.val_HSS_mean, r.val_HSS_std), f3(r.train_HSS_mean), f3(r.test_HSS_mean), f"{r.best_epoch_mean:.1f}",
                 "selected" if (r.weight_penalty == 1e-5 and r.dropout == 0.4) else ("diagnostic" if not r.in_paper_ranges else "")])
story.append(table(rows, [1.4 * cm, 1.4 * cm, 1.1 * cm, 2.8 * cm, 2.5 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, W - 13.9 * cm]))
story.append(P("Table 12.2. Stage 1 ranked by mean best validation loss.", CAP))
story.append(figure(os.path.join(FIG, "r6_grid.png"), "Figure 12.1. Mean validation loss and validation HSS per setting "
                    "(error bars: sd over 2 seeds).", max_h=6.5 * cm))
story.append(figure(os.path.join(FIG, "r6_stage1_curves.png"), "Figure 12.2. Validation loss of all 14 stage 1 runs. In 11 runs the "
                    "lowest value occurs at epoch 1 or 2.", max_h=6.5 * cm))
story.append(P("Results - stage 2 (selected setting L2 0.00001, dropout 0.4, 5 seeds)", H2))
rows = [["", "HSS", "PSS", "POD", "FAR", "CSI"]]
for split, lab in [("training", "Training"), ("validation", "Validation"), ("testing", "Test 2022")]:
    rows.append([lab] + [pm(*mean_sd(r6_runs, split, k)) for k in ["HSS", "PSS", "POD", "FAR", "CSI"]])
story.append(table(rows, [2.4 * cm] + [(W - 2.4 * cm) / 5] * 5))
story.append(P("Table 12.3. Pooled scores of the selected setting (mean ± sd over 5 seeds).", CAP))
rows = [["", "Station", "FogNet HSS", "FogNet PSS", "FogNet POD", "FogNet FAR", "Log. regr. HSS", "Persist. HSS", "Fog cases"]]
for split, lab in [("validation", "Validation"), ("testing", "Test")]:
    for st, name in ST6:
        rows.append([lab if st == "EICK" else "", name] + [pm(*r6st(split, st, k)) for k in ["HSS", "PSS", "POD", "FAR"]] +
                    [f3(r6ref("Logistic regression", split, st)), f3(r6ref("Persistence", split, st)), str(int(r6_st.loc[(split, st), ("fog", "mean")]))])
    rows.append(["", "<b>Pooled</b>", f"<b>{pm(*mean_sd(r6_runs, split))}</b>", pm(*mean_sd(r6_runs, split, 'PSS')),
                 pm(*mean_sd(r6_runs, split, 'POD')), pm(*mean_sd(r6_runs, split, 'FAR')),
                 f3(r6ref("Logistic regression", split)), f3(r6ref("Persistence", split)), ""])
story.append(table(rows, [1.6 * cm, 1.6 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 1.9 * cm, 1.8 * cm, W - 15.3 * cm], shade=False))
story.append(P("Table 12.4. Per-station and pooled scores at 24 h.", CAP))
story.append(figure(os.path.join(FIG, "r6_stations.png"), "Figure 12.3. HSS per station and pooled: FogNet against the references.",
                    max_h=6.5 * cm))
story.append(figure(os.path.join(FIG, "r5_vs_r6.png"), "Figure 12.4. Validation HSS of Run 5 (with Waterford) and Run 6 (with "
                    "Dublin). Cork and Knock are unchanged.", max_h=6 * cm))
story.append(figure(os.path.join(FIG, "r6_stage2_loss.png"), "Figure 12.5. Stage 2 training curves (star: epoch kept).", max_h=6 * cm))
story.append(P("Interpretation", H2))
story.append(P("Hyperparameters", H3))
story += bullets([
    "All seven settings lie within 0.154-0.159 in mean validation loss, and differences between settings are smaller than "
    "between the two seeds of the same setting (seed 2 has the higher loss in almost every setting). The selection is "
    "decided by noise; the selected setting (L2 0.00001, dropout 0.4) and the paper's (0.001, 0.4) perform alike "
    "(stage 2: validation 0.098 ± 0.015, test 0.092 ± 0.014; paper setting in stage 1: 0.093 and 0.089).",
    "Validation loss and HSS disagree again: the highest validation HSS belongs to L2 0.001, dropout 0.2 (0.097).",
    "Removing regularisation gives no advantage, refuting the withdrawn conclusion of Run 3 on correct data.",
    "<b>Conclusion:</b> within the paper's ranges FogNet is insensitive to L2 and dropout; the paper's own values are kept for "
    "the benchmark.",
])
story.append(P("Early stopping", H3))
story.append(P("In 11 of 14 stage 1 runs the validation loss is lowest after 1-2 epochs and rises afterwards, so the model kept "
               "is nearly untrained. With few fog cases, cross-entropy on validation data is dominated by the non-fog majority "
               "and is a poor criterion for choosing the epoch; choosing it by validation HSS is a natural modification for a "
               "reanalysis-adapted variant."))
story.append(P("Effect of Dublin on pooled scores", H3))
story += bullets([
    "Cork (validation 0.161) and Knock (0.174) are unchanged from Run 5 (0.160 and 0.170), but the pooled validation HSS fell "
    "from 0.161 to 0.098 and the pooled test HSS from 0.162 to 0.092.",
    "Dublin contributes 12,251 training samples with a fog rate of about 1%. FogNet detects half of Dublin's fog cases (POD "
    "0.51) with a PSS of 0.35, but 97% of its Dublin fog warnings are false alarms, giving HSS 0.04.",
    "The cause is the single decision threshold shared by stations with very different fog rates: a threshold suited to Cork "
    "and Knock produces many false alarms at Dublin, which dominate the pooled confusion matrix.",
    "With Dublin included, FogNet falls below persistence (0.149) and logistic regression (0.140) on the pooled validation "
    "score, although it beats logistic regression at Knock and Dublin individually.",
])
paper_notes([
    "FogNet is insensitive to L2 and dropout within the paper's ranges (7 settings × 2 seeds, 24 h, ERA5).",
    "Validation cross-entropy is a poor model-selection criterion for rare events; validation loss and HSS disagree.",
    "Pooled skill across stations with different climatologies depends strongly on the thresholding strategy; per-station "
    "thresholds or per-station reporting are needed for a fair headline number.",
])

chapter("Run 7 - Cork and Knock, two label definitions, confidence intervals (Run_20261013_104853)")
story.append(status_box("valid", "<b>Status: valid.</b> Corrected region; stations Cork and Knock; lead times 0, 6, 12 and 24 h; "
                                 "exact-time and ±3 h fog labels; paper hyperparameters; three seeds. The persistence reference "
                                 "for the ±3 h labels was recomputed after a correction on 15 October (Section 'The persistence "
                                 "correction'); FogNet and logistic regression are unaffected. Re-evaluated on 18 October "
                                 "with the seed ensemble (Section 'Re-evaluation - seed ensemble'), and on 8 November with a dew-point "
                                 "rule as a further reference (Section 'Re-evaluation - dew-point rule'), and on 9 November with "
                                 "permutation importance (Section 'Re-evaluation - permutation importance'), all without "
                                 "retraining."))
story.append(P("Motivation", H2))
story += bullets([
    "<b>Station set.</b> After reviewing the data quality of Runs 5 and 6, the supervisors decided (12 October 2026) that all "
    "runs use only Cork (EICK) and Knock (EIKN) until a station with better data is found. Waterford has long reporting gaps "
    "and few fog cases; Dublin has complete records but only about 1% fog in 6-hourly samples, which distorted the pooled "
    "scores of Run 6.",
    "<b>Per-station thresholds.</b> Run 6 suggested that one decision threshold shared by stations with different fog rates "
    "lowers the pooled score. This run reports every score with both the paper's single threshold and a threshold per station.",
    "<b>Fog-window labels.</b> Fog lasts a few hours and is often missed by 6-hourly label times (Appendix C). A second label "
    "definition, fog at any time within ±3 h of the label time, roughly doubles the fog cases.",
    "<b>Uncertainty.</b> Earlier runs reported only the spread over seeds. Day-block bootstrap intervals now quantify the "
    "sampling uncertainty of each score and of FogNet's margin over each reference.",
    "<b>Benchmark sweep.</b> Run 6 showed that FogNet is insensitive to L2 and dropout within the paper's ranges, so the paper's "
    "values are used for the lead-time benchmark.",
])
story.append(P("What is new in this run", H2))
story.append(P("Fog-window labels", H3))
story.append(P("With window h, a label time T is fog if any METAR report in [T - h, T + h] is fog (visibility below 1000 m, FG/BR "
               "code, wind below 15 kt), non-fog if reports exist in that interval but none is fog, and missing otherwise. h = 0 "
               "keeps the paper's matching of ±30 min (the <b>exact-time</b> labels); h = 3 h gives the <b>±3 h</b> labels. The "
               "input cubes are identical for both, so the two label sets differ only in the targets (folders <i>&lt;lead&gt;HOURS</i> "
               "and <i>&lt;lead&gt;HOURS_W3</i>)."))
story.append(P("Per-station thresholds", H3))
story.append(P("Besides the paper's single HSS-optimal threshold chosen on all training samples ('global'), a threshold is chosen "
               "for each station on that station's training samples only ('per-station') and applied to its validation and test "
               "samples. The pooled per-station score is computed from the sum of the stations' confusion matrices. Both rules "
               "use training data only."))
story.append(P("Day-block bootstrap", H3))
story.append(P("All samples whose label time falls on the same calendar day (both stations) form a block. Days are drawn with "
               "replacement 2000 times; for each resample the confusion matrices of every forecast are recomputed from the saved "
               "per-sample predictions and thresholds (nothing is retrained or re-thresholded). The 2.5 and 97.5 percentiles give "
               "a 95% interval. Because all forecasts are evaluated on the same resampled days, the differences FogNet minus "
               "reference are <b>paired</b>. FogNet's score is the mean HSS over the three seeds in each resample. A difference "
               "whose interval excludes zero is printed in bold in the tables below."))
story.append(P("Configuration", H2))
story += bullets([
    "Stations Cork (EICK) and Knock (EIKN); years 2011-2022; training 2011-2017, 2019, 2021; validation 2018, 2020; test 2022.",
    "Lead times 0, 6, 12, 24 h × label windows 0 (exact time) and 3 h × seeds 1-3: 24 training runs.",
    "Hyperparameters of the paper (Table 2, 24 h): learning rate 0.0009, L2 0.001, dropout 0.4; batch 32; at most 50 epochs; "
    "early stopping with patience 5 on validation loss.",
    "References (climatology, persistence, logistic regression) and bootstrap intervals for every lead time and label window.",
    "Code: git commit 15118f8 ('Per station threshold added'); run time 34.3 h (13 October 10:49 to 14 October 21:04 UTC). "
    "Persistence for the ±3 h labels recomputed on 15 October with the corrected reference code.",
])
rows = [["Split", "Cork exact", "Cork ±3 h", "Knock exact", "Knock ±3 h", "Total exact", "Total ±3 h"]]
for split, lab in [("training", "Training"), ("validation", "Validation"), ("testing", "Test")]:
    cells = []
    for st in ["EICK", "EIKN", "all"]:
        for w in WINDOWS:
            r = r7row("FogNet", 24, w, split, station=st)
            st_rows = pd.read_csv(os.path.join(R7, f"lead_24h_w{w}", "seed_summary_stations.csv"))
            q = st_rows[(st_rows.split == split) & (st_rows.station == st) & (st_rows.thresholds == "global")].iloc[0]
            cells.append(f"{int(q.samples_mean):,} ({int(q.fog_mean):,})")
    rows.append([lab] + cells)
story.append(table(rows, [2.0 * cm] + [(W - 2.0 * cm) / 6] * 6))
story.append(P("Table 13.1. Samples (fog cases) at 24 h lead. The ±3 h labels double the fog cases at both stations. Knock gains "
               "samples with the ±3 h labels (validation 1538 to 1685): times without a report at the label time but with one "
               "within ±3 h, mostly around its night closures. The two label sets therefore cover slightly different samples.", CAP))

story.append(P("Results - skill against lead time", H2))
for w, tno in [(0, 2), (3, 3)]:
    rows = [["Split", "Method"] + [f"{L} h" for L in LEADS]]
    for split, lab in [("validation", "Validation"), ("testing", "Test")]:
        for m in ["FogNet", "Logistic regression", "Persistence"]:
            cells = []
            for L in LEADS:
                if m == "FogNet":
                    cells.append(r7fn(L, w, split) + r7ci("FogNet", L, w, split))
                else:
                    cells.append(r7ref(m, L, w, split) + (r7ci(m, L, w, split) if r7ref(m, L, w, split) != "-" else ""))
            rows.append([lab if m == "FogNet" else "", m] + cells)
    story.append(table(rows, [1.9 * cm, 2.9 * cm] + [(W - 4.8 * cm) / 4] * 4, shade=False))
    story.append(P(f"Table 13.{tno}. Pooled HSS, {'exact-time' if w == 0 else '±3 h'} labels, single (paper) threshold. FogNet: "
                   "mean ± sd over 3 seeds; brackets: 95% day-block bootstrap interval. Climatology has HSS 0 throughout.", CAP))
story.append(figure(os.path.join(FIG, "r7_hss_vs_lead_w0.png"), "Figure 13.1. HSS against lead time, exact-time labels. Solid: "
                    "single threshold; dashed: per-station thresholds. Error bars: sd over seeds. Dark diamonds: seed "
                    "ensemble (added in the re-evaluation of 18 October).", max_h=7 * cm))
story.append(figure(os.path.join(FIG, "r7_hss_vs_lead_w3.png"), "Figure 13.2. As Figure 13.1 for the ±3 h labels (persistence "
                    "corrected).", max_h=7 * cm))
story.append(figure(os.path.join(FIG, "r7_hss_vs_lead_windows.png"), "Figure 13.3. FogNet and logistic regression with the two "
                    "label definitions (single threshold).", max_h=7 * cm))

story.append(CondPageBreak(9 * cm))
story.append(P("Results - FogNet against the references", H2))
rows = [["Lead", "Labels", "− Log. regr. (val)", "− Log. regr. (test)", "− Persistence (val)", "− Persistence (test)"]]
for L in LEADS:
    for w in WINDOWS:
        rows.append([f"{L} h" if w == 0 else "", "exact" if w == 0 else "±3 h",
                     r7diff("Logistic regression", L, w, "validation"), r7diff("Logistic regression", L, w, "testing"),
                     r7diff("Persistence", L, w, "validation"), r7diff("Persistence", L, w, "testing")])
story.append(table(rows, [1.2 * cm, 1.4 * cm] + [(W - 2.6 * cm) / 4] * 4))
story.append(P("Table 13.4. HSS difference FogNet minus reference, single threshold, with 95% paired bootstrap interval. Bold: "
               "interval excludes zero. Persistence is undefined at 0 h; comparisons with persistence use the samples where "
               "the observation at the input time exists.", CAP))
story.append(figure(os.path.join(FIG, "r7_differences.png"), "Figure 13.4. The differences of Table 13.4 with their intervals.",
                    max_h=8 * cm))

story.append(P("Results - per station", H2))
rows = [["Station", "Lead", "Exact: val", "Exact: test", "±3 h: val", "±3 h: test", "Log. regr. test (exact / ±3 h)"]]
for st, name in [("EICK", "Cork"), ("EIKN", "Knock")]:
    for L in LEADS:
        rows.append([name if L == 0 else "", f"{L} h", r7fn(L, 0, "validation", station=st), r7fn(L, 0, "testing", station=st),
                     r7fn(L, 3, "validation", station=st), r7fn(L, 3, "testing", station=st),
                     f"{r7ref('Logistic regression', L, 0, 'testing', station=st)} / {r7ref('Logistic regression', L, 3, 'testing', station=st)}"])
story.append(table(rows, [1.6 * cm, 1.1 * cm] + [(W - 2.7 * cm - 3.3 * cm) / 4] * 4 + [3.3 * cm]))
story.append(P("Table 13.5. FogNet HSS per station (single threshold, mean ± sd over seeds). Test fog cases: Cork 41, Knock 55 "
               "(exact); 83 and 93 (±3 h).", CAP))

story.append(CondPageBreak(6 * cm))
story.append(P("Results - single vs per-station thresholds", H2))
rows = [["Lead", "Labels", "FogNet single", "FogNet per-station", "Log. regr. single", "Log. regr. per-station"]]
for L in LEADS:
    for w in WINDOWS:
        rows.append([f"{L} h" if w == 0 else "", "exact" if w == 0 else "±3 h", r7fn(L, w, "testing"),
                     r7fn(L, w, "testing", thr="per_station"), r7ref("Logistic regression", L, w, "testing"),
                     r7ref("Logistic regression", L, w, "testing", thr="per_station")])
story.append(table(rows, [1.2 * cm, 1.4 * cm] + [(W - 2.6 * cm) / 4] * 4))
thr_gap = max(abs(t - r.threshold) for _, r in r7_runs.iterrows() for t in r.st_thr.values())
story.append(P(f"Table 13.6. Pooled test HSS under both threshold rules. The per-station thresholds of FogNet differ from the "
               f"single threshold by at most {thr_gap:.3f} (median "
               f"{np.median([abs(t - r.threshold) for _, r in r7_runs.iterrows() for t in r.st_thr.values()]):.3f}).", CAP))

story.append(P("Results - training behaviour", H2))
rows = [["Labels"] + [f"{L} h" for L in LEADS]]
for w in WINDOWS:
    cells = []
    for L in LEADS:
        e = r7_runs[(r7_runs.lead == L) & (r7_runs.window == w)].best_epoch
        cells.append(", ".join(str(int(x)) for x in e))
    rows.append(["exact" if w == 0 else "±3 h"] + cells)
story.append(table(rows, [2.4 * cm] + [(W - 2.4 * cm) / 4] * 4))
story.append(P("Table 13.7. Epoch with the lowest validation loss (kept model) for seeds 1, 2, 3.", CAP))
story.append(figure(os.path.join(FIG, "r7_val_curves.png"), "Figure 13.5. Validation loss per epoch, exact-time labels (star: "
                    "epoch kept). Training stops 5 epochs after the minimum.", max_h=5.5 * cm))
story.append(figure(os.path.join(FIG, "r5_vs_r7.png"), "Figure 13.6. Pooled FogNet HSS of Run 5 (Cork, Knock, Waterford) and "
                    "Run 7 (Cork, Knock), exact-time labels, same settings.", max_h=6 * cm))

story.append(CondPageBreak(6 * cm))
story.append(P("The persistence correction", H2))
story.append(P("In the first evaluation of this run, persistence for the ±3 h labels used the ±3 h label at the input time t as "
               "'the fog observed at t'. That label covers reports from t - 3 h to t + 3 h, so it includes up to 3 h of "
               "observations that are not available at the input time. At 6 h lead the windows of t and t + 6 h even share the "
               "report at t + 3 h. Persistence was therefore given information from the future and looked almost as good as "
               "FogNet at 6 h. Persistence now always uses the exact-time observation at t (±30 min), for both label sets. "
               "FogNet and logistic regression use only ERA5 inputs and were not affected."))
rows = [["Lead", "Before: val", "Before: test", "Corrected: val", "Corrected: test"]]
for L in [6, 12, 24]:
    rows.append([f"{L} h", f3(R7_PERS_OLD[(L, 'validation')]), f3(R7_PERS_OLD[(L, 'testing')]),
                 r7ref("Persistence", L, 3, "validation"), r7ref("Persistence", L, 3, "testing")])
story.append(table(rows, [2.0 * cm] + [(W - 2.0 * cm) / 4] * 4))
story.append(P("Table 13.8. Persistence HSS with the ±3 h labels before and after the correction.", CAP))

story.append(CondPageBreak(8 * cm))
story.append(P("Re-evaluation - seed ensemble (18 October)", H2))
story.append(P("The scores above describe a typical single FogNet model: each seed's model is scored with its own training "
               "threshold and the three HSS values are averaged ('mean of seeds'). The three trained models can also be combined "
               "into one forecast: for every sample their fog probabilities are averaged, a threshold is chosen for this averaged "
               "forecast on the training samples (same scan and rules as for every other forecast), and it is scored once "
               "('ensemble'). The ensemble was computed on 18 October from the saved per-sample predictions, without retraining, "
               "and added to the bootstrap with the same resampled days; all previously reported numbers are unchanged. Each "
               "lead folder now holds ensemble_predictions.csv and ensemble_thresholds.json."))
for w, tno in [(0, 9), (3, 10)]:
    rows = [["Lead", "Val: mean of seeds", "Val: ensemble", "Test: mean of seeds", "Test: ensemble",
             "Ens. − log. regr. (test)", "Ens. − persistence (test)"]]
    for L in LEADS:
        rows.append([f"{L} h", f3(r7row("FogNet", L, w, "validation").HSS_mean), f"<b>{f3(r7ens(L, w, 'validation'))}</b>",
                     f3(r7row("FogNet", L, w, "testing").HSS_mean), f"<b>{f3(r7ens(L, w, 'testing'))}</b>",
                     r7ensdiff("Logistic regression", L, w, "testing"), r7ensdiff("Persistence", L, w, "testing")])
    story.append(table(rows, [1.2 * cm] + [(W - 1.2 * cm - 7.4 * cm) / 4] * 4 + [3.7 * cm, 3.7 * cm]))
    story.append(P(f"Table 13.{tno}. Single models and seed ensemble, {'exact-time' if w == 0 else '±3 h'} labels, pooled HSS, "
                   "single threshold. Differences with 95% paired bootstrap intervals; bold where the interval excludes zero.", CAP))
rows = [["Lead", "Labels", "Ens. − log. regr. (val)", "Ens. − persistence (val)"]]
for L in LEADS:
    for w in WINDOWS:
        rows.append([f"{L} h" if w == 0 else "", "exact" if w == 0 else "±3 h",
                     r7ensdiff("Logistic regression", L, w, "validation"), r7ensdiff("Persistence", L, w, "validation")])
story.append(table(rows, [1.2 * cm, 1.4 * cm] + [(W - 2.6 * cm) / 2] * 2))
story.append(P("Table 13.11. Ensemble minus references on the validation years (single threshold).", CAP))
story.append(figure(os.path.join(FIG, "r7_ensemble.png"), "Figure 13.7. Single models (mean ± sd over seeds), the seed "
                    "ensemble and logistic regression against lead time.", max_h=6.5 * cm))

story.append(CondPageBreak(8 * cm))
story.append(P("Re-evaluation - dew-point rule (8 November)", H2))
story.append(P("Logistic regression and persistence are statistical references. A forecaster's physical diagnostic was added "
               "as a third: fog is forecast when the 2 m dew-point depression T - Td at the station grid point is at most a "
               "threshold and the 10 m wind is below 15 kt (the wind limit of the labels), both from ERA5 at the input time, "
               "i.e. the information FogNet and logistic regression receive at that grid point. The depression threshold is "
               "chosen on training data like every other threshold; at forecast leads the rule applies the current state to the "
               "target time. The references of Run 7 were recomputed on 8 November in a copy of the run folder "
               "(Run_20261013_104853_re_evaluated) without retraining; all earlier numbers are unchanged."))
rows = [["Lead", "Exact: T - Td threshold", "Exact: test HSS", "±3 h: T - Td threshold", "±3 h: test HSS"]]
for L in LEADS:
    cells = [f"{L} h"]
    for w in WINDOWS:
        t = R7_DPD_K[(L, w)]
        cells += [f"{t['depression_K_global']:.2f} K (Cork {t['depression_K_per_station']['EICK']:.2f}, "
                  f"Knock {t['depression_K_per_station']['EIKN']:.2f})", f3(r7re("Dew-point rule", L, w, "testing").HSS_mean)]
    rows.append(cells)
story.append(table(rows, [1.2 * cm, (W - 1.2 * cm) * 0.32, (W - 1.2 * cm) * 0.18, (W - 1.2 * cm) * 0.32, (W - 1.2 * cm) * 0.18]))
story.append(P("Table 13.12. Dew-point depression thresholds chosen on training data (single threshold; per-station values in "
               "brackets) and the rule's pooled test HSS.", CAP))
rows = [["Lead", "Labels", "Dew-point rule", "Log. regr.", "Persistence", "FogNet ens.", "Ens. − rule (val)", "Ens. − rule (test)"]]
for L in LEADS:
    for w in WINDOWS:
        pe = r7re("Persistence", L, w, "testing")
        rows.append([f"{L} h" if w == 0 else "", "exact" if w == 0 else "±3 h",
                     f3(r7re("Dew-point rule", L, w, "testing").HSS_mean), f3(r7re("Logistic regression", L, w, "testing").HSS_mean),
                     "-" if pe is None else f3(pe.HSS_mean), f3(r7re("FogNet ensemble", L, w, "testing", boot=True).HSS_mean),
                     r7dpddiff("FogNet ensemble", L, w, "validation"), r7dpddiff("FogNet ensemble", L, w, "testing")])
story.append(table(rows, [1.0 * cm, 1.2 * cm] + [(W - 2.2 * cm - 2 * 3.4 * cm) / 4] * 4 + [3.4 * cm, 3.4 * cm]))
story.append(P("Table 13.13. Test HSS of the dew-point rule, the other references and the FogNet ensemble, and the ensemble's "
               "margin over the rule with 95% paired bootstrap intervals (bold: excludes zero).", CAP))
story.append(figure(os.path.join(FIG, "r7_dewpoint.png"), "Figure 13.8. The dew-point rule against lead time, with the FogNet "
                    "ensemble, logistic regression and persistence.", max_h=6.8 * cm))

story.append(CondPageBreak(8 * cm))
story.append(P("Re-evaluation - permutation importance (9 November)", H2))
story.append(P("Which inputs do the trained models rely on? For each seed model, one predictor group (its predictors at all "
               "three input times) is shuffled across samples and the drop in HSS is measured with the model's own training "
               "threshold; nothing is retrained. Shuffling is done within each station, so a station's fields are never replaced "
               "by the other station's. Separately, each input time (t - 12 h, t - 6 h, t) is shuffled across all groups. Every "
               "shuffle is repeated five times; all seeds see the same shuffles, so the seed ensemble is scored too. Before "
               "shuffling, each model's HSS was recomputed and matched the saved scores for every seed, lead and split. The "
               "analysis used the exact-time labels on the validation and test years; 12 h was run first (8 November), 0, 6 and "
               "24 h on 9 November (permutation_importance.py, about 1 h per lead on the MIG slice)."))
for sp, tno in [("testing", 14), ("validation", 15)]:
    rows = [["Shuffled input"] + [f"{L} h" for L in LEADS]]
    rows.append(["<i>Ensemble HSS, unshuffled</i>"] + [f3(r7re("FogNet ensemble", L, 0, sp, boot=True).HSS_mean) for L in LEADS])
    for v in PI_GROUPS + PI_TIMES:
        rows.append([v[0].upper() + v[1:]] + [r7pi_cell(v, L, sp) for L in LEADS])
    story.append(table(rows, [5.0 * cm] + [(W - 5.0 * cm) / 4] * 4))
    story.append(P(f"Table 13.{tno}. Drop in the seed ensemble's HSS when one input is shuffled, "
                   f"{'test year 2022' if sp == 'testing' else 'validation years 2018 and 2020'}, exact-time labels (mean ± sd "
                   "over 5 shuffles). Positive values mean the input is used; values within about ±0.02 are noise.", CAP))
rows = [["Lead", "Split", "Group", "Seed 1", "Seed 2", "Seed 3", "Ensemble"]]
for L in LEADS:
    for sp in ["validation", "testing"]:
        for v in ["G1 wind", "G3 thermodynamic profile", "G4 moisture / microphysics", "G5 sea surface"]:
            first = sp == "validation" and v == "G1 wind"
            rows.append([f"{L} h" if first else "", ("val" if sp == "validation" else "test") if v == "G1 wind" else "",
                         v.split(" ", 1)[0] + " " + v.split(" ", 1)[1].split(" /")[0]]
                        + [f"{r7pi(v, L, sp, m):+.3f}" for m in ["seed_1", "seed_2", "seed_3"]] + [f"{r7pi(v, L, sp):+.3f}"])
story.append(table(rows, [1.1 * cm, 1.1 * cm, 4.2 * cm] + [(W - 6.4 * cm) / 4] * 4))
story.append(P("Table 13.16. Drop in HSS per seed model for wind and for the groups whose importance differs between seeds "
               "(mean over 5 shuffles; G2 is near zero in every model and omitted).", CAP))
story.append(figure(os.path.join(FIG, "r7_permutation.png"), "Figure 13.9. Drop in the seed ensemble's HSS when one predictor "
                    "group or one input time is shuffled, against lead time (error bars: sd over 5 shuffles). The dotted line "
                    "is the unshuffled ensemble HSS, the largest possible drop.", max_h=6.0 * cm))

story.append(P("Interpretation", H2))
story.append(P("Station set", H3))
story += bullets([
    "Without Waterford the pooled FogNet scores rise at 0 and 6 h (test 0.378 to 0.404 and 0.272 to 0.326) and are similar at "
    "12 and 24 h (Figure 13.6).",
    "The per-station scores of Cork and Knock change by -0.04 to +0.05 between Runs 5 and 7 (slightly higher at 0-6 h, "
    "slightly lower at 24 h; e.g. Cork test 6 h 0.229 to 0.283, Knock validation 24 h 0.170 to 0.136). These changes are of "
    "the size of the seed spread and the bootstrap intervals; the pooled gain at 0-6 h comes partly from removing Waterford "
    "and partly from these small per-station changes.",
])
story.append(P("Skill against lead time and the diurnal cycle", H3))
story += bullets([
    "FogNet's skill falls smoothly with lead time, from about 0.40-0.44 at 0 h to 0.15 at 24 h (exact-time labels).",
    "Persistence is near zero at 12 h (test 0.046) and recovers at 24 h (0.153): fog at Cork and Knock forms mostly at night, "
    "so the state 12 h earlier is the opposite phase of the daily cycle, while the state 24 h earlier is the same phase.",
    "At 24 h FogNet, logistic regression and persistence are statistically indistinguishable (all about 0.14-0.15; every "
    "interval of the differences includes zero, except a marginal +0.057 over persistence on validation with ±3 h labels). "
    "From 6-hourly reanalysis at and before the input time, FogNet does not yet add skill beyond the diurnal cycle at 24 h.",
])
story.append(P("Value of spatial context", H3))
story += bullets([
    "At 0 h FogNet and the single-point logistic regression tie (differences within ±0.03, intervals include zero): for "
    "diagnosis, the local state at the station is sufficient.",
    "At 12 h FogNet is better than both references under both label definitions, in validation and test; for ±3 h labels the "
    "test margin over logistic regression is +0.112 [+0.06, +0.17] and over persistence +0.173 [+0.10, +0.25]. At 6 h the "
    "margins are positive throughout and significant in validation, except over logistic regression with exact-time labels "
    "(+0.031 [-0.01, +0.07]). This is the lead range where the 384 km spatial context "
    "pays off.",
])
story.append(P("Fog-window labels", H3))
story += bullets([
    "The ±3 h labels double the fog cases and raise validation HSS at every lead (0 h: 0.437 to 0.505; 6 h: 0.332 to 0.434; "
    "12 h: 0.246 to 0.320; 24 h: 0.148 to 0.186). On the test year the gain is clear at 6 and 12 h, absent at 0 and 24 h.",
    "Scores under the two label definitions describe different events (fog at a time vs fog during a 6 h window) and slightly "
    "different samples, so methods should be compared within a label definition; the ±3 h labels are an alternative target, "
    "not a correction of the exact-time labels.",
    "FogNet's advantage over logistic regression is larger with ±3 h labels in validation at 6 and 12 h and on test at 12 h "
    "(but smaller on test at 6 h), suggesting that fog events over a 6 h window are better captured by spatial patterns than "
    "by the local state.",
])
story.append(P("Per-station thresholds", H3))
story += bullets([
    "With Cork and Knock only, per-station thresholds change the pooled scores by at most about 0.04 in either direction "
    "(Table 13.6), well within the bootstrap intervals; the station thresholds are close to the single threshold. The "
    "threshold problem of Run 6 was specific to Dublin's much lower fog rate. The paper's single threshold is kept as the "
    "headline rule.",
])
story.append(P("Training behaviour", H3))
story += bullets([
    "The best epoch now lies mostly between 4 and 16 (range 2-22), whereas in Run 6 (with Dublin) it was 1-2 in 11 of 14 runs. "
    "The validation loss curves show a real minimum after several epochs (Figure 13.5). One plausible reason is the removal of "
    "Dublin's many near-fog-free samples, but this was not tested separately.",
])
story.append(P("Seed ensemble", H3))
story += bullets([
    f"Averaging the three models raises the pooled HSS in {sum(g > 0 for g in R7_ENS_GAIN)} of {len(R7_ENS_GAIN)} lead / label / "
    f"split combinations (by up to {max(R7_ENS_GAIN):+.3f}); the exception is 0 h, exact-time labels, test "
    f"({min(R7_ENS_GAIN):+.3f}). The models make partly different errors, which averaging cancels.",
    "Against the references the ensemble strengthens the 6-12 h result: on test it beats logistic regression at 6 h (exact "
    "+0.120 [+0.02, +0.22]; ±3 h +0.095 [+0.02, +0.16]) and at 12 h (exact +0.080 [+0.01, +0.15]; ±3 h +0.146 [+0.08, +0.21]), "
    "and persistence at 12 h (exact +0.119 [+0.00, +0.23], lower bound 0.002; ±3 h +0.196 [+0.10, +0.28]) and at 6 h with "
    "±3 h labels (+0.129 [+0.01, +0.24]). With exact-time labels at 6 h the validation margin over logistic regression stays "
    "non-significant (+0.037 [-0.01, +0.08]).",
    "At 24 h the ensemble is ahead of persistence (exact labels: test 0.171 vs 0.153, validation 0.175 vs 0.145) but the "
    "intervals include zero, except over persistence on validation with ±3 h labels (+0.069 [+0.01, +0.12]). 24 h remains "
    "a statistical tie with the diurnal-cycle baseline.",
    "At 0 h the ensemble still ties logistic regression (differences within ±0.03).",
    "Both views are reported: the mean ± sd of single models shows how stable training is; the ensemble is the best forecast "
    "available from the trained models. Comparisons between runs must use ensembles of the same size.",
])
story.append(P("Dew-point rule", H3))
story += bullets([
    "The thresholds chosen on training data are physically sensible: T - Td at most 0.6-0.8 K with exact-time labels (up to "
    "1.1 K with ±3 h labels at 24 h), i.e. near saturation at the station, the textbook condition for fog.",
    "For diagnosis the rule captures most of the skill: test HSS 0.370 (exact) against 0.374 for logistic regression and 0.396 "
    "for the FogNet ensemble; the ensemble's margin is not significant on test (+0.026 [-0.07, +0.13]) but is on validation "
    "(+0.101 [+0.05, +0.16]; ±3 h labels +0.059 [+0.02, +0.10]).",
    "The rule's skill vanishes with lead time (exact labels: 0.126 at 6 h, 0.064 at 12 h, 0.068 at 24 h), because the present "
    "saturation state says little about the state 6-24 h later. The FogNet ensemble keeps 0.37 and 0.22 at 6 and 12 h; its "
    "margin over the rule (+0.16 to +0.25) excludes zero with both label definitions on validation and test, the largest and "
    "clearest margin in the study.",
    "At 24 h the ensemble beats the rule with exact-time labels (test +0.104 [+0.02, +0.18]) but not with ±3 h labels; "
    "persistence, which follows the diurnal cycle, remains the stronger 24 h reference.",
    "Interpretation: the local state at the station is sufficient to diagnose fog, but forecasting it needs information on how "
    "that state will evolve, which FogNet draws from the 384 km patch and the input history.",
])
story.append(P("Permutation importance", H3))
story += bullets([
    "<b>Diagnosis uses the present state, forecasts use its history.</b> Shuffling the inputs at time t removes most of the "
    f"skill at every lead (test drop {r7pi('input time t', 0, 'testing'):.2f} of {r7re('FogNet ensemble', 0, 0, 'testing', boot=True).HSS_mean:.2f} "
    f"at 0 h, {r7pi('input time t', 24, 'testing'):.2f} of {r7re('FogNet ensemble', 24, 0, 'testing', boot=True).HSS_mean:.2f} at 24 h). "
    f"The inputs at t - 12 h do not matter at 0 h ({r7pi('input time t-12 h', 0, 'validation'):+.3f} validation, "
    f"{r7pi('input time t-12 h', 0, 'testing'):+.3f} test) but become important from 6 h on "
    f"(test {r7pi('input time t-12 h', 6, 'testing'):.2f}, {r7pi('input time t-12 h', 12, 'testing'):.2f}, "
    f"{r7pi('input time t-12 h', 24, 'testing'):.2f}; positive in every seed and on both splits), second only to time t at "
    "12 and 24 h; at 6 h the inputs at t - 6 h matter about as much. For forecasting, the models use how "
    "the state has evolved over the last 12 h.",
    "An earlier reading, that t - 12 h matters at 12 h because it is the same time of day as the target, does not explain why "
    "it matters as much at 6 h (18 h before the target); the tendency over the input window is the simpler explanation. A "
    "diurnal-cycle contribution at 12 h is not excluded.",
    "<b>Near-surface temperature and moisture drive the diagnosis.</b> At 0 h the thermodynamic profile (G3) and the "
    f"moisture group (G4) give the largest group drops (test {r7pi('G3 thermodynamic profile', 0, 'testing'):.2f} and "
    f"{r7pi('G4 moisture / microphysics', 0, 'testing'):.2f}). The models use one or the other: seed 1 relies on G4 "
    f"({r7pi('G4 moisture / microphysics', 0, 'testing', 'seed_1'):.2f}) and ignores G3, seeds 2 and 3 rely on G3 "
    f"({r7pi('G3 thermodynamic profile', 0, 'testing', 'seed_2'):.2f}, {r7pi('G3 thermodynamic profile', 0, 'testing', 'seed_3'):.2f}) "
    "and hardly use G4 (Table 13.16). Both groups describe saturation at 2 m (G3: t2m, d2m, RH 2 m; G4: T - Td 2 m, q 2 m, "
    "T_LCL), so they are interchangeable. The split persists at 6 and 12 h (seed 1 G4, seeds 2 and 3 mainly G3), so the "
    "seeds differ in which of the two groups they read, not in the information they use. That the present saturation state "
    "carries the diagnosis matches the dew-point rule's skill at 0 h.",
    "<b>Wind is the one group every model uses.</b> Shuffling G1 lowers HSS in all three seeds on both splits at 0, 6 and "
    f"12 h (seed drops {min(r7pi('G1 wind', L, sp, m) for L in [0, 6, 12] for sp in ['validation', 'testing'] for m in ['seed_1', 'seed_2', 'seed_3']):.2f}"
    f"-{max(r7pi('G1 wind', L, sp, m) for L in [0, 6, 12] for sp in ['validation', 'testing'] for m in ['seed_1', 'seed_2', 'seed_3']):.2f}), "
    f"largest at 6-12 h (ensemble {r7pi('G1 wind', 6, 'testing'):.2f} and {r7pi('G1 wind', 12, 'testing'):.2f} on test, "
    f"{r7pi('G1 wind', 6, 'validation'):.2f} and {r7pi('G1 wind', 12, 'validation'):.2f} on validation), consistent with wind controlling the advection of "
    "moist air and the turbulent mixing that prevents or lifts fog. At 24 h its drop is small "
    f"({r7pi('G1 wind', 24, 'testing'):+.3f} test).",
    f"<b>Sea surface (G5)</b> matters at 6 h for seeds 2 and 3 (test {r7pi('G5 sea surface', 6, 'testing', 'seed_2'):.2f}, "
    f"{r7pi('G5 sea surface', 6, 'testing', 'seed_3'):.2f}) but not seed 1 ({r7pi('G5 sea surface', 6, 'testing', 'seed_1'):+.3f}); the "
    f"ensemble's 24 h test drop ({r7pi('G5 sea surface', 24, 'testing'):.3f}) comes mostly from seed 3. Advection over a cool sea is a "
    "plausible mechanism, but the evidence is model-dependent and is not claimed.",
    f"<b>G2 (specific humidity on four levels)</b> is never important (at most {max(r7pi('G2 humidity (levels)', L, sp) for L in LEADS for sp in ['validation', 'testing']):.3f}); "
    "its information is contained in the relative humidity profile of G3.",
    "<b>At 24 h</b> no group except the input time stands out consistently, in line with skill that does not exceed persistence.",
    "<b>Caveats.</b> Shuffling a group removes only the information no other group carries, so overlapping groups (G3/G4, "
    "G2/G3) each appear less important than they are together; a group's drop is a lower bound on its value. Shuffling one "
    "input time breaks the consistency between times, which can exaggerate the drop. The 0 h ensemble drops for G3 and G4 "
    "average three models that use the groups very differently. The robust statements are those that hold in every seed: "
    "wind at 0-12 h, the inputs at t at every lead and at t - 12 h from 6 h on.",
])
story.append(CondPageBreak(5 * cm))
story.append(P("Uncertainty", H3))
story += bullets([
    "The test year has 96 fog cases (exact) or 176 (±3 h), giving bootstrap intervals of about ±0.06-0.08 on HSS; the two "
    "validation years have narrower intervals. Seed spread (sd 0.01-0.05) is smaller than this sampling uncertainty.",
    "Differences between methods are better resolved than the scores themselves because the intervals are paired.",
    "A single test year limits the strength of conclusions; leave-one-year-out evaluation would use all twelve years for "
    "testing at the cost of more training runs.",
])
story.append(CondPageBreak(9 * cm))
paper_notes([
    "With ERA5 inputs at and before the input time, FogNet diagnoses fog at Cork and Knock with HSS about 0.40 (test 2022) and "
    "forecasts it with HSS 0.33, 0.21 and 0.15 at 6, 12 and 24 h (exact-time labels, mean of 3 seeds).",
    "FogNet significantly outperforms persistence and a logistic regression on the station's own predictors at 12 h (both label "
    "definitions, validation and test), and at 6 h in validation (except over logistic regression with exact-time labels); it ties logistic regression at 0 h and both references at 24 h.",
    "Persistence collapses at 12 h and recovers at 24 h: the diurnal cycle must be accounted for when claiming skill at 24 h.",
    "A ±3 h fog-window label doubles the fog cases and raises skill at 6-12 h; per-station thresholds make no material "
    "difference for Cork and Knock.",
    "Report bootstrap intervals (day blocks, paired differences); with one test year, intervals are about ±0.07 HSS.",
    "An ensemble of the three seed models (probabilities averaged, threshold from training data) raises HSS by up to about "
    "0.05 and makes the 6-12 h advantage over logistic regression significant on test with both label definitions "
    "(e.g. 6 h, exact labels: 0.369 vs 0.249).",
    "A dew-point-depression rule at the station (fog if T - Td <= 0.6 K and wind < 15 kt, threshold from training data) "
    "matches FogNet for diagnosis (test HSS 0.37 vs 0.40) but its skill vanishes within 6-12 h (0.13, 0.06), where the FogNet "
    "ensemble retains 0.37 and 0.22: spatial context supplies the predictability the local state lacks.",
    "Caveat: references must use only information available at the input time; a windowed label at the input time is not.",
    "Permutation importance (groups shuffled within station, no retraining): at 0 h the models rely on the present "
    "near-surface temperature and moisture (G3 or G4, interchangeable between seeds); at 6-24 h the inputs 12 h before the "
    "input time become the second most important input; wind is the only group used by every model at 0-12 h. Report "
    "seed-consistent findings only, since overlapping groups make single-group drops lower bounds.",
])

chapter("Run 8 - training variants: epoch selection by validation HSS and class weights "
        "(Run_20261026_142000_hss, Run_20261028_002302_hss_cw)")
story.append(status_box("valid", "<b>Status: valid.</b> Same data, samples, seeds and evaluation as Run 7; only the training "
                                 "procedure differs. <b>Run 8a</b> keeps the epoch with the highest validation HSS; <b>Run 8b</b> "
                                 "does the same with a class-weighted loss. Both are compared with Run 7 by paired bootstrap."))
story.append(P("Motivation", H2))
story += bullets([
    "Run 6 showed that validation cross-entropy and validation HSS disagree, so the paper's rule of keeping the epoch with the "
    "lowest validation loss may not keep the model that forecasts fog best.",
    "Fog is about 6% of the training samples, so the unweighted loss is dominated by non-fog. An inverse-frequency weighted loss "
    "is a common remedy for rare events.",
    "These two changes define a 'reanalysis-adapted' FogNet: if they help, the variant would replace the paper-faithful model "
    "in the IGARSS paper; if not, the paper-faithful model with the seed ensemble stays.",
])
story.append(P("What is new in this run", H2))
story += bullets([
    "<b>Epoch selection by validation HSS</b> (train.py --select_by val_hss). After every epoch the validation predictions are "
    "scored with the highest HSS over all thresholds (the same 0-0.999 scan as the threshold rule). The epoch with the highest "
    "value is kept, and early stopping (patience 5) uses the same criterion. This threshold serves only to rank epochs; the "
    "reported threshold is still chosen on training data after training. The learning-rate schedule still follows validation "
    "loss, as in the paper. Validation HSS is now logged for every epoch (training_history.csv).",
    "<b>Class-weighted loss</b> (--class_weights): cross-entropy with class weights proportional to the inverse class frequency "
    "in the training samples (fog 1.87, non-fog 0.13 at 24 h), normalised to sum to 2.",
    "<b>compare_runs.py</b>: paired comparison of two sweeps on identical samples and common seeds, for single models (mean of "
    "seeds) and ensembles, with day-block bootstrap intervals of the difference (Section 4.6).",
])
story.append(P("Configuration", H2))
story += bullets([
    "Exactly as Run 7: Cork and Knock, 2011-2022 with the same splits, lead times 0/6/12/24 h, exact-time and ±3 h labels, paper "
    "hyperparameters, seeds 1-3 (24 models per run).",
    "Run 8a (Run_20261026_142000_hss): --select_by val_hss. 26 October 14:20 to 28 October 00:23 UTC (34.1 h).",
    "Run 8b (Run_20261028_002302_hss_cw): --select_by val_hss --class_weights. 28 October 00:23 to 29 October 10:10 UTC (33.8 h).",
    "Code: git commit 8ee2a5b; launched together, comparison with Run 7 computed at the end of each run.",
    "Before the runs, an OpenShift update had installed a different cuDNN in the system library folders, which broke "
    "convolutions under the old library-path setting; the path is now cleared (Appendix B). A 2-epoch test confirmed the fix.",
])
rows = [["Split", "Exact: samples (fog)", "±3 h: samples (fog)"]]
for split, lab in [("training", "Training"), ("validation", "Validation"), ("testing", "Test")]:
    cells = []
    for w in WINDOWS:
        q8 = pd.read_csv(os.path.join(R8["hss"], f"lead_24h_w{w}", "seed_summary_stations.csv"))
        q7 = pd.read_csv(os.path.join(R7, f"lead_24h_w{w}", "seed_summary_stations.csv"))
        sel = lambda q: q[(q.split == split) & (q.station == "all") & (q.thresholds == "global")].iloc[0]
        assert (sel(q8).samples_mean, sel(q8).fog_mean) == (sel(q7).samples_mean, sel(q7).fog_mean)
        cells.append(f"{int(sel(q8).samples_mean):,} ({int(sel(q8).fog_mean):,})")
    rows.append([lab] + cells)
story.append(table(rows, [2.4 * cm] + [(W - 2.4 * cm) / 2] * 2))
story.append(P("Table 14.1. Samples at 24 h lead, identical to Run 7 (checked when building this log).", CAP))

story.append(P("Results - variants against the benchmark", H2))
for split, tno, lab in [("testing", 2, "test year 2022"), ("validation", 3, "validation years 2018 and 2020")]:
    rows = [["Lead", "Labels", "8a ensemble", "8a single models", "8b ensemble", "8b single models"]]
    for L in LEADS:
        for w in WINDOWS:
            rows.append([f"{L} h" if w == 0 else "", "exact" if w == 0 else "±3 h",
                         r8diff("hss", L, w, split), r8diff("hss", L, w, split, "mean of seeds"),
                         r8diff("hss_cw", L, w, split), r8diff("hss_cw", L, w, split, "mean of seeds")])
    story.append(table(rows, [1.2 * cm, 1.4 * cm] + [(W - 2.6 * cm) / 4] * 4))
    story.append(P(f"Table 14.{tno}. HSS difference variant minus Run 7, {lab}, single threshold, with 95% paired day-block "
                   "interval; bold: interval excludes zero." + (" The variants chose their epochs on these years, so their "
                   "validation scores are optimistic (see Interpretation)." if split == "validation" else ""), CAP))
story.append(figure(os.path.join(FIG, "r8_differences.png"), "Figure 14.1. The differences of Tables 14.2 and 14.3.", max_h=8.5 * cm))

story.append(CondPageBreak(7 * cm))
story.append(P("Results - pooled skill of the three training procedures", H2))
rows = [["Lead", "Labels", "Run 7 single", "Run 7 ens.", "8a single", "8a ens.", "8b single", "8b ens."]]
for L in LEADS:
    for w in WINDOWS:
        cells = [r7fn(L, w, "testing"), f3(r7ens(L, w, "testing"))]
        for k in R8:
            r = r8row(k, "FogNet", L, w, "testing")
            cells += [pm(r.HSS_mean, r.HSS_std), f3(r8row(k, "FogNet ensemble", L, w, "testing", boot=True).HSS_mean)]
        rows.append([f"{L} h" if w == 0 else "", "exact" if w == 0 else "±3 h"] + cells)
story.append(table(rows, [1.1 * cm, 1.2 * cm] + [(W - 2.3 * cm) / 6] * 6))
story.append(P("Table 14.4. Pooled test HSS (single threshold): single models (mean ± sd of 3 seeds) and ensembles.", CAP))
rows = [["Lead", "Labels", "8a ens. − log. regr.", "8a ens. − persistence", "8b ens. − log. regr.", "8b ens. − persistence"]]
for L in LEADS:
    for w in WINDOWS:
        rows.append([f"{L} h" if w == 0 else "", "exact" if w == 0 else "±3 h",
                     r8ensdiff("hss", "Logistic regression", L, w), r8ensdiff("hss", "Persistence", L, w),
                     r8ensdiff("hss_cw", "Logistic regression", L, w), r8ensdiff("hss_cw", "Persistence", L, w)])
story.append(table(rows, [1.2 * cm, 1.4 * cm] + [(W - 2.6 * cm) / 4] * 4))
story.append(P("Table 14.5. Variant ensembles against the references on the test year (compare Table 13.9-13.10 for Run 7).", CAP))

story.append(CondPageBreak(7 * cm))
story.append(P("Results - training behaviour", H2))
rows = [["Run", "Kept epoch: median (range)", "Epochs trained (total)", "Same epoch as lowest val. loss", "Thresholds"]]
r7_e = r7_runs.best_epoch
rows.append(["Run 7 (val. loss)", f"{np.median(r7_e):g} ({r7_e.min()}-{r7_e.max()})", str(int(r7_runs.epochs.sum())), "by construction",
             f"{r7_runs.threshold.min():.2f}-{r7_runs.threshold.max():.2f}"])
for k, lab in [("hss", "Run 8a"), ("hss_cw", "Run 8b")]:
    e = r8_runs[k].best_epoch
    rows.append([lab, f"{np.median(e):g} ({e.min()}-{e.max()})", str(int(r8_runs[k].epochs.sum())),
                 f"{(r8_gap[k] == 0).sum()} of {len(r8_gap[k])} (within 2: {(r8_gap[k] <= 2).sum()})",
                 f"{r8_runs[k].threshold.min():.2f}-{r8_runs[k].threshold.max():.2f}"])
story.append(table(rows, [2.6 * cm, 3.4 * cm, 2.8 * cm, 4.4 * cm, W - 13.2 * cm]))
story.append(P("Table 14.6. Epochs kept by each rule over the 24 models of each run. For Runs 8a and 8b the epoch with the lowest "
               "validation loss is found in the same training history (for 8b this is the weighted loss).", CAP))
story.append(figure(os.path.join(FIG, "r8_val_hss_curves.png"), "Figure 14.2. Validation loss (grey; dotted line: its minimum) "
                    "and validation HSS (blue; star: epoch kept) per epoch, Run 8a, 12 h, exact-time labels.", max_h=5.5 * cm))

story.append(P("Interpretation", H2))
story.append(P("No reliable improvement on the test year", H3))
story += bullets([
    f"Of the {R8_SIG['hss']['testing'][2]} test comparisons of Run 8a with Run 7 (4 leads × 2 label sets × single models and "
    f"ensemble), {R8_SIG['hss']['testing'][0]} has an interval above zero and {R8_SIG['hss']['testing'][1]} below zero (0 h single "
    "models: +0.023 with ±3 h labels, -0.040 with exact-time labels). For Run 8b, "
    f"{R8_SIG['hss_cw']['testing'][0]} of {R8_SIG['hss_cw']['testing'][2]} is above zero (24 h ensemble, ±3 h labels, +0.034 "
    "[+0.00, +0.07]) and none below. With 16 comparisons at the 5% level, one or two such results are expected by chance alone.",
    "The differences scatter around zero with both signs (Run 8a: -0.040 to +0.031; Run 8b: -0.025 to +0.034) and are small "
    "compared with the test intervals of the scores themselves (about ±0.07).",
])
story.append(P("Optimistic validation scores", H3))
story += bullets([
    f"On the validation years the variants look better ({R8_SIG['hss']['validation'][0]} of 16 intervals above zero for 8a, "
    f"{R8_SIG['hss_cw']['validation'][0]} of 16 for 8b, e.g. 8b at 12 h, exact labels: +0.046 for single models). But these years "
    "were used to choose the epoch by maximising exactly this score, so the gain is partly <b>selection bias</b>; it does not "
    "carry over to the test year. Run 7 also used validation data, but for a different quantity (the loss), so its validation "
    "HSS is less biased. Comparisons of model-selection rules must be judged on data not used for selection.",
])
story.append(P("Why the selection rule changed little", H3))
story += bullets([
    f"Validation HSS and validation loss pick the same epoch in {(r8_gap['hss'] == 0).sum()} of 24 models of Run 8a and within two "
    f"epochs in {(r8_gap['hss'] <= 2).sum()} (Table 14.6); the median epoch kept moves from {np.median(r7_e):g} (Run 7) to "
    f"{np.median(r8_runs['hss'].best_epoch):g} and {np.median(r8_runs['hss_cw'].best_epoch):g}. Validation HSS is noisy from epoch "
    "to epoch (Figure 14.2), but its maximum lies near the loss minimum, so the models kept are similar.",
    "This differs from Run 6, where the loss minimum came after 1-2 epochs; with Cork and Knock only, the loss and the HSS improve "
    "together for several epochs, which leaves little room for a different criterion.",
])
story.append(P("Class weights", H3))
story += bullets([
    f"Class weights raise the predicted fog probabilities, so the training thresholds drop from {r7_runs.threshold.min():.2f}-"
    f"{r7_runs.threshold.max():.2f} (Run 7) to {r8_runs['hss_cw'].threshold.min():.2f}-{r8_runs['hss_cw'].threshold.max():.2f}, "
    "while the HSS hardly changes. This supports the paper's approach: with an HSS-optimal threshold the imbalance is already "
    "handled at the decision stage, and reweighting the loss mainly rescales the probabilities.",
])
story.append(P("Robustness of the main result", H3))
story += bullets([
    "All three training procedures give the same picture against the references (Table 14.5 and Chapter 13): the ensembles beat "
    "logistic regression at 12 h with both label definitions and at 6 h with ±3 h labels, beat persistence at 12 h, tie logistic "
    "regression at 0 h, and tie persistence at 24 h. The conclusions of Run 7 do not depend on how training is tuned.",
    "<b>Decision:</b> the paper-faithful FogNet with the seed ensemble remains the model for the IGARSS paper; the variants are "
    "reported in one sentence as a robustness check.",
])
story.append(CondPageBreak(7 * cm))
paper_notes([
    "Selecting the epoch by validation HSS instead of validation cross-entropy, with or without a class-weighted loss, does not "
    "change test skill significantly (paired bootstrap, 4 leads × 2 label definitions, 3 seeds).",
    "Class weighting shifts the predicted probabilities (training thresholds 0.65-0.91 to 0.14-0.49) without changing HSS, "
    "since the HSS-optimal threshold already accounts for the rarity of fog.",
    "The 6-12 h advantage of FogNet over the references is robust to the training procedure.",
    "Caveat: validation scores of a model chosen by validation HSS are optimistic; compare selection rules on independent data.",
])

chapter("Run 9 - no early stopping (Run_20261030_185302_last)")
story.append(status_box("valid", "<b>Status: valid.</b> Same data, samples, seeds and evaluation as Run 7, exact-time labels "
                                 "only; every model is trained for all 50 epochs and the final model is kept. Compared with "
                                 "Run 7 by paired bootstrap."))
story.append(P("Motivation", H2))
story += bullets([
    "Run 8 changed which epoch is kept but not how long the model trains. Early stopping with patience 5 could end training "
    "before the model has finished learning; this run tests that directly by removing early stopping.",
    "Keeping the final epoch also means that no model is chosen on the validation years, so validation becomes a second, nearly "
    "independent check alongside the test year (unlike Run 8).",
])
story.append(P("What is new in this run", H2))
story += bullets([
    "<b>No early stopping</b> (train.py --select_by last): all 50 epochs are trained and the model after epoch 50 is evaluated. "
    "The loss is unweighted, as in the paper. The learning rate is still reduced 10-fold after 4 epochs without improvement in "
    "validation loss (paper's dynamic learning rate), which is the only remaining use of the validation years in training.",
    "The run script accepts the label windows at launch (FOG_WINDOWS=0 here) and tags the run folder _last.",
])
story.append(P("Configuration", H2))
story += bullets([
    "Cork and Knock, 2011-2022 with the splits of Run 7, lead times 0/6/12/24 h, exact-time labels, paper hyperparameters, "
    "seeds 1-3: 12 models.",
    "Code: git commit bc77f3d. 30 October 18:53 to 2 November 05:11 UTC (58.3 h; about 4.9 h per model against about 1.4 h "
    "with early stopping).",
])
rows = [["Split", "Samples (fog), 24 h"]]
for split, lab in [("training", "Training"), ("validation", "Validation"), ("testing", "Test")]:
    q9 = pd.read_csv(os.path.join(R9, "lead_24h_w0", "seed_summary_stations.csv"))
    q7 = pd.read_csv(os.path.join(R7, "lead_24h_w0", "seed_summary_stations.csv"))
    sel = lambda q: q[(q.split == split) & (q.station == "all") & (q.thresholds == "global")].iloc[0]
    assert (sel(q9).samples_mean, sel(q9).fog_mean) == (sel(q7).samples_mean, sel(q7).fog_mean)
    rows.append([lab, f"{int(sel(q9).samples_mean):,} ({int(sel(q9).fog_mean):,})"])
story.append(table(rows, [3.0 * cm, 5.0 * cm]))
story.append(P("Table 15.1. Samples at 24 h lead, identical to Run 7 (checked when building this log).", CAP))

story.append(P("Results - against the benchmark", H2))
rows = [["Quantity", "Split", "0 h", "6 h", "12 h", "24 h"]]
for q, qlab in [("mean of seeds", "Single models"), ("ensemble", "Ensemble")]:
    for split, slab in [("validation", "Validation"), ("testing", "Test")]:
        rows.append([qlab if split == "validation" else "", slab] + [r9diff(L, split, q)[0] for L in LEADS])
story.append(table(rows, [2.4 * cm, 1.8 * cm] + [(W - 4.2 * cm) / 4] * 4))
story.append(P("Table 15.2. HSS difference Run 9 minus Run 7 (exact-time labels, single threshold) with 95% paired day-block "
               "interval; bold: interval excludes zero. Validation years were not used to choose any model in Run 9.", CAP))
rows = [["Lead", "Run 7 train", "Run 9 train", "Run 7 val", "Run 9 val", "Run 7 test", "Run 9 test", "Run 7 ens. test",
         "Run 9 ens. test"]]
for L in LEADS:
    cells = []
    for split in ("training", "validation", "testing"):
        for rd in (R7, R9):
            cells.append(pm(*seed_split_hss(rd, L, split)))
    cells += [f3(r7ens(L, 0, "testing")), f3(r9row("FogNet ensemble", L, "testing", boot=True).HSS_mean)]
    rows.append([f"{L} h"] + cells)
story.append(table(rows, [1.0 * cm] + [(W - 1.0 * cm - 3.6 * cm) / 6] * 6 + [1.8 * cm] * 2))
story.append(P("Table 15.3. Pooled HSS of single models (mean ± sd of 3 seeds) on all splits, and the ensembles on the test year.", CAP))
story.append(figure(os.path.join(FIG, "r9_splits.png"), "Figure 15.1. Single-model HSS on the three splits for Run 7 and Run 9 "
                    "(error bars: sd over seeds).", max_h=5.5 * cm))
rows = [["Lead", "Ens. − log. regr. (val)", "Ens. − log. regr. (test)", "Ens. − persistence (val)", "Ens. − persistence (test)"]]
for L in LEADS:
    rows.append([f"{L} h", r9ensdiff("Logistic regression", L, "validation"), r9ensdiff("Logistic regression", L, "testing"),
                 r9ensdiff("Persistence", L, "validation"), r9ensdiff("Persistence", L, "testing")])
story.append(table(rows, [1.2 * cm] + [(W - 1.2 * cm) / 4] * 4))
story.append(P("Table 15.4. Run 9 ensemble against the references (single threshold).", CAP))

story.append(CondPageBreak(7 * cm))
story.append(P("Results - training dynamics", H2))
story.append(figure(os.path.join(FIG, "r9_curves.png"), "Figure 15.2. Validation loss per epoch at 12 h (exact-time labels) for "
                    "Run 9 (blue; star: lowest value) and Run 7 (orange dashed; dotted line: epoch where Run 7 stopped), with the "
                    "learning rate of Run 9 (grey, right axis).", max_h=5.5 * cm))
rows = [["Lead", "Seed", "Run 7 stopped after", "Run 9 lowest val. loss at", "First learning-rate cut (Run 9)",
         "Run 7 epochs at reduced learning rate"]]
for _, r in r9_hist.iterrows():
    rows.append([f"{r.lead} h" if r.seed == 1 else "", str(r.seed), str(r.r7_stop), str(r.r9_min), str(r.first_drop), str(r.r7_reduced)])
story.append(KeepTogether([
    table(rows, [1.2 * cm, 1.1 * cm] + [(W - 2.3 * cm) / 4] * 4),
    P("Table 15.5. Epochs per model. The training curves of Run 7 and Run 9 are not identical even with the same seed "
      f"(validation loss differs by up to {r9_hist.same_start.max():.2f} over the epochs both ran), because some GPU "
      "operations (3D max-pooling and bicubic upsampling gradients) are not deterministic.", CAP)]))

story.append(P("Interpretation", H2))
story.append(P("The paper's learning-rate schedule never acted in Run 7", H3))
story += bullets([
    f"In all {R7_N_MODELS} models of Run 7 the number of epochs trained at a reduced learning rate is "
    f"{', '.join(str(x) for x in R7_ALL_REDUCED)}. The scheduler cuts the learning rate at the fifth epoch without improvement "
    "(patience 4), and early stopping ends training at the fifth epoch without improvement (patience 5), so training stops in "
    "the very epoch in which the cut would take effect. The 'dynamic learning rate' of the paper was therefore inactive in Runs "
    "5, 6 and 7 (no model of these runs has an epoch at a reduced learning rate). In Run 8, where early stopping followed "
    "validation HSS but the scheduler followed validation loss, the cut acted in 8 of the 24 models of each run.",
    f"Without early stopping, the lowest validation loss is reached after the epoch at which Run 7 stopped in {R9_LATER_MIN} of "
    f"{len(r9_hist)} models, usually after one or more learning-rate cuts (Table 15.5, Figure 15.2). Training at the reduced "
    "learning rate fine-tunes the model further.",
    "The paper does not state the scheduler's patience; the value 4 was our choice. This interaction is a property of our "
    "implementation, not necessarily of the paper's.",
])
story.append(P("Small, consistent gain for single models", H3))
story += bullets([
    "All eight single-model differences (4 leads × validation and test) are positive. On validation they reach +0.049 at 12 h and "
    "+0.025 at 24 h with intervals excluding zero; on the test year they range from +0.007 to +0.037 with every interval "
    "including zero (Table 15.2).",
    "Training HSS rises much more than validation and test HSS (e.g. 12 h: 0.27 to 0.38 in training, 0.25 to 0.30 in "
    "validation, 0.21 to 0.23 in test), so the extra training partly fits the training years, but what generalises still "
    "improves: early stopping underfitted rather than protected against overfitting. Test seed spread at 12 h falls from 0.051 "
    "to 0.018.",
])
story.append(P("Little gain for the ensemble", H3))
story += bullets([
    "For the seed ensemble the differences are mixed and small (test: +0.043, +0.029, +0.005, -0.002 at 0, 6, 12, 24 h; only "
    "6 h on validation excludes zero). Averaging three models already removes much of the variance that longer training reduces, "
    "so the two improvements largely overlap.",
])
story.append(P("Robustness of the main result", H3))
story += bullets([
    "The Run 9 ensemble beats logistic regression at 6 and 12 h and persistence at 12 h on the test year, and ties both at 0 h "
    "and 24 h (Table 15.4), as in Runs 7 and 8.",
])
story.append(CondPageBreak(4 * cm))
story.append(P("Cost and decision", H3))
story += bullets([
    "Training to 50 epochs costs about 3.4 times the training time of Run 7 (4.9 h against about 1.4 h per model).",
    "With one test year the gain cannot be confirmed. The paper-faithful Run 7 with the seed ensemble remains the IGARSS headline; "
    "Run 9 is reported as a robustness check. A confirmation with the ±3 h labels, or an early-stopping patience larger than the "
    "scheduler's (so that the reduced learning rate can act at lower cost), would decide whether to adopt it.",
])
story.append(CondPageBreak(7 * cm))
paper_notes([
    "With early-stopping patience 5 and learning-rate-scheduler patience 4, training stopped before any epoch ran at the reduced "
    "learning rate (24 of 24 models); the scheduler patience must be smaller than the early-stopping patience minus one for the "
    "dynamic learning rate to act.",
    "Training all 50 epochs improves single models consistently (validation +0.01 to +0.05; test +0.01 to +0.04, not significant "
    "with one test year) but adds little to a three-seed ensemble.",
    "The 6-12 h advantage over the references holds without early stopping, as for all other training procedures.",
    "Caveat: identical seeds do not reproduce identical training on GPU (non-deterministic pooling and upsampling gradients); "
    "compare runs by paired bootstrap on several seeds, not by single models.",
])

chapter("Run 10 - no early stopping with ±3 h labels (Run_20261105_124700_last)")
story.append(status_box("valid", "<b>Status: valid.</b> Repeat of Run 9 (50 epochs, final model, unweighted loss) with the "
                                 "±3 h fog labels; same data, samples, seeds and evaluation as Run 7. Compared with Run 7 by "
                                 "paired bootstrap."))
story.append(P("Motivation", H2))
story += bullets([
    "Run 9 found a small, consistent gain of single models from training all 50 epochs, but no significant gain on the test "
    "year and little gain for the ensemble. Before adopting longer training as the reanalysis-adapted FogNet, the effect "
    "should replicate on a second, independent set of targets.",
    "The ±3 h labels are such a set: the inputs are identical, but the targets, the fog cases (about twice as many) and part of "
    "the samples differ. Run 7 already holds the matching benchmark.",
])
story.append(P("Configuration", H2))
story += bullets([
    "As Run 9 (--select_by last, 50 epochs, unweighted loss, paper hyperparameters, seeds 1-3, lead times 0/6/12/24 h) with "
    "FOG_WINDOWS=3: 12 models. No code change was needed.",
    "Code: git commit 8efe0e1. 5 November 12:47 to 8 November 02:10 UTC (61.4 h).",
])
rows = [["Split", "Samples (fog), 24 h, ±3 h labels"]]
for split, lab in [("training", "Training"), ("validation", "Validation"), ("testing", "Test")]:
    q10 = pd.read_csv(os.path.join(R10, "lead_24h_w3", "seed_summary_stations.csv"))
    q7 = pd.read_csv(os.path.join(R7, "lead_24h_w3", "seed_summary_stations.csv"))
    sel = lambda q: q[(q.split == split) & (q.station == "all") & (q.thresholds == "global")].iloc[0]
    assert (sel(q10).samples_mean, sel(q10).fog_mean) == (sel(q7).samples_mean, sel(q7).fog_mean)
    rows.append([lab, f"{int(sel(q10).samples_mean):,} ({int(sel(q10).fog_mean):,})"])
story.append(table(rows, [3.0 * cm, 6.0 * cm]))
story.append(P("Table 16.1. Samples at 24 h lead, identical to the ±3 h samples of Run 7 (checked when building this log).", CAP))

story.append(P("Results - against the benchmark", H2))
rows = [["Quantity", "Split", "0 h", "6 h", "12 h", "24 h"]]
for q, qlab in [("mean of seeds", "Single models"), ("ensemble", "Ensemble")]:
    for split, slab in [("validation", "Validation"), ("testing", "Test")]:
        rows.append([qlab if split == "validation" else "", slab] + [noes_diff(3, L, split, q) for L in LEADS])
story.append(table(rows, [2.4 * cm, 1.8 * cm] + [(W - 4.2 * cm) / 4] * 4))
story.append(P("Table 16.2. HSS difference Run 10 minus Run 7 (±3 h labels, single threshold) with 95% paired day-block "
               "interval; bold: interval excludes zero.", CAP))
rows = [["Quantity", "Labels", "Differences ≥ 0", "Range of differences", "Intervals excluding zero"]]
for q, qlab in [("mean of seeds", "Single models"), ("ensemble", "Ensemble")]:
    for w, wlab in [(0, "exact (Run 9)"), (3, "±3 h (Run 10)")]:
        n_pos, n, lo, hi = NOES_SIGNS[(w, q)]
        c = NOES[w][1]; c = c[(c.thresholds == "global") & (c.window == f"w{w}") & (c.quantity == q)]
        sig = int(((c.ci_low > 0) | (c.ci_high < 0)).sum())
        rows.append([qlab if w == 0 else "", wlab, f"{n_pos} of {n}", f"{lo:+.3f} to {hi:+.3f}", f"{sig} of {n}"])
story.append(table(rows, [2.6 * cm, 2.6 * cm, 2.8 * cm, 3.6 * cm, W - 11.6 * cm]))
story.append(P("Table 16.3. The two no-early-stopping runs side by side: 8 differences each (4 leads × validation and test).", CAP))
story.append(figure(os.path.join(FIG, "r10_differences.png"), "Figure 16.1. No early stopping minus Run 7 for both label "
                    "definitions (Run 9: exact-time labels; Run 10: ±3 h labels).", max_h=7.5 * cm))

story.append(CondPageBreak(8 * cm))
rows = [["Lead", "Run 7 train", "Run 10 train", "Run 7 val", "Run 10 val", "Run 7 test", "Run 10 test", "Run 7 ens. test",
         "Run 10 ens. test"]]
for L in LEADS:
    cells = []
    for split in ("training", "validation", "testing"):
        for rd in (R7, R10):
            cells.append(pm(*seed_split_hss_w(rd, L, 3, split)))
    cells += [f3(r7ens(L, 3, "testing")), f3(r10row("FogNet ensemble", L, "testing", boot=True).HSS_mean)]
    rows.append([f"{L} h"] + cells)
story.append(table(rows, [1.0 * cm] + [(W - 1.0 * cm - 3.6 * cm) / 6] * 6 + [1.8 * cm] * 2))
story.append(P("Table 16.4. Pooled HSS of single models (mean ± sd of 3 seeds) on all splits, and the ensembles on the test year "
               "(±3 h labels).", CAP))
story.append(figure(os.path.join(FIG, "r10_splits.png"), "Figure 16.2. Single-model HSS on the three splits for Run 7 and Run 10 "
                    "(±3 h labels; error bars: sd over seeds).", max_h=5.5 * cm))
rows = [["Lead", "Ens. − log. regr. (val)", "Ens. − log. regr. (test)", "Ens. − persistence (val)", "Ens. − persistence (test)"]]
for L in LEADS:
    rows.append([f"{L} h", r10ensdiff("Logistic regression", L, "validation"), r10ensdiff("Logistic regression", L, "testing"),
                 r10ensdiff("Persistence", L, "validation"), r10ensdiff("Persistence", L, "testing")])
story.append(table(rows, [1.2 * cm] + [(W - 1.2 * cm) / 4] * 4))
story.append(P("Table 16.5. Run 10 ensemble against the references (±3 h labels, single threshold).", CAP))

story.append(P("Interpretation", H2))
story.append(P("The single-model gain replicates, smaller", H3))
story += bullets([
    f"All {NOES_SIGNS[(3, 'mean of seeds')][1]} single-model differences are zero or positive, as in Run 9 "
    f"({NOES_SIGNS[(0, 'mean of seeds')][0]} of {NOES_SIGNS[(0, 'mean of seeds')][1]}). With ±3 h labels the gains are smaller "
    f"(test +0.001 to +0.024) and only 6 h on validation excludes zero (+0.032). The 16 differences are not independent "
    "(validation and test of the same models, neighbouring lead times), so this is consistent evidence of a small effect rather "
    "than a formal test.",
    "As in Run 9, training HSS rises far more than validation and test HSS (12 h: 0.35 to 0.46 in training, 0.24 to 0.25 in "
    "test), and the seed spread shrinks (test sd at 12 h 0.010 to 0.003): longer training makes single models more stable and "
    "slightly better.",
])
story.append(P("No gain for the ensemble", H3))
story += bullets([
    f"Only {NOES_SIGNS[(3, 'ensemble')][0]} of {NOES_SIGNS[(3, 'ensemble')][1]} ensemble differences are positive with ±3 h "
    f"labels (range {NOES_SIGNS[(3, 'ensemble')][2]:+.3f} to {NOES_SIGNS[(3, 'ensemble')][3]:+.3f}); on test the ensemble is "
    "slightly worse at 6 and 12 h (-0.020 and -0.028, intervals including zero). Over both label definitions the ensemble "
    "differences scatter around zero: the improvement of single models is the variance reduction that averaging seeds already "
    "provides.",
])
story.append(P("Training dynamics", H3))
story += bullets([
    f"As with exact-time labels, the learning-rate cut never acted in Run 7 with ±3 h labels ({r7w3_reduced} reduced-rate epochs "
    f"over 12 models), whereas it acted in all {r10_cut} models of Run 10; the lowest validation loss came after Run 7's stopping "
    f"point in {r10_later} of 12 models.",
])
story.append(P("Robustness of the main result", H3))
story += bullets([
    "The Run 10 ensemble beats logistic regression and persistence at 12 h on the test year (+0.118 [+0.06, +0.18]; +0.166 "
    "[+0.07, +0.25]) and on validation. At 6 h both margins are positive but their test intervals just reach zero (logistic "
    "regression +0.076 [-0.00, +0.15]; persistence +0.110 [-0.01, +0.22]), whereas they excluded zero for the Run 7 ensemble; "
    "on validation they are clear. 0 h and 24 h tie, as in every run.",
])
story.append(CondPageBreak(4 * cm))
story.append(P("Decision", H3))
story += bullets([
    "Longer training is not adopted: its gain is confined to single models and vanishes in the seed ensemble, which is the "
    "forecast reported. The paper-faithful FogNet with a 3-seed ensemble (Run 7) remains the model for the IGARSS paper. "
    "An early-stopping patience larger than the scheduler's would target the same single-model effect and is not pursued.",
    "Training-procedure experiments are closed (Runs 8-10). The next lever is more training data (more years).",
])
story.append(CondPageBreak(6 * cm))
paper_notes([
    "Training to 50 epochs without early stopping improves single models slightly and consistently with both label definitions "
    "(16 of 16 differences ≥ 0; at most +0.05) but not the three-seed ensemble, whose differences scatter around zero.",
    "Recommendation for rare-event CNNs with few positives: report seed ensembles; longer training and different epoch-selection "
    "rules mainly reduce seed variance, which ensembling already removes.",
    "The 12 h advantage over logistic regression and persistence holds in every training variant and both label definitions.",
])

chapter("Run 11 - 3 h lead time with exact-time labels, with and without early stopping "
        "(Run_20261117_163345_lead3, Run_20261117_233448_last_lead3)")
story.append(status_box("valid", "<b>Status: valid.</b> Paper-faithful FogNet (early stopping on validation loss) at a new lead "
                                 "time of 3 h, exact-time labels, seeds 1-5; same inputs, splits, thresholds rule and "
                                 "evaluation as Run 7. Run 11b repeats it without early stopping (50 epochs, final model)."))
story.append(P("Motivation", H2))
story += bullets([
    "The Met Éireann supervisor asked for forecasts at +3, +6 and +12 h with labels at the exact target time (fog within "
    "±30 min), expecting the configuration to do better at short range. 6 and 12 h with exact-time labels exist (Run 7); "
    "3 h was new.",
    "3 h is not on the 6-hourly ERA5 grid: inputs stay at 00, 06, 12 and 18 UTC, and the labels are METAR reports at "
    "03, 09, 15 and 21 UTC.",
])
story.append(P("Configuration", H2))
story += bullets([
    "LEADS=3 FOG_WINDOWS=0 SEEDS=\"1 2 3 4 5\" RUN_TAG=_lead3; otherwise as Run 7 (paper hyperparameters, early stopping on "
    "validation loss with patience 5, unweighted loss, threshold maximising HSS on training data).",
    "Code changes (git commit 9b1c8e5 and the one before it): labels for lead times off the 6 h grid taken from METAR at input "
    "time + lead; labels for new lead times built from the existing input cubes without the ERA5 store; persistence uses the "
    "0 h exact-time observation at the input time, because no 3 h label falls on an input time.",
    f"17 November 16:33 to 23:34 UTC (7.0 h, 5 models). Epochs run: {', '.join(str(v) for v in r11_seeds.run)} (best "
    f"{', '.join(str(v) for v in r11_seeds.best)}); as in Run 7 the learning-rate cut never acted "
    f"({int(r11_seeds.lr_cut.sum())} reduced-rate epochs).",
    "For comparison with Run 7's 3-seed ensembles, the ensemble of seeds 1-3 was scored separately "
    "(ensemble_seeds_1-3/, same bootstrap); the 5-seed ensemble is reported alongside.",
    "Run 11b (Run_20261117_233448_last_lead3): the same with SELECT_BY=last (50 epochs, final model), launched straight "
    "after Run 11; 17 November 23:34 to 18 November 21:44 UTC (22.2 h). Compared with Run 11 by compare_runs.py on "
    "identical samples, for all five seeds and for seeds 1-3.",
])

story.append(P("A different sample set", H2))
rows = [["Label hour", "Cork test (fog)", "Knock test (fog)", "", "Label hour", "Cork test (fog)", "Knock test (fog)"]]
h0 = r11_hours[(r11_hours.lead == 0) & (r11_hours.split == "testing")]
h3 = r11_hours[(r11_hours.lead == 3) & (r11_hours.split == "testing")]
def _cell(h, st, hr):
    r = h[(h.Station == st) & (h.hr == hr)]
    return f"{int(r.n.iloc[0])} ({int(r.fog.iloc[0])})" if len(r) else "0 (0)"
for a, b in zip(["00 UTC", "06 UTC", "12 UTC", "18 UTC"], ["03 UTC", "09 UTC", "15 UTC", "21 UTC"]):
    rows.append([a, _cell(h0, "EICK", a), _cell(h0, "EIKN", a), "", b, _cell(h3, "EICK", b), _cell(h3, "EIKN", b)])
rows.append(["<b>0 h labels</b>", "", f"<b>{R11_TEST_FOG[0]} fog</b>", "", "<b>3 h labels</b>", "", f"<b>{R11_TEST_FOG[3]} fog</b>"])
story.append(table(rows, [2.0 * cm, 2.9 * cm, 2.9 * cm, 0.6 * cm, 2.0 * cm, 2.9 * cm, W - 13.3 * cm]))
story.append(P("Table 17.1. Test-year samples (fog cases) by label hour: exact-time labels at the input times (0 h, also the "
               "6 h label times) and at input + 3 h. Knock reports only during opening hours.", CAP))
story += bullets([
    f"Knock has few reports at 03 and 21 UTC ({R11_KNOCK_NIGHT} test samples, against 354 at 09 UTC), so the 3 h task loses Knock's "
    "early-morning fog peak at 06 UTC (42 of the 96 test fog cases at 0 and 6 h). The 3 h test year has "
    f"{R11_TEST_FOG[3]} fog cases, mostly Cork at night and Knock at 09 UTC.",
    "The 3 h scores therefore come from a different mix of stations and times of day than those at 0, 6 and 12 h; they are "
    "not a point on the same curve, and a lower 3 h score does not mean that skill dips at 3 h.",
])

story.append(P("Results", H2))
rows = [["Forecast", "Validation", "Test", "Validation (5 seeds)", "Test (5 seeds)"]]
fn_sd = {sp: np.std([r11_seed_hss(s_, sp) for s_ in (1, 2, 3)], ddof=1) for sp in ("validation", "testing")}
fn_sd5 = {sp: np.std([r11_seed_hss(s_, sp) for s_ in range(1, 6)], ddof=1) for sp in ("validation", "testing")}
rows.append(["FogNet (single models)"] + [pm(r11b("FogNet", sp, three=True).HSS, fn_sd[sp]) for sp in ("validation", "testing")]
            + [pm(r11b("FogNet", sp).HSS, fn_sd5[sp]) for sp in ("validation", "testing")])
for q in ["FogNet ensemble", "Logistic regression", "Dew-point rule", "Persistence"]:
    cells = []
    for three in (True, False):
        for sp in ("validation", "testing"):
            r = r11b(q, sp, three=three)
            cells.append(f"{r.HSS:.3f} [{r.ci_low:.2f}, {r.ci_high:.2f}]")
    rows.append([q] + cells)
story.append(table(rows, [3.6 * cm] + [(W - 3.6 * cm) / 4] * 4))
story.append(P("Table 17.2. Pooled HSS at 3 h (single threshold; persistence on samples with an observation at the input "
               "time) with 95% day-block intervals. Left: seeds 1-3, as in Run 7; right: all five seeds. The references do "
               "not depend on the seeds.", CAP))
rows = [["Difference", "Validation", "Test", "Validation (5 seeds)", "Test (5 seeds)"]]
for ref in ["Logistic regression", "Persistence", "Dew-point rule"]:
    rows.append([f"Ensemble − {ref.lower()}"] + [r11diff(f"FogNet ensemble - {ref}", sp, three=True) for sp in ("validation", "testing")]
                + [r11diff(f"FogNet ensemble - {ref}", sp) for sp in ("validation", "testing")])
story.append(table(rows, [3.6 * cm] + [(W - 3.6 * cm) / 4] * 4))
story.append(P("Table 17.3. Paired differences of the FogNet ensemble at 3 h; bold: interval excludes zero.", CAP))
story.append(figure(os.path.join(FIG, "r11_hss_vs_lead.png"), "Figure 17.1. HSS against lead time with the new 3 h results "
                    "(shaded, open markers; Run 11, seeds 1-3) between Run 7's 0, 6 and 12 h. The 3 h samples differ "
                    "(Table 17.1), so the lines through 3 h only guide the eye.", max_h=7.0 * cm))
rows = [["Seed", "Epochs (best)", "Threshold", "Train HSS", "Validation HSS", "Test HSS"]]
for r in r11_seeds.itertuples():
    rows.append([str(r.seed), f"{r.run} ({r.best})", f"{r.thr:.3f}"] +
                [f"{r11_seed_hss(r.seed, sp):.3f}" for sp in ("training", "validation", "testing")])
story.append(table(rows, [1.2 * cm, 2.6 * cm, 2.2 * cm] + [(W - 6.0 * cm) / 3] * 3))
story.append(P("Table 17.4. The five single models.", CAP))
rows = [["Station (test)", "Ensemble (5)", "Logistic regression", "Persistence diff.", "Dew-point rule"]]
for st, lab in [("EICK", "Cork"), ("EIKN", "Knock")]:
    rows.append([lab, f"{r11b('FogNet ensemble', 'testing', st).HSS:.3f}", r11diff("FogNet ensemble - Logistic regression", "testing", st),
                 r11diff("FogNet ensemble - Persistence", "testing", st), r11diff("FogNet ensemble - Dew-point rule", "testing", st)])
story.append(table(rows, [2.6 * cm, 2.4 * cm] + [(W - 5.0 * cm) / 3] * 3))
story.append(P("Table 17.5. Per-station test scores of the 5-seed ensemble and its differences to the references (each "
               "station scored with the pooled threshold).", CAP))

story.append(P("Interpretation", H2))
e3t, e3v = r11b("FogNet ensemble", "testing", three=True), r11b("FogNet ensemble", "validation", three=True)
pt, pv = r11b("Persistence", "testing"), r11b("Persistence", "validation")
story.append(P("Persistence is the reference to beat at 3 h", H3))
story += bullets([
    f"Fog observed at the input time is still present 3 h later in many cases (Cork at night, Knock in the morning), so "
    f"persistence scores {pt.HSS:.3f} on test and {pv.HSS:.3f} on validation, its best at any lead time (6 h: 0.217 and "
    f"0.192). The FogNet ensemble ties it ({e3t.HSS:.3f} and {e3v.HSS:.3f}; differences "
    f"{r11b('FogNet ensemble - Persistence', 'testing', three=True).HSS:+.3f} and "
    f"{r11b('FogNet ensemble - Persistence', 'validation', three=True).HSS:+.3f}, intervals of about ±0.1).",
    "FogNet does not see the 0 h observation: it reaches persistence's skill from the reanalysis alone. Giving it the "
    "observation at the input time, or combining both, is the obvious way to go beyond persistence at short range.",
])
story.append(P("FogNet beats the local references", H3))
story += bullets([
    f"The ensemble beats logistic regression at the station grid point on both splits (test "
    f"{r11diff('FogNet ensemble - Logistic regression', 'testing', three=True)}, validation "
    f"{r11diff('FogNet ensemble - Logistic regression', 'validation', three=True)}) and the dew-point rule by more "
    f"(test {r11diff('FogNet ensemble - Dew-point rule', 'testing', three=True)}). The pattern is that of 6 h: the local "
    "state at the input time loses value within a few hours, while spatial context and the 12 h history keep it.",
    f"The dew-point rule already falls from 0.370 at 0 h to {r11b('Dew-point rule', 'testing').HSS:.3f} at 3 h on test: "
    "near-saturation at the issue time says little about fog three hours later.",
])
story.append(P("Five seeds", H3))
story += bullets([
    f"Seeds 1-3 score 0.277-0.283 on test, seeds 4 and 5 0.311 and 0.358: the spread over seeds (sd "
    f"{fn_sd5['testing']:.3f}) is about a third of the bootstrap interval half-width. The 5-seed ensemble "
    f"({r11b('FogNet ensemble', 'testing').HSS:.3f} test, {r11b('FogNet ensemble', 'validation').HSS:.3f} validation) "
    f"is within 0.01 of the 3-seed one; extra seeds do not change the conclusions.",
])
story.append(P("Answer to the question asked", H3))
story += bullets([
    "With exact-time labels FogNet has skill at 3 h (test HSS about 0.30, validation 0.42), beats the single-point "
    "references and ties persistence. It does not do better than at 6 h (0.37 test), but the two scores describe different "
    "samples (Table 17.1); on comparable references FogNet's margin is larger at 6 h, where persistence has decayed.",
])
story.append(CondPageBreak(6 * cm))
story.append(P("Without early stopping (Run 11b)", H2))
rows = [["Quantity", "Validation", "Test", "Validation (seeds 1-3)", "Test (seeds 1-3)"]]
for q, qlab in [("mean of seeds", "Single models"), ("ensemble", "Ensemble")]:
    rows.append([qlab] + [r11bcmp(q, sp) for sp in ("validation", "testing")]
                + [r11bcmp(q, sp, three=True) for sp in ("validation", "testing")])
story.append(table(rows, [2.4 * cm] + [(W - 2.4 * cm) / 4] * 4))
story.append(P("Table 17.6. HSS of Run 11 (early stopping) → Run 11b (50 epochs) and the paired difference with 95% day-block "
               "interval (single threshold; left: 5 seeds, right: seeds 1-3); bold: interval excludes zero.", CAP))
rows = [["Seed", "Lowest val. loss (epoch)", "Run 11 stopped", "First LR cut", "Train HSS", "Validation HSS", "Test HSS"]]
for r, r0 in zip(r11b_seeds.itertuples(), r11_seeds.itertuples()):
    rows.append([str(r.seed), str(r.min_loss), str(r0.run), str(r.first_cut)]
                + [f"{r11_seed_hss(r.seed, sp):.3f} → {getattr(r, sp):.3f}" for sp in ("training", "validation", "testing")])
story.append(table(rows, [1.0 * cm, 2.9 * cm, 2.2 * cm, 2.0 * cm] + [(W - 8.1 * cm) / 3] * 3))
story.append(P("Table 17.7. Training dynamics of Run 11b and single-model HSS, Run 11 → Run 11b.", CAP))
rows = [["Run 11b ensemble", "Validation", "Test", "Validation (seeds 1-3)", "Test (seeds 1-3)"]]
for ref in ["Logistic regression", "Persistence", "Dew-point rule"]:
    rows.append([f"Ensemble − {ref.lower()}"] + [r11bdiff_ref(f"FogNet ensemble - {ref}", sp) for sp in ("validation", "testing")]
                + [r11bdiff_ref(f"FogNet ensemble - {ref}", sp, three=True) for sp in ("validation", "testing")])
story.append(table(rows, [3.6 * cm] + [(W - 3.6 * cm) / 4] * 4))
story.append(P("Table 17.8. Run 11b ensemble against the references at 3 h (single threshold); bold: interval excludes zero.", CAP))
story += bullets([
    f"As in Runs 9 and 10, the learning-rate cut acted in every model (first cut at epochs "
    f"{r11b_seeds.first_cut.min()}-{r11b_seeds.first_cut.max()}) and the lowest validation loss came after Run 11's stopping "
    f"point in {R11B_LATER} of 5 models. Training HSS rose from about 0.46 to 0.56; validation and test HSS of single models "
    "hardly moved.",
    f"The ensemble moves in opposite directions on the two splits: on test it gains "
    f"({r11bcmp_row('ensemble', 'testing').difference:+.3f} with 5 seeds, "
    f"{r11bcmp_row('ensemble', 'testing', True).difference:+.3f} with 3), on validation it loses "
    f"({r11bcmp_row('ensemble', 'validation').difference:+.3f} and {r11bcmp_row('ensemble', 'validation', True).difference:+.3f}). "
    "No test interval excludes zero; the 3-seed validation loss just does. This is the pattern of Runs 9-10: no reliable "
    "ensemble gain from longer training.",
    "Against the references the picture is the same, slightly weaker on validation without early stopping: the ensemble "
    "beats the dew-point rule everywhere; it ties persistence except for the 3-seed ensemble on validation, which "
    "persistence beats (-0.076 [-0.15, -0.00]); against logistic regression the margin excludes zero on test in both "
    "runs and on validation only with early stopping.",
])
story.append(P("Decision", H3))
story += bullets([
    "The paper-faithful FogNet with early stopping stays the configuration at 3 h too, as at 0-24 h (Runs 9-10). The "
    "test gain of the 50-epoch ensemble in this one run is not supported by validation and is not used.",
])
story.append(CondPageBreak(5 * cm))
paper_notes([
    "At 3 h (exact-time labels, labels at 03/09/15/21 UTC) the FogNet ensemble ties persistence (test HSS about 0.31 vs "
    "0.32) and beats logistic regression and the dew-point rule; the label times differ from the 6-hourly grid, and Knock "
    "contributes almost no night-time samples, so 3 h is not directly comparable with 0/6/12 h.",
    "If 3 h is added to Table 1 of the IGARSS draft, the caption must state the different label times and sample set.",
    "Training without early stopping does not change the 3 h conclusions (ensemble +0.03 to +0.07 on test, -0.03 to -0.05 "
    "on validation, intervals mostly including zero), consistent with Runs 9-10.",
])

chapter("FogNet combined with the observation at the issue time (Combination_obs_20261201)")
story.append(status_box("valid", "<b>Status: valid, inconclusive.</b> Post-hoc analysis of saved predictions (Runs 7 and 11); "
                                 "no retraining. Asked for by the Met Éireann supervisor after the +3/+6/+12 h summary."))
story.append(P("Motivation", H2))
story += bullets([
    "At 3 h the FogNet ensemble ties persistence (Run 11). FogNet never sees the fog observation at the issue time, which is "
    "all persistence uses. Does FogNet add information to that observation, i.e. would a forecaster with both do better?",
    "The supervisor approved reporting +3 h as it is in the IGARSS draft (done 1 December: Table 1 column, Figure 1 open "
    "markers, label hours stated) and asked to see this combination if worthwhile. It was chosen because it needs no "
    "retraining and keeps FogNet paper-faithful.",
])
story.append(P("Method", H2))
story += bullets([
    "combine_with_observation.py: logistic regression of fog at t + lead on logit(FogNet ensemble P(fog)) and the observed "
    "fog state at t (0/1), fitted on the training years; threshold maximising HSS on the training years. Ensembles of "
    "seeds 1-3 (Run 7 re-evaluated for 6 and 12 h, ensemble_seeds_1-3 of Run 11 for 3 h); exact-time labels.",
    "Scored on the persistence samples (observation at t exists) against the FogNet ensemble and persistence, with the "
    "paired day-block bootstrap (2000 resamples). FogNet's training-year probabilities are in-sample, so the combination "
    "was also fitted on the validation years and scored on the test year as a check.",
])
story.append(P("Results", H2))
rows = [["Lead", "Split", "Fog", "Persistence", "FogNet ens.", "Combined", "Comb. − FogNet", "Comb. − persistence"]]
for L in COMB_LEADS:
    for split, lab in [("validation", "Validation"), ("testing", "Test")]:
        rows.append([f"{L} h" if split == "validation" else "", lab, str(int(combr(L, split, "Persistence").fog)),
                     f3(combr(L, split, "Persistence").HSS), f3(combr(L, split, "FogNet ensemble").HSS),
                     f3(combr(L, split, "Combination").HSS), combci(L, split, "Combination - FogNet ensemble"),
                     combci(L, split, "Combination - Persistence")])
    q = "Combination (fitted on validation)"
    rows.append(["", "Test, fit on val.", "", "", "", f3(combr(L, "testing", q).HSS), combci(L, "testing", f"{q} - FogNet ensemble"),
                 combci(L, "testing", f"{q} - Persistence")])
story.append(table(rows, [1.0 * cm, 2.4 * cm, 1.0 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm] + [(W - 10.1 * cm) / 2] * 2))
story.append(P("Table 18.1. HSS on the persistence samples (pooled, one threshold) and paired differences with 95% "
               "intervals; bold: interval excludes zero.", CAP))
rows = [["Lead", "Weight of logit(FogNet)", "Weight of observation at t", "Same, fitted on validation"]]
for L in COMB_LEADS:
    rows.append([f"{L} h", f"{combk(L).coef_logit_fognet:.2f}", f"{combk(L).coef_obs_t:.2f}",
                 f"{combk(L, 'Combination (fitted on validation)').coef_logit_fognet:.2f} / "
                 f"{combk(L, 'Combination (fitted on validation)').coef_obs_t:.2f}"])
story.append(table(rows, [1.4 * cm, 4.0 * cm, 4.0 * cm, W - 9.4 * cm]))
story.append(P("Table 18.2. Fitted coefficients of the combination (log-odds scale).", CAP))
story.append(figure(os.path.join(FIG, "comb_obs.png"), "Figure 18.1. HSS of persistence, the FogNet ensemble and the "
                    "combination on identical samples (error bars: 95% intervals).", max_h=6.5 * cm))
story.append(P("Interpretation", H2))
story += bullets([
    f"<b>3 h:</b> on validation the combination beats FogNet ({combci(3, 'validation', 'Combination - FogNet ensemble')}) "
    f"persistence by a borderline margin ({combci(3, 'validation', 'Combination - Persistence')}); on the test year all three are within "
    f"0.02 (combination − FogNet {combci(3, 'testing', 'Combination - FogNet ensemble')}). With "
    f"{int(combr(3, 'testing', 'Persistence').fog)} test fog cases the test year cannot separate them; the validation years "
    f"have {int(combr(3, 'validation', 'Persistence').fog)}. Suggestive, not conclusive.",
    f"<b>6 and 12 h:</b> the combination equals FogNet within ±0.02 on both splits. The observation's weight falls from "
    f"{combk(3).coef_obs_t:.1f} at 3 h to {combk(12).coef_obs_t:.1f} at 12 h (and to "
    f"{combk(12, 'Combination (fitted on validation)').coef_obs_t:.1f} when fitted on validation): fog seen now carries "
    "information for a few hours, and by 6 h FogNet already contains what it holds.",
    "<b>Fit on validation:</b> the same conclusions, so the in-sample training probabilities do not drive the result.",
])
story.append(P("Decision", H3))
story += bullets([
    "The combination is not added to the IGARSS paper, whose Discussion already names the observation at the issue time as "
    "an extension. Leave-one-year-out evaluation (after the submission) would settle whether the 3 h gain is real.",
    "Note for the Met Éireann supervisor: reports/FogNet_plus_observation_note_2026-12-01.pdf.",
])
story.append(CondPageBreak(4 * cm))
paper_notes([
    "A post-hoc logistic combination of FogNet's probability with the observed fog state at the issue time improves 3 h "
    "skill on the validation years (+0.08) but not on the test year; at 6-12 h the observation adds nothing to FogNet. "
    "Worth one sentence in a journal paper with leave-one-year-out evaluation.",
])

# ======================= PART III =======================
part("Part III - Synthesis", "What has been learned and what comes next")
chapter("Synthesis and research agenda")
story.append(figure(os.path.join(FIG, "synthesis2.png"), "Figure 19.1. Headline 24 h test HSS of each run (exact-time labels, single models; Run 10 used ±3 h labels and is not "
                    "shown). Only Runs 5-10 "
                    "describe Ireland, with different station sets.", max_h=6.5 * cm))
story.append(P("19.1 Findings", H2))
story += bullets([
    "<b>FogNet has genuine skill from reanalysis.</b> With Cork and Knock (Run 7, exact-time labels, test 2022) HSS is 0.40 for "
    "diagnosis and 0.33, 0.21 and 0.15 at 6, 12 and 24 h, falling smoothly with lead time.",
    "<b>Spatial context matters for short-range forecasting, not for diagnosis.</b> FogNet ties a single-point logistic "
    "regression at 0 h, and beats it and persistence at 12 h with 95% intervals excluding zero (both label definitions).",
    "<b>The diurnal cycle bounds the 24 h result.</b> Persistence collapses at 12 h and recovers at 24 h, where FogNet, "
    "logistic regression and persistence are statistically tied.",
    "<b>Hyperparameters within the paper's ranges hardly matter</b> (Run 6); seed variation and selection noise dominate.",
    "<b>Station choice matters more than thresholding.</b> A low-fog station (Dublin) depressed the pooled score in Run 6; with "
    "Cork and Knock, per-station thresholds change nothing material (Run 7).",
    "<b>Fog-window labels</b> (fog within ±3 h) double the fog cases and raise skill at 6-12 h.",
    "<b>Uncertainty is substantial:</b> one test year gives HSS intervals of about ±0.07; differences between methods are "
    "resolved better through paired intervals.",
    "<b>Ensembling the seed models helps:</b> averaging the three models' probabilities raises HSS by up to about 0.05 and "
    "makes FogNet's advantage over logistic regression at 6 and 12 h significant on the test year (Run 7 re-evaluation).",
    "<b>Tuning the training procedure does not help:</b> epoch selection by validation HSS, with or without class weights, "
    "leaves test skill unchanged within the intervals, and the 6-12 h advantage holds for all three procedures (Run 8).",
    "<b>Early stopping ended training too early, but it does not matter for the ensemble:</b> with the chosen patiences the "
    "learning-rate cut never acted (Runs 5-7). Training all 50 epochs improves single models slightly and consistently with "
    "both label definitions (Runs 9 and 10), but not the three-seed ensemble.",
    "<b>The 12 h advantage is the most robust result:</b> it holds for every training procedure and both label definitions.",
    "<b>Local state diagnoses, spatial context forecasts:</b> a dew-point-depression rule at the station matches FogNet for "
    "diagnosis but loses its skill within 6-12 h, where FogNet's margin over it is the largest in the study (Run 7 "
    "re-evaluation).",
    "<b>What the models use:</b> permutation importance shows that diagnosis relies on the present near-surface temperature "
    "and moisture, forecasts on the evolution over the 12 h input window, and that wind is the one predictor group every "
    "model uses up to 12 h (Run 7 re-evaluation).",
    "<b>At 3 h persistence is the reference to beat:</b> with exact-time labels at 03/09/15/21 UTC the FogNet ensemble "
    "ties persistence (test HSS 0.31 vs 0.32) and beats logistic regression and the dew-point rule; Knock contributes "
    "almost no night-time samples, so 3 h is not on the same curve as 0/6/12 h; training 50 epochs changes nothing reliable "
    "(Run 11).",
    "<b>The fog observation at the issue time</b> adds to FogNet at 3 h on validation but not on the test year, and adds "
    "nothing at 6-12 h (post-hoc combination, Chapter 18).",
])
story.append(P("19.2 Lessons for methodology", H2))
story += bullets([
    "Verify data geometry before modelling (Chapter 10).",
    "Report several seeds, simple references on identical samples, and bootstrap intervals.",
    "Do not tune thresholds on test data; choose them on training data.",
    "References must use only information available at the input time (the persistence correction of Chapter 13).",
    "Judge model-selection rules on data not used for selection: validation scores of a model chosen by validation HSS are "
    "optimistic (Chapter 14).",
    "Check interactions between training callbacks: an early-stopping patience not larger than the scheduler patience + 1 "
    "disables the learning-rate schedule (Chapter 15).",
    "For rare events, cross-entropy-based model selection and accuracy are misleading; HSS-based criteria are better aligned "
    "with the goal.",
    "Make every run reproducible (seeds, saved settings, git commits, per-run folders).",
])
story.append(P("19.3 Open questions", H2))
story += bullets([
    "Can FogNet beat the diurnal-cycle baseline at 24 h, e.g. with inputs closer to the target time or features of the time of day?",
    "Does more training data (1990-2010, with a fog label without present-weather codes) improve skill?",
    "How stable are the conclusions across test years (leave-one-year-out evaluation)?",
    "Which input regions drive the 6-12 h skill (saliency maps), now that permutation importance has identified the "
    "predictor groups and input times?",
    "Would a longer input history (beyond t - 12 h) help, given how much the models use the oldest input time?",
    "How do these results change with NWP forecast inputs (UWC-W re-forecasts, DINI/HARMONIE archive)?",
])
story.append(P("19.4 Next steps", H2))
story += bullets([
    "Training-procedure experiments are closed (Runs 8-10); the IGARSS model is the paper-faithful FogNet with a 3-seed "
    "ensemble (Run 7).",
    "3 h lead time (Run 11): approved by the Met Éireann supervisor and added to the IGARSS draft (1 December); the "
    "combination with the observation at t is inconclusive (Chapter 18) and waits for leave-one-year-out evaluation.",
    "More training years: check a fog label from visibility, wind and dew-point depression against the present-weather rule "
    "on 2011-2022, then add 1990-2010 (Cork; Knock where reports exist).",
    "Explainability: permutation importance done (Run 7 re-evaluation); composite saliency maps for the 6-12 h forecasts "
    "remain.",
    "Leave-one-year-out evaluation if computing time allows.",
    "Target: IGARSS 2027 (fog diagnosis and short-range forecasting from reanalysis, Cork and Knock); a journal paper with NWP "
    "inputs later.",
])

# ======================= Appendices =======================
appendix("A", "FogNet architecture: inherited code vs paper")
story.append(table([
    ["Component", "Inherited code", "Now (paper Section 2.4, Fig. 6)"],
    ["Branch layout", "Variable-wise and spatial-wise branches in sequence", "Two parallel branches per group"],
    ["Variable-wise dense block", "3 layers, depth kernel 7", "4 layers, 1×1×9 kernels, 12 filters (48 maps)"],
    ["Variable-wise attention", "Single linear layer", "Shared bottleneck MLP on average and max pools, sigmoid"],
    ["Spatial-wise branch", "Took the variable-branch output; no BatchNorm", "Own 1×1×Depth reduction; 4 layers 3×3×1 with BatchNorm"],
    ["Spatial attention", "Local pooling, no sigmoid", "Channel-axis average/max pooling, 7×7 convolution, sigmoid"],
    ["Multiscale dilated block", "Dilation 1/3/5, 48 maps", "Dilation 1/2/3, 144 maps"],
    ["Group 5", "SST appended to a non-paper 'mixed' group", "SST, Td-SST, T-SST at 384×384 with the paper's reduction"],
    ["Hyperparameters", "lr 0.0001, dropout 0.3, patience 15", "lr 0.0009, dropout 0.4, L2 0.001 on conv weights, patience 5"],
], [3.6 * cm, 5.4 * cm, W - 9.0 * cm]))

appendix("B", "Pipeline problems found and fixed")
story.append(table([
    ["Problem", "Effect", "Fix (first run with fix)"],
    ["Grid matched with the wrong longitude convention", "All inputs from a strip over SE England", "Great-circle search, patches logged (Run 5)"],
    ["Groups cut by channel count", "G1 = G3; groups not physical", "Groups from paper Table 1 (Run 1)"],
    ["SST branch fed 2 m temperature in zeros", "No new information", "Skin temperature and SST differences, bicubic upsampling (Run 1)"],
    ["Labels at the input time; proxy labels from inputs", "Nowcast with label leakage", "Labels at t + lead; proxy labels refused at lead 0 (Run 1)"],
    ["No input normalisation", "Variables of very different scale mixed", "Per-variable standardisation (Run 1)"],
    ["Threshold tuned on validation and test", "Inflated scores", "Threshold from training data only (Run 1)"],
    ["Missing reports filled as non-fog; stations outside domain", "Label noise", "Missing times dropped; station-centred patches (Runs 1, 5)"],
    ["Saliency and evaluation crashes after training", "Reports never written", "Fixed (Run 1)"],
    ["No random seeds", "Runs not repeatable", "Seeded, deterministic training (Run 2)"],
    ["METAR service outages stop the run", "Lost runs", "Retries with back-off, cached downloads (Run 1 onward)"],
    ["Station-years without reports stop the run", "Lost runs", "Recorded as 'no data' and skipped (Run 5)"],
    ["Persistence with ±3 h labels used the windowed label at the input time", "Reference saw up to 3 h of future reports", "Exact-time observation at the input time (Run 7, recomputed 15 Oct)"],
    ["OpenShift update put a different cuDNN in /lib64, which the old library path loaded first", "Convolutions failed (CUDNN_STATUS_NOT_INITIALIZED)", "Library path cleared in the run scripts; PyTorch uses its own libraries (Run 8)"],
    ["Early-stopping patience (5) not larger than scheduler patience (4) + 1", "Learning-rate cut never acted in Runs 5-7", "Found in Run 9; patience settings to be revisited (no change to the benchmark)"],
], [5.0 * cm, 4.4 * cm, W - 9.4 * cm]))

appendix("C", "Fog climatology checks")
story.append(P("Because Dublin produced few fog labels, its METAR record was queried directly from the Iowa State archive "
               "(the source used by the pipeline) for 2012-2022."))
story.append(figure(os.path.join(FIG, "dublin_climatology.png"), "Figure C.1. Days per year with visibility below 1000 m and below "
                    "5000 m at Dublin Airport.", max_h=6 * cm))
story += bullets([
    "The record is complete (about 48 reports per day, every day). Days with visibility below 1000 m average 22.7 per year "
    "(15-36), below the 1991-2020 Met Éireann average of 32.3; figures quoted elsewhere often count mist (below 5000 m: about "
    "90 days per year).",
    "In 2013 Cork had 85 days with visibility below 1000 m and Dublin 17.",
    "Fog days are not fog samples: fog lasts a few hours, mostly at night, so 6-hourly samples catch it rarely. In 2013 Dublin "
    "had 9 fog samples (0.6%) and Cork 74 (5.1%).",
    "A label 'fog at any time within ±3 h of the target time' would give 23 fog samples at Dublin (×2.7) and 139 at Cork (×1.9) "
    "in 2013.",
])

appendix("D", "Where the results are")
story.append(table([
    ["Run", "Folder (base_case_output/)", "Key files"],
    ["0", "before_rsp", "BaseCase_S3_*_report.txt, loss.png"],
    ["1", "Run_02_10_2026_1", "reports, VIS_Prob_*.csv, loss(1).png, saliency"],
    ["2", "Run_20261002_142357", "seed_1..5/, seed_summary*.csv, reference_baselines.csv, pipeline.log"],
    ["3", "Diag_no_regularisation", "Diag_*_report.txt, diag.log, VIS_Prob_*.csv"],
    ["4", "Grid_20261007_154036", "stage1/, stage2/, grid_summary.csv, best_config.txt"],
    ["5", "Run_20261009_131113", "lead_<L>h/seed_<N>/, lead_summary.csv, hss_vs_lead.png"],
    ["6", "Grid_20261010_203348", "stage1/ (14 runs), stage2/, grid_summary*.csv, seed_summary*.csv, reference_baselines.csv"],
    ["7", "Run_20261013_104853", "lead_<L>h_w<W>/ (seed_1..3/ with predictions.csv, seed_summary*.csv, reference_baselines.csv, "
     "reference_predictions.csv, bootstrap_ci.csv, ensemble_predictions.csv, ensemble_thresholds.json), lead_summary.csv, "
     "hss_vs_lead_w0/w3/windows.png; with the dew-point rule and permutation importance: Run_20261013_104853_re_evaluated/ "
     "(permutation_importance_12h/ and permutation_importance/ for 0, 6, 24 h: importance_summary.csv, importance_raw.csv, "
     "importance_<L>h_w0.png)"],
    ["8", "Run_20261026_142000_hss, Run_20261028_002302_hss_cw", "as Run 7, plus comparison_vs_Run_20261013_104853.csv; training_history.csv with val_HSS per epoch"],
    ["9", "Run_20261030_185302_last", "lead_<L>h_w0/ (12 models, 50 epochs each), comparison_vs_Run_20261013_104853.csv"],
    ["10", "Run_20261105_124700_last", "lead_<L>h_w3/ (12 models, 50 epochs each), comparison_vs_Run_20261013_104853.csv"],
    ["11", "Run_20261117_163345_lead3", "lead_3h_w0/ (seed_1..5, bootstrap_ci.csv, 5-seed ensemble), ensemble_seeds_1-3/lead_3h_w0/ (copies of seeds 1-3 with their bootstrap_ci.csv and 3-seed ensemble), lead_summary.csv"],
    ["11b", "Run_20261117_233448_last_lead3", "as Run 11 (50 epochs each), comparison_vs_Run_20261117_163345_lead3.csv; "
     "ensemble_seeds_1-3/comparison_vs_ensemble_seeds_1-3.csv"],
    ["-", "Combination_obs_20261201", "combination.csv (HSS, intervals, hits and false alarms per lead and split), "
     "combination_coefficients.csv (combine_with_observation.py)"],
], [1.0 * cm, 4.6 * cm, W - 5.6 * cm]))
story.append(P("Each seed folder holds best_model.pth, norm_stats.npz, run_summary.json, training_history.csv, the three "
               "skill reports, station_scores.csv (Runs 5-7; both threshold rules from Run 7), predicted probabilities (with sample identity in predictions.csv from Run 7) and figures. Each run folder holds "
               "run_config.txt (settings, git commit, times), pipeline.log and uncommitted.diff."))
story.append(P("Reproduction", H2))
story += [P(t, EQ) for t in ["bash run_base_case.sh      # data preparation, lead-time sweep, references, summaries",
                             "bash grid_search.sh        # hyperparameter search (stage 0-3)",
                             "python evaluate_only.py --run_dir <run>/seed_1",
                             "python bootstrap_ci.py --lead_dir <run>/lead_24h_w0",
                             "python permutation_importance.py --run_dir <run> --leads 0,6,12,24 --by_time",
                             "python compare_runs.py --benchmark <run A> --variant <run B>",
                             "python combine_with_observation.py --lead_dirs <ens. folders> --ref_dirs <ref. folders> --out <csv>",
                             "python lead_summary.py --sweep_dir <run>"]]

appendix("E", "Glossary and definitions")
story.append(P("Confusion-matrix notation: a = hits (fog forecast, fog observed), b = false alarms (fog forecast, not observed), "
               "c = misses (not forecast, observed), d = correct rejections, n = a + b + c + d. In the code the fog class is "
               "coded 0 and non-fog 1."))
glossary = [
    ("Accuracy", "(a + d) / n. Misleading for rare events: always forecasting 'no fog' scores the non-fog share (about 95% here)."),
    ("Adam", "A stochastic gradient optimiser with adaptive per-parameter learning rates."),
    ("Analysis / reanalysis", "An analysis is the best estimate of the atmospheric state at a time, from a model combined with "
     "observations (data assimilation). A reanalysis (here ERA5) produces analyses for past decades with one fixed system."),
    ("Attention (variable-wise, spatial-wise)", "Learned weights that emphasise informative feature maps (variable-wise) or "
     "informative grid regions (spatial-wise), computed from pooled descriptors and a sigmoid."),
    ("Base rate / climatological frequency", "The fraction of samples that are fog (about 5% at Cork, 1% at Dublin)."),
    ("Base-rate loss", "The cross-entropy obtained by always predicting the base rate p: -(p ln p + (1 - p) ln(1 - p)); about 0.21 "
     "for p = 0.054. A model must go below it to show learning."),
    ("BatchNorm", "Normalises each feature map over the batch to zero mean and unit variance, then rescales; stabilises training."),
    ("Bicubic interpolation", "Resampling with cubic polynomials in two dimensions, used to upsample Group 5 to 384×384."),
    ("Bootstrap (day-block)", "Resampling whole days with replacement to estimate confidence intervals of scores while respecting "
     "the dependence of samples within a day."),
    ("Confidence interval (95%)", "A range that would contain the true score in 95% of repetitions of the experiment; "
     "here the 2.5 and 97.5 percentiles of the day-block bootstrap distribution."),
    ("Class-weighted loss", "Cross-entropy in which each class is weighted by the inverse of its training frequency, so that "
     "errors on the rare class (fog) count more."),
    ("Climatology (reference forecast)", "A constant forecast of the training fog rate; HSS 0 by construction."),
    ("Confusion matrix", "The 2×2 table of hits, false alarms, misses and correct rejections for a given threshold."),
    ("Cross-entropy (loss)", "For labels y (1 = fog) and predicted fog probabilities p: L = -(1/N) sum[ y ln p + (1 - y) ln(1 - p) ]. "
     "It penalises confident wrong predictions and is the training objective. 'Validation loss' is the cross-entropy on validation data."),
    ("CSI (critical success index)", "a / (a + b + c): hits relative to all fog forecasts or observations; ignores correct rejections."),
    ("Dew-point depression (T - Td)", "Difference between air temperature and dew point at 2 m; near 0 K the air is "
     "saturated, a necessary condition for fog. The basis of the dew-point rule reference."),
    ("Dense block", "A stack of layers in which each layer receives the outputs of all previous layers (DenseNet)."),
    ("Diagnosis vs forecast", "Lead 0 estimates fog at the time of the inputs (diagnosis); leads above 0 predict a future time (forecast)."),
    ("Dilated convolution", "A convolution whose kernel taps are spaced (dilation d), enlarging the receptive field without more weights."),
    ("Dropout", "Randomly setting a fraction of features to zero during training to reduce overfitting (0.4 here)."),
    ("Early stopping / patience", "Stopping training when validation loss has not improved for 'patience' epochs (5) and keeping "
     "the best epoch."),
    ("Ensemble (seed ensemble)", "One forecast made from several trained models by averaging their predicted probabilities "
     "per sample; here the models of the different seeds. It is thresholded and scored like any other forecast."),
    ("Epoch", "One pass through all training samples."),
    ("ERA5 / N320", "ECMWF's fifth-generation reanalysis; N320 is a reduced Gaussian grid of about 31 km spacing."),
    ("F (false alarm rate)", "b / (b + d): fraction of non-fog cases forecast as fog. Not the same as FAR."),
    ("FAR (false alarm ratio)", "b / (a + b): fraction of fog forecasts that were wrong."),
    ("Fog, mist; FG, BR, BCFG, MIFG, FZFG, VCFG", "Fog: visibility below 1 km due to suspended droplets; mist (BR): 1-5 km. METAR "
     "codes: FG fog, BCFG patches, MIFG shallow, FZFG freezing, PRFG partial, VCFG fog in the vicinity (not at the station)."),
    ("Fog-window label (±3 h)", "A label time is fog if any report within ±3 h of it is fog. Doubles the fog cases compared "
     "with the exact-time label (fog within ±30 min)."),
    ("Fog day", "A day with visibility below 1000 m at any time (climatological definition)."),
    ("HSS (Heidke skill score)", "2(ad - bc) / [(a + c)(c + d) + (a + b)(b + d)]: accuracy relative to that expected by chance; "
     "0 = no skill, 1 = perfect, negative = worse than chance. Equitable for random and constant forecasts."),
    ("HSS-optimal threshold", "The probability threshold that maximises HSS, chosen on training data (paper §3.1)."),
    ("L2 penalty / weight decay", "Adding L2 × sum of squared weights to the loss to discourage large weights; equivalent to weight "
     "decay of 2 × L2 in the gradient update."),
    ("Label leakage", "When the label is derivable from the inputs or from information not available at forecast time, "
     "inflating skill."),
    ("Look-ahead", "Use, in a forecast or reference, of information from after the input time; it inflates skill."),
    ("Learning-rate schedule (ReduceLROnPlateau)", "Reducing the learning rate (here 10-fold) when the validation loss "
     "has not improved for a number of epochs (here 4), so that training continues with smaller steps."),
    ("Lead time", "The time between the inputs (t) and the predicted fog state (t + lead)."),
    ("Learning rate", "Step size of the optimiser (0.0009 here)."),
    ("Logistic regression (reference)", "A linear model of the log-odds of fog, here on FogNet's inputs at the station grid point."),
    ("Mean of seeds", "The average of the scores of the single models trained with different seeds, each with its own "
     "threshold; describes a typical single model (reported with the standard deviation over seeds)."),
    ("METAR", "Routine aviation weather report (every 30 or 60 min) with visibility, wind and present weather."),
    ("Overfitting / underfitting", "Overfitting: fitting training data but not generalising; underfitting: not even fitting "
     "the training data."),
    ("Patch", "The 32×32 grid of inputs (about 384 km) around a station."),
    ("Permutation importance", "The drop in a trained model's score when one input (here a predictor group or an input "
     "time) is shuffled across samples, which breaks its link with the target while keeping its distribution. No "
     "retraining; when inputs overlap, each one's drop understates its value."),
    ("Persistence (reference)", "Forecasting the fog state observed at the input time for t + lead."),
    ("POD (probability of detection, hit rate)", "a / (a + c): fraction of fog cases that were forecast."),
    ("Pooled score", "A score computed from one confusion matrix over all samples of all stations, with a single threshold. "
     "Dominated by stations with many samples; sensitive to differences in base rate between stations."),
    ("Paired difference", "A difference of scores of two forecasts computed on the same (resampled) samples, so that the "
     "variability common to both cancels; its interval is narrower than those of the two scores."),
    ("Per-station score", "A score computed from one station's samples only."),
    ("Per-station threshold", "A decision threshold chosen for each station on that station's training samples, instead "
     "of one threshold for all stations."),
    ("PReLU", "Parametric ReLU activation, f(x) = x for x > 0 and alpha x otherwise, with learned alpha."),
    ("PSS (Peirce skill score)", "(ad - bc) / [(a + c)(b + d)] = POD - F: hit rate minus false-alarm rate; 0 = no skill."),
    ("Receptive field", "The region of the input that influences one output value."),
    ("Saliency map", "The magnitude of the gradient of the fog score with respect to the inputs, showing which grid points "
     "influence the prediction."),
    ("Selection bias (validation)", "Optimism of a score computed on the data used to choose a model or epoch: "
     "the choice favours models that happen to fit those data well, so the score overstates performance on new data."),
    ("Seed", "The number initialising random number generators; different seeds give different initial weights and data order."),
    ("SEDI", "Symmetric extremal dependence index, a score designed for rare events, reported in the skill files."),
    ("Standardisation", "Subtracting the training mean and dividing by the training standard deviation for each variable."),
    ("Threshold", "Cut-off on predicted probability converting it to a fog / no-fog decision."),
    ("Training / validation / test split", "Training data fit the model; validation data select epochs and settings; test data "
     "are used once for the final assessment."),
    ("Visibility", "Horizontal distance at which objects can be seen; fog below 1000 m."),
]
for term, definition in glossary:
    story.append(KeepTogether([P(term, GTERM), P(definition, GDEF)]))

# ======================= build =======================
class Book(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, **kw)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=self.footer)])
    def footer(self, c, d):
        if d.page > 1:
            c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#777777"))
            c.drawString(1.8 * cm, 1.1 * cm, "Fog Forecasting - research log")
            c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {d.page}"); c.restoreState()
    def afterFlowable(self, f):
        if isinstance(f, Paragraph):
            if f.style.name in ("CH", "PART"):
                self.notify("TOCEntry", (0, f.getPlainText(), self.page))
            elif f.style.name == "H2":
                self.notify("TOCEntry", (1, f.getPlainText(), self.page))

Book(PDF, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.7 * cm,
     title="Fog Forecasting - research log", author="Debjit Majumder").multiBuild(story)
print("PDF:", PDF)
