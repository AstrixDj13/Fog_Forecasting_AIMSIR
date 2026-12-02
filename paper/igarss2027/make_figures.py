"""
Figures for the IGARSS 2027 paper, from the benchmark run (Run 7, re-evaluated with the
dew-point rule). Run from the repository root:  python paper/igarss2027/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "..", "..", "base_case_output", "Run_20261013_104853_re_evaluated")
LEADS = [0, 6, 12, 24]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

ls = pd.read_csv(os.path.join(RUN, "lead_summary.csv"))
# 3 h lead (Run 11, exact-time labels): seeds 1-3 for an ensemble of the same size as Run 7's
R11 = os.path.join(HERE, "..", "..", "base_case_output", "Run_20261117_163345_lead3")
B3 = pd.read_csv(os.path.join(R11, "ensemble_seeds_1-3", "lead_3h_w0", "bootstrap_ci.csv"))


def row(method, L, w, boot):
    d = ls[(ls.method == method) & (ls.lead == L) & (ls.window == w) & (ls.split == "testing") & (ls.station == "all")
           & ls.thresholds.isin(["global", "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None


fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
for ax, w, title in [(axes[0], 0, "(a) Fog at the label time"), (axes[1], 3, "(b) Fog within ±3 h of the label time")]:
    ens = [row("FogNet ensemble", L, w, True) for L in LEADS]
    ax.fill_between(LEADS, [r.HSS_ci_low for r in ens], [r.HSS_ci_high for r in ens], color="#123a6b", alpha=0.15, lw=0)
    ax.plot(LEADS, [r.HSS_mean for r in ens], color="#123a6b", marker="D", ms=4, lw=1.6, label="FogNet ensemble (95% interval)")
    single = [row("FogNet", L, w, False) for L in LEADS]
    ax.errorbar(LEADS, [r.HSS_mean for r in single], yerr=[r.HSS_std for r in single], color="#2a6fb0", marker="o", ms=3,
                lw=1, capsize=2, alpha=0.8, label="FogNet single model (mean ± sd)")
    ax.plot(LEADS, [row("Logistic regression", L, w, False).HSS_mean for L in LEADS], color="#e08a2c", marker="s", ms=3,
            ls="--", lw=1.1, label="Logistic regression (station point)")
    ax.plot(LEADS, [row("Dew-point rule", L, w, False).HSS_mean for L in LEADS], color="#8e44ad", marker="v", ms=3.5,
            ls="-.", lw=1.1, label="Dew-point rule (station point)")
    ax.plot(LEADS[1:], [row("Persistence", L, w, False).HSS_mean for L in LEADS[1:]], color="#3c9a5f", marker="^", ms=3.5,
            ls=":", lw=1.3, label="Persistence")
    if w == 0:
        # 3 h (Run 11, seeds 1-3): labels at 03/09/15/21 UTC, a different sample set -> open markers, not joined
        for q, col, mk, ms in [("FogNet ensemble", "#123a6b", "D", 4.5), ("Logistic regression", "#e08a2c", "s", 3.5),
                               ("Dew-point rule", "#8e44ad", "v", 4), ("Persistence", "#3c9a5f", "^", 4)]:
            b3 = B3[(B3.quantity == q) & (B3.split == "testing") & (B3.station == "all")
                    & B3.thresholds.isin(["global", "fixed"])].iloc[0]
            ax.plot([3], [b3.HSS], marker=mk, ms=ms, mfc="white", mec=col, mew=1.1, ls="")
        p3 = pd.read_csv(os.path.join(R11, "lead_3h_w0", "seed_summary_per_run.csv"))
        p3 = p3[(p3.split == "testing") & p3.run.isin(["seed_1", "seed_2", "seed_3"])].HSS
        ax.errorbar([3], [p3.mean()], yerr=[p3.std()], color="#2a6fb0", marker="o", ms=3, mfc="white", capsize=2, lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(LEADS + [3] if w == 0 else LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=8.5); ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("Heidke skill score (test 2022)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center right", frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 0.74, 1))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"hss_vs_lead.{ext}"), dpi=300)
print("saved figures/hss_vs_lead.pdf/.png")

# ---- Figure 2: permutation importance (ensemble, test year, exact-time labels) ----
pi = pd.concat([pd.read_csv(os.path.join(RUN, f, "importance_summary.csv"))
                for f in ["permutation_importance_12h", "permutation_importance"]], ignore_index=True)
pi = pi[(pi.window == 0) & (pi.split == "testing") & (pi.model == "ensemble")]
assert sorted(pi.lead.unique()) == LEADS


def drop(var, col="drop_mean"):
    return [pi[(pi.variable == var) & (pi.lead == L)][col].iloc[0] for L in LEADS]


GROUPS = [("G1 wind", "Wind", "#2a6fb0", "o"), ("G2 humidity (levels)", "Humidity (levels)", "#9aa0a6", "x"),
          ("G3 thermodynamic profile", "Thermodynamic profile", "#c0392b", "s"),
          ("G4 moisture / microphysics", "Moisture, microphysics", "#e08a2c", "^"),
          ("G5 sea surface", "Sea surface", "#3c9a5f", "v")]
TIMES = [("input time t", "$t$", "#123a6b", "D"), ("input time t-6 h", "$t-6$ h", "#16a085", "o"),
         ("input time t-12 h", "$t-12$ h", "#8e44ad", "s")]
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.45), sharey=True)
for ax, items, title in [(axes[0], GROUPS, "(a) Predictor group"), (axes[1], TIMES, "(b) Input time")]:
    hss0 = [row("FogNet ensemble", L, 0, True).HSS_mean for L in LEADS]
    ax.plot(LEADS, hss0, color="k", ls=":", lw=0.9, label="HSS, unshuffled")
    for var, lab, col, mk in items:
        ax.errorbar(LEADS, drop(var), yerr=drop(var, "drop_sd"), color=col, marker=mk, ms=2.8, lw=1.0, capsize=1.5,
                    label=lab)
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)", fontsize=7)
    ax.set_title(title, fontsize=7.5); ax.grid(alpha=0.3, lw=0.5); ax.tick_params(labelsize=6.5)
axes[0].set_ylabel("Drop in HSS when shuffled", fontsize=7)
h0, l0 = axes[0].get_legend_handles_labels()
h1, l1 = axes[1].get_legend_handles_labels()
fig.legend(h0 + h1[1:], l0 + l1[1:], loc="lower center", ncol=3, frameon=False, fontsize=5.6, handlelength=1.5,
           labelspacing=0.25, columnspacing=0.9)
fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0.2, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"importance.{ext}"), dpi=300)
print("saved figures/importance.pdf/.png")
