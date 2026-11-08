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
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=8.5); ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("Heidke skill score (test 2022)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center right", frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 0.74, 1))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"hss_vs_lead.{ext}"), dpi=300)
print("saved figures/hss_vs_lead.pdf/.png")
