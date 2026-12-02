"""Two-page summary for Kyle Lee (Met Eireann): FogNet forecasts at +3, +6 and +12 h with exact-time labels."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, KeepTogether, CondPageBreak
from PIL import Image as PILImage

REPO = r"C:\Users\debji\OneDrive\Desktop\PHD WORK\Fog_Forecasting_AIMSIR"
BO = os.path.join(REPO, "base_case_output")
PDF = os.path.join(REPO, "reports", "FogNet_short_range_3_6_12h_2026-11-19.pdf")
FIG = os.path.join(REPO, "reports", "book_figures", "short_range_margins.png")
LEADS = [3, 6, 12]
SPLITS = [("training", "Training"), ("validation", "Validation"), ("testing", "Test")]

R7 = os.path.join(BO, "Run_20261013_104853")
R7RE = os.path.join(BO, "Run_20261013_104853_re_evaluated")
R11 = os.path.join(BO, "Run_20261117_163345_lead3")
R11B = os.path.join(BO, "Run_20261117_233448_last_lead3")
LEAD_DIR = {3: os.path.join(R11, "lead_3h_w0"), 6: os.path.join(R7, "lead_6h_w0"), 12: os.path.join(R7, "lead_12h_w0")}
# bootstrap files of the 3-seed (seeds 1-3) forecasts: Run 7 re-evaluation for 6/12 h, seeds 1-3 of Run 11 for 3 h
BOOT = {3: pd.read_csv(os.path.join(R11, "ensemble_seeds_1-3", "lead_3h_w0", "bootstrap_ci.csv")),
        6: pd.read_csv(os.path.join(R7RE, "lead_6h_w0", "bootstrap_ci.csv")),
        12: pd.read_csv(os.path.join(R7RE, "lead_12h_w0", "bootstrap_ci.csv"))}
for L, b in BOOT.items():
    assert (b.seeds == 3).all(), L


def boot(L, quantity, split, station="all"):
    b = BOOT[L]
    return b[(b.quantity == quantity) & (b.split == split) & (b.station == station)
             & b.thresholds.isin(["global", "fixed"])].iloc[0]


def ci(r, signed=True):
    f = "+.3f" if signed else ".3f"
    s = f"{r.HSS:{f}} [{r.ci_low:{'+.2f' if signed else '.2f'}}, {r.ci_high:{'+.2f' if signed else '.2f'}}]"
    return f"<b>{s}</b>" if signed and (r.ci_low > 0 or r.ci_high < 0) else s


def counts(L):
    q = pd.read_csv(os.path.join(LEAD_DIR[L], "seed_summary_stations.csv"))
    return q[q.thresholds == "global"].set_index(["split", "station"])[["samples_mean", "fog_mean"]]


CNT = {L: counts(L) for L in LEADS}
# single-model mean and sd over seeds 1-3
def single(L, split):
    pr = pd.read_csv(os.path.join(LEAD_DIR[L], "seed_summary_per_run.csv"))
    g = pr[(pr.split == split) & pr.run.isin(["seed_1", "seed_2", "seed_3"])].HSS
    assert len(g) == 3
    return g.mean(), g.std()


# label hours, test year
def hours(L):
    e = pd.read_csv(os.path.join(LEAD_DIR[L], "seed_1", "predictions.csv"), dtype={"Date": str})
    e = e[e.split == "testing"].assign(hr=lambda d: d.Date.str[-2:], fog=lambda d: d.VIS_Cat == 0)
    return e.groupby(["Station", "hr"]).agg(n=("fog", "size"), fog=("fog", "sum"))


H3, H6 = hours(3), hours(6)

# hits / misses / false alarms on the test year, recomputed from the saved predictions and checked against the bootstrap HSS
ENS_DIR = {3: os.path.join(R11, "ensemble_seeds_1-3", "lead_3h_w0"), 6: os.path.join(R7RE, "lead_6h_w0"),
           12: os.path.join(R7RE, "lead_12h_w0")}
REF_DIR = {3: os.path.join(R11, "lead_3h_w0"), 6: os.path.join(R7RE, "lead_6h_w0"), 12: os.path.join(R7RE, "lead_12h_w0")}


def hss_c(a, m, f, d):
    return 2 * (a * d - f * m) / ((a + m) * (m + d) + (a + f) * (f + d))


def contingency(L, split="testing", station=None):
    import json
    en = pd.read_csv(os.path.join(ENS_DIR[L], "ensemble_predictions.csv"), dtype={"Date": str, "Station": str})
    rf = pd.read_csv(os.path.join(REF_DIR[L], "reference_predictions.csv"), dtype={"Date": str, "Station": str})
    et = json.load(open(os.path.join(ENS_DIR[L], "ensemble_thresholds.json")))["threshold"]
    rt = json.load(open(os.path.join(REF_DIR[L], "reference_thresholds.json")))
    x = en[en.split == split].merge(rf[rf.split == split][["Station", "Date", "Persistence_P_nonfog", "LR_P_nonfog",
                                                          "DPD_P_nonfog"]], on=["Station", "Date"], how="left",
                                    validate="one_to_one")
    if station:
        x = x[x.Station == station]
    obs = (x.VIS_Cat == 0).to_numpy()
    out = {}
    for name, pred, mask in [("FogNet ensemble", x.P_nonfog <= et, None),
                             ("Persistence", x.Persistence_P_nonfog == 0, x.Persistence_P_nonfog.notna()),
                             ("Logistic regression", x.LR_P_nonfog <= rt["Logistic regression"]["global"], None),
                             ("Dew-point rule", x.DPD_P_nonfog <= rt["Dew-point rule"]["global"], None)]:
        sel = np.ones(len(x), bool) if mask is None else mask.to_numpy()
        p, o = pred.to_numpy()[sel], obs[sel]
        a, m, f = int((p & o).sum()), int((~p & o).sum()), int((p & ~o).sum())
        d = int((~p & ~o).sum())
        out[name] = (a, m, f, d, hss_c(a, m, f, d))
    return out


CT = {L: contingency(L) for L in LEADS}
for L in LEADS:
    for q, v in CT[L].items():
        assert abs(v[4] - boot(L, q, "testing").HSS) < 1e-9, (L, q, v[4], boot(L, q, "testing").HSS)
C11B = pd.read_csv(os.path.join(R11B, "ensemble_seeds_1-3", "comparison_vs_ensemble_seeds_1-3.csv"))
c11b = {sp: C11B[(C11B.quantity == "ensemble") & (C11B.split == sp) & (C11B.thresholds == "global")].iloc[0]
        for sp in ("validation", "testing")}

# ---------------- figure: FogNet ensemble minus each reference, by lead time ----------------
REFS = [("Persistence", "#2e8b57", "^"), ("Logistic regression", "#e08a1e", "s"), ("Dew-point rule", "#8e44ad", "v")]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
for ax, (split, title) in zip(axes, [("validation", "Validation (2018, 2020)"), ("testing", "Test (2022)")]):
    for k, (ref, col, mk) in enumerate(REFS):
        x = np.array(LEADS) + (k - 1) * 0.35
        r = [boot(L, f"FogNet ensemble - {ref}", split) for L in LEADS]
        ax.errorbar(x, [v.HSS for v in r], yerr=[[v.HSS - v.ci_low for v in r], [v.ci_high - v.HSS for v in r]],
                    color=col, marker=mk, ms=5, capsize=2.5, lw=1.2, label=f"FogNet − {ref.lower()}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(LEADS); ax.set_xticklabels([f"+{L} h" for L in LEADS]); ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
axes[0].set_ylabel("HSS difference", fontsize=8.5)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(FIG, dpi=220); plt.close(fig)

# ---------------- document ----------------
ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1d3d5c")
T = ParagraphStyle("T", parent=ss["Title"], fontSize=15, leading=19, textColor=NAVY, spaceAfter=1)
SUB = ParagraphStyle("SUB", parent=ss["BodyText"], fontSize=9, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=6)
H1 = ParagraphStyle("H1", parent=ss["Heading2"], fontSize=11.5, textColor=NAVY, spaceBefore=6, spaceAfter=2)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.9, leading=11.8, spaceAfter=2.5)
H2 = ParagraphStyle("H2", parent=ss["Heading3"], fontSize=9.8, textColor=NAVY, spaceBefore=4, spaceAfter=2)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=11, bulletIndent=2, spaceAfter=1.5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=7.6, leading=9.6, textColor=colors.HexColor("#555555"), spaceAfter=5)
CELL = ParagraphStyle("CELL", parent=B, fontSize=7.7, leading=9.4, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
W = A4[0] - 3.0 * cm


def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [Paragraph(t, BUL, bulletText="•") for t in items]


def box(text):
    st = ParagraphStyle("box", parent=B, backColor=colors.HexColor("#eef3f9"), borderColor=colors.HexColor("#2a6fb0"),
                        borderWidth=0.9, borderPadding=5, spaceBefore=2, spaceAfter=8)
    return Paragraph(text, st)


def table(rows, widths):
    data = [[Paragraph(str(c), CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c7ccd1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf3"))]
    for i in range(2, len(rows), 2):
        st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fa")))
    t.setStyle(TableStyle(st)); return t


def figure(path, caption, width):
    w, h = PILImage.open(path).size
    return KeepTogether([Image(path, width=width, height=width * h / w), P(caption, CAP)])


e = {L: boot(L, "FogNet ensemble", "testing") for L in LEADS}
dp = {L: boot(L, "FogNet ensemble - Persistence", "testing") for L in LEADS}
dpv = {L: boot(L, "FogNet ensemble - Persistence", "validation") for L in LEADS}

story = [P("FogNet short-range fog forecasts at Cork and Knock: +3, +6 and +12 h", T),
         P("Exact-time fog labels &nbsp;·&nbsp; Debjit Majumder &nbsp;·&nbsp; for feedback, 19 November 2026", SUB)]
story.append(box(
    "<b>Summary.</b> FogNet (paper-faithful, ERA5 inputs at t, t−6 h and t−12 h, ensemble of 3 seeds) has skill at all "
    f"three lead times (test HSS {e[3].HSS:.2f}, {e[6].HSS:.2f} and {e[12].HSS:.2f} at +3, +6 and +12 h). It beats the "
    "two forecasts that use only the airport grid point (logistic regression, dew-point rule) at every lead time on the "
    "test year, with 95% intervals excluding zero (on validation all but logistic regression at +6 h). Its margin over <b>persistence</b> grows with lead time "
    f"({dp[3].HSS:+.2f}, {dp[6].HSS:+.2f}, {dp[12].HSS:+.2f} on test): at +3 h fog seen now is usually still there, so "
    "persistence is very hard to beat; by +12 h FogNet is clearly better. Because ERA5 is 6-hourly, the +3 h labels "
    "fall at 03/09/15/21 UTC and the +6/+12 h labels at 00/06/12/18 UTC, so the raw HSS values of different lead "
    "times describe different fog cases and should be compared only through the margins over the references."))

story.append(P("1. Set-up", H1))
story += bullets([
    "<b>Inputs:</b> ERA5 (N320), 35 predictors in five physical groups at t, t−6 h and t−12 h (105 channels), 32×32 "
    "patch of about 384 km centred on each airport. Input times t are 00, 06, 12 and 18 UTC (the store is 6-hourly).",
    "<b>Fog label (exact time):</b> METAR at t + lead (±30 min) with visibility < 1000 m, FG or BR reported, and wind "
    "< 15 kt. A sample is dropped when no report exists at the label time.",
    "<b>Years:</b> training 2011-2017, 2019, 2021; validation 2018, 2020; test 2022. Probability threshold chosen to "
    "maximise HSS on training data only. Paired day-block bootstrap (2000 resamples) for 95% intervals.",
    "<b>References on identical samples:</b> persistence (fog state observed at t), logistic regression on the inputs at "
    "the airport grid point, dew-point rule (T2m − Td2m at most a threshold, chosen on training data, and wind < 15 kt).",
])

story.append(P("2. Samples and fog cases", H1))
rows = [["Split", "Station"] + [f"+{L} h: samples / fog (%)" for L in LEADS]]
for split, slab in SPLITS:
    for st, stlab in [("EICK", "Cork"), ("EIKN", "Knock"), ("all", "<b>Both</b>")]:
        cells = []
        for L in LEADS:
            n, f = CNT[L].loc[(split, st)]
            txt = f"{int(n):,} / {int(f):,} ({100 * f / n:.1f}%)"
            cells.append(f"<b>{txt}</b>" if st == "all" else txt)
        rows.append([slab if st == "EICK" else "", stlab] + cells)
story.append(table(rows, [2.0 * cm, 1.5 * cm] + [(W - 3.5 * cm) / 3] * 3))
story.append(P("Table 1. Samples (fog cases) per split and station; non-fog = samples − fog. +6 and +12 h share the same "
               "label times and almost the same samples.", CAP))
k3 = int(H3.loc[("EIKN", "03")].n + H3.loc[("EIKN", "21")].n)
story += bullets([
    f"Knock issues METARs only while the airport is open: in the test year it has {k3} reports at 03 and 21 UTC "
    f"together, against {int(H3.loc[('EIKN', '09')].n)} at 09 UTC. Cork reports at every hour.",
    f"Knock's fog peaks at 06 UTC ({int(H6.loc[('EIKN', '06')].fog)} of the {int(H6.fog.sum())} test fog cases at +6 h). "
    f"+3 h never verifies at 06 UTC, so its test year has {int(H3.fog.sum())} fog cases, mostly Cork at night and Knock at "
    "09 UTC. This is why +3 h has fewer samples and fog cases than +6 and +12 h.",
])

story.append(P("3. Skill", H1))
rows = [["Forecast"] + [f"+{L} h {s}" for L in LEADS for s in ("val.", "test")]]
for q, lab in [("FogNet ensemble", "<b>FogNet ensemble</b>"), ("Persistence", "Persistence"),
               ("Logistic regression", "Logistic regression"), ("Dew-point rule", "Dew-point rule")]:
    rows.append([lab] + [f"{boot(L, q, sp).HSS:.3f}" for L in LEADS for sp in ("validation", "testing")])
rows.insert(2, ["FogNet single models"] + [f"{single(L, sp)[0]:.3f} ± {single(L, sp)[1]:.3f}" for L in LEADS
                                           for sp in ("validation", "testing")])
story.append(table(rows, [3.2 * cm] + [(W - 3.2 * cm) / 6] * 6))
story.append(P("Table 2. Pooled HSS (both airports, one threshold). Single models: mean ± sd of the three seeds. "
               "Persistence is scored on samples with an observation at t.", CAP))
rows = [["FogNet ensemble minus", "+3 h val.", "+3 h test", "+6 h val.", "+6 h test", "+12 h val.", "+12 h test"]]
for ref, _, _ in REFS:
    rows.append([ref] + [ci(boot(L, f"FogNet ensemble - {ref}", sp)) for L in LEADS for sp in ("validation", "testing")])
story.append(table(rows, [3.2 * cm] + [(W - 3.2 * cm) / 6] * 6))
story.append(P("Table 3. FogNet's margin over each reference on identical samples, with 95% paired interval; bold: "
               "interval excludes zero.", CAP))
story.append(figure(FIG, "Figure 1. The margins of Table 3 against lead time (error bars: 95% paired intervals).", 0.78 * W))

story.append(P("4. What can be concluded", H1))
story += bullets([
    "<b>FogNet forecasts fog at all three lead times</b> from reanalysis alone: test HSS 0.22-0.37, validation 0.28-0.42.",
    "<b>Spatial context and input history add skill beyond the airport point.</b> FogNet beats logistic regression and "
    f"the dew-point rule at +3, +6 and +12 h on test. The dew-point rule, near-saturation at t, is weak at every lead "
    f"time ({boot(3, 'Dew-point rule', 'testing').HSS:.2f}, {boot(6, 'Dew-point rule', 'testing').HSS:.2f}, "
    f"{boot(12, 'Dew-point rule', 'testing').HSS:.2f}): the current state at the airport says little about fog hours "
    "later.",
    f"<b>Persistence sets the bar at +3 h.</b> It scores {boot(3, 'Persistence', 'testing').HSS:.2f} (test) and "
    f"{boot(3, 'Persistence', 'validation').HSS:.2f} (validation), and FogNet ties it ({dp[3].HSS:+.3f} and "
    f"{dpv[3].HSS:+.3f}). Persistence decays fast (+6 h {boot(6, 'Persistence', 'testing').HSS:.2f}, +12 h "
    f"{boot(12, 'Persistence', 'testing').HSS:.2f}), and FogNet's margin grows to {dp[12].HSS:+.2f} at +12 h "
    f"(validation {dpv[12].HSS:+.2f}). FogNet never sees the observation at t; adding it as an input is the obvious "
    "way to beat persistence at +3 h.",
    "<b>Do not read the raw HSS as a curve across lead times.</b> +3 h (0.31) is lower than +6 h (0.37) on test because "
    "it is verified at other hours and on a different, Cork-dominated set of fog cases (Section 2), not because skill "
    "dips at +3 h. Comparing the same fog cases across lead times would need hourly ERA5 inputs.",
    f"<b>Training length does not matter.</b> Training all 50 epochs without early stopping changes the +3 h ensemble by "
    f"{c11b['testing'].difference:+.3f} on test and {c11b['validation'].difference:+.3f} on validation (opposite signs; "
    "as at +6 and +12 h earlier), so the paper-faithful set-up with early stopping is kept. Two further seeds (5 in "
    "total) at +3 h change the ensemble by less than 0.01.",
])
story.append(P("5. Questions for feedback", H1))
story += bullets([
    "Is the margin over persistence, logistic regression and the dew-point rule the right way to present +3/+6/+12 h, "
    "given that the label hours differ?",
    "Should +3 h go into the IGARSS paper (Table 1 and Figure 1, with a note on the label hours), or stay in the thesis?",
    "Is giving FogNet the METAR fog state at t, or using hourly ERA5 inputs, worth pursuing for the short range?",
])
story.append(P("Details for each question are in the appendix below.", B))

# ---------------- appendix ----------------
story.append(CondPageBreak(5 * cm))
story.append(P("Appendix: details for the decision", H1))
story.append(P("A1. When the fog cases occur (test year 2022)", H2))
rows = [["Label hour", "Cork: samples (fog)", "Knock: samples (fog)", "", "Label hour", "Cork: samples (fog)",
         "Knock: samples (fog)"]]
for a, b_ in zip(["00", "06", "12", "18"], ["03", "09", "15", "21"]):
    c6 = [f"{int(H6.loc[(s, a)].n)} ({int(H6.loc[(s, a)].fog)})" for s in ("EICK", "EIKN")]
    c3 = [f"{int(H3.loc[(s, b_)].n)} ({int(H3.loc[(s, b_)].fog)})" for s in ("EICK", "EIKN")]
    rows.append([f"{a} UTC"] + c6 + ["", f"{b_} UTC"] + c3)
rows.append(["<b>+6, +12 h</b>", "", f"<b>{int(H6.fog.sum())} fog</b>", "", "<b>+3 h</b>", "", f"<b>{int(H3.fog.sum())} fog</b>"])
story.append(table(rows, [2.0 * cm, 3.0 * cm, 3.0 * cm, 0.4 * cm, 2.0 * cm, 3.0 * cm, W - 13.4 * cm]))
story.append(P("Table A1. Inputs at 00/06/12/18 UTC give labels at those hours for +6 and +12 h and at 03/09/15/21 UTC "
               "for +3 h. Knock has few reports at night and its fog peaks at 06 UTC.", CAP))

story.append(P("A2. Fog cases caught and missed (test year 2022, both airports)", H2))
rows = [["Lead", "Forecast", "Fog cases", "Hits", "Misses", "False alarms", "POD", "FAR", "HSS"]]
for L in LEADS:
    for i, (q, v) in enumerate(CT[L].items()):
        a, m, f, d, h = v
        name = f"<b>{q}</b>" if q == "FogNet ensemble" else q
        rows.append([f"+{L} h" if i == 0 else "", name, str(a + m), str(a), str(m), str(f), f"{a / (a + m):.2f}",
                     f"{f / (a + f):.2f}", f"{h:.3f}"])
story.append(table(rows, [1.1 * cm, 3.4 * cm] + [(W - 4.5 * cm) / 7] * 7))
story.append(P("Table A2. POD = hits / fog cases; FAR = false alarms / fog forecasts. Persistence is scored only where "
               "an observation exists at the input time (fewer fog cases, e.g. Knock at night).", CAP))
story += bullets([
    f"At +3 h FogNet and persistence catch the same number of fog cases ({CT[3]['FogNet ensemble'][0]} and "
    f"{CT[3]['Persistence'][0]}) with about the same false alarms ({CT[3]['FogNet ensemble'][2]} and "
    f"{CT[3]['Persistence'][2]}). At +6 and +12 h persistence catches only {CT[6]['Persistence'][0]} and "
    f"{CT[12]['Persistence'][0]}, FogNet {CT[6]['FogNet ensemble'][0]} and {CT[12]['FogNet ensemble'][0]}.",
    "The point forecasts catch fewer fog cases (+3 h: logistic regression "
    f"{CT[3]['Logistic regression'][0]}, dew-point rule {CT[3]['Dew-point rule'][0]}) or match FogNet's hits only with "
    f"far more false alarms (+12 h: logistic regression {CT[12]['Logistic regression'][0]} hits with "
    f"{CT[12]['Logistic regression'][2]} false alarms, FogNet {CT[12]['FogNet ensemble'][0]} with "
    f"{CT[12]['FogNet ensemble'][2]}).",
])

story.append(P("A3. Cork and Knock separately (test year 2022, HSS)", H2))
CTS = {(L, st): contingency(L, station=st) for L in LEADS for st in ("EICK", "EIKN")}
rows = [["Forecast"] + [f"+{L} h {lab}" for L in LEADS for lab in ("Cork", "Knock")]]
for q in ["FogNet ensemble", "Persistence", "Logistic regression", "Dew-point rule"]:
    rows.append([f"<b>{q}</b>" if q == "FogNet ensemble" else q]
                + [f"{CTS[(L, st)][q][4]:.3f}" for L in LEADS for st in ("EICK", "EIKN")])
rows.append(["Fog cases (FogNet)"] + [str(CTS[(L, st)]["FogNet ensemble"][0] + CTS[(L, st)]["FogNet ensemble"][1])
                                      for L in LEADS for st in ("EICK", "EIKN")])
story.append(table(rows, [3.2 * cm] + [(W - 3.2 * cm) / 6] * 6))
story.append(P("Table A3. Each airport scored with the pooled threshold. With 25-55 fog cases per airport the intervals are "
               "wide (about ±0.15), so only large differences are meaningful.", CAP))
story += bullets([
    "The pattern holds at both airports: FogNet ties persistence at +3 h (Cork 0.31 vs 0.34, Knock 0.30 vs 0.30) and is "
    "clearly ahead at +6 and +12 h, by most at Knock (+6 h: 0.42 vs 0.18).",
])

story.append(P("A4. Options for the short range", H2))
rows = [["Option", "What it involves", "Effort", "Expected benefit"],
        ["Keep as is", "Report +3/+6/+12 h with the margins over the references (this document)", "None",
         "Honest picture: skill, ties persistence at +3 h"],
        ["Combine FogNet with the observation at t", "Logistic regression on FogNet's fog probability and the METAR "
         "fog state at t, fitted on training years; no retraining of FogNet", "Hours (CPU only)",
         "Tests directly whether FogNet adds to persistence at +3 h"],
        ["Observation at t as a FogNet input", "Extra input to the network (no longer the paper's FogNet; a variant)",
         "Code change + about 7 h training per lead (5 seeds)", "Possibly beyond persistence; departs from the benchmark"],
        ["Hourly ERA5 inputs", "Download hourly fields for 35 predictors, 2011-2022, both patches (Copernicus CDS); "
         "rebuild the input cubes", "Days of download and processing, then retraining",
         "Same fog cases at every lead time; inputs at 03/09/15/21 UTC"]]
story.append(table(rows, [3.4 * cm, 6.2 * cm, 3.6 * cm, W - 13.2 * cm]))
story.append(P("Table A4. Options with rough effort estimates (my judgement).", CAP))

story.append(P("A5. What +3 h would look like in the IGARSS paper (Table 1, test year)", H2))
p1 = {L: f"{single(L, 'testing')[0]:.3f}±{single(L, 'testing')[1]:.3f}" for L in LEADS}
rows = [["Method", "0 h", "<b>3 h</b>", "6 h", "12 h", "24 h"],
        ["Climatology", "0.000", "0.000", "0.000", "0.000", "0.000"],
        ["Persistence", "-", f"{CT[3]['Persistence'][4]:.3f}", "0.217", "0.046", "0.153"],
        ["Dew-point rule", "0.370", f"{CT[3]['Dew-point rule'][4]:.3f}", "0.126", "0.064", "0.068"],
        ["Logistic regression", "0.374", f"{CT[3]['Logistic regression'][4]:.3f}", "0.249", "0.142", "0.135"],
        ["FogNet, single model", "0.404±0.019", p1[3], "0.326±0.012", "0.205±0.051", "0.148±0.021"],
        ["FogNet, ensemble", "0.396", f"{CT[3]['FogNet ensemble'][4]:.3f}", "<b>0.369</b>", "<b>0.222</b>", "0.171"]]
for L in (6, 12):
    assert f"{CT[L]['FogNet ensemble'][4]:.3f}" in rows[-1][3 if L == 6 else 4]
story.append(KeepTogether([table(rows, [3.6 * cm] + [(W - 3.6 * cm) / 5] * 5)]))
story.append(P("Table A5. Mock-up: the paper's Table 1 with a 3 h column (bold, as in the paper: the ensemble beats the best reference with a 95% interval excluding zero; nothing is bold at 3 h, where it ties persistence). Caption "
               "addition: \"3 h labels are at 03, 09, 15 and 21 UTC, the other lead times at 00, 06, 12 and 18 UTC; "
               "Knock has few reports at night, so the 3 h samples differ.\" Cost: about 4-6 lines of the 4-page limit "
               "(table column, caption sentence and one sentence of results), with the 3 h point also added to Figure 1.",
               CAP))

story.append(P("HSS = Heidke skill score (0 = no skill, 1 = perfect). Ensemble = fog probabilities of the three seed "
               "models averaged, one threshold chosen on training data. Sources: Run_20261013_104853 (+6, +12 h), "
               "Run_20261117_163345_lead3 (+3 h, seeds 1-3), Run_20261117_233448_last_lead3 (+3 h, 50 epochs).", CAP))


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.3); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(1.5 * cm, 0.9 * cm, "FogNet on ERA5 - short-range forecasts (+3, +6, +12 h), 19 November 2026")
    c.drawRightString(A4[0] - 1.5 * cm, 0.9 * cm, f"Page {d.page}"); c.restoreState()


SimpleDocTemplate(PDF, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.2 * cm, bottomMargin=1.4 * cm,
                  title="FogNet short-range forecasts +3, +6, +12 h", author="Debjit Majumder").build(
    story, onFirstPage=footer, onLaterPages=footer)
print("PDF:", PDF)
