"""Supervisor update, 9 November 2026: Run 10, dew-point reference, permutation importance, IGARSS draft."""
import os, json
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, KeepTogether, CondPageBreak
from PIL import Image as PILImage

REPO = r"C:\Users\debji\OneDrive\Desktop\PHD WORK\Fog_Forecasting_AIMSIR"
BO = os.path.join(REPO, "base_case_output")
PDF = os.path.join(REPO, "reports", "FogNet_ERA5_update_2026-11-09.pdf")
BOOKFIG = os.path.join(REPO, "reports", "book_figures")
PAPERFIG = os.path.join(REPO, "paper", "igarss2027", "figures")
LEADS = [0, 6, 12, 24]

RE = os.path.join(BO, "Run_20261013_104853_re_evaluated")
LS = pd.read_csv(os.path.join(RE, "lead_summary.csv"))
C10 = pd.read_csv(os.path.join(BO, "Run_20261105_124700_last", "comparison_vs_Run_20261013_104853.csv"))
C9 = pd.read_csv(os.path.join(BO, "Run_20261030_185302_last", "comparison_vs_Run_20261013_104853.csv"))
PI = pd.concat([pd.read_csv(os.path.join(RE, f, "importance_summary.csv"))
                for f in ["permutation_importance_12h", "permutation_importance"]], ignore_index=True)
PI = PI[PI.window == 0]
DPD = {L: json.load(open(os.path.join(RE, f"lead_{L}h_w0", "reference_thresholds.json")))["Dew-point rule"] for L in LEADS}


def row(method, L, w, split, boot=False):
    d = LS[(LS.method == method) & (LS.lead == L) & (LS.window == w) & (LS.split == split) & (LS.station == "all")
           & LS.thresholds.isin(["global", "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None


def ci(v, lo, hi):
    s = f"{v:+.3f} [{lo:+.2f}, {hi:+.2f}]"
    return f"<b>{s}</b>" if lo > 0 or hi < 0 else s


def cmp(c, L, w, split, q):
    d = c[(c.lead == L) & (c.window == f"w{w}") & (c.split == split) & (c.quantity == q) & (c.thresholds == "global")]
    return d.iloc[0]


def pi(var, L, split="testing", model="ensemble", col="drop_mean"):
    return PI[(PI.variable == var) & (PI.lead == L) & (PI.split == split) & (PI.model == model)][col].iloc[0]


# sanity: unshuffled ensemble HSS reproduces the bootstrap score
for L in LEADS:
    for sp in ["validation", "testing"]:
        assert abs(PI[(PI.lead == L) & (PI.split == sp) & (PI.model == "ensemble")].HSS_base.iloc[0]
                   - row("FogNet ensemble", L, 0, sp, True).HSS_mean) < 0.0015

# ---------------- document ----------------
ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1d3d5c")
T = ParagraphStyle("T", parent=ss["Title"], fontSize=17, leading=21, textColor=NAVY, spaceAfter=2)
SUB = ParagraphStyle("SUB", parent=ss["BodyText"], fontSize=9.5, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=8)
H1 = ParagraphStyle("H1", parent=ss["Heading2"], fontSize=12.5, textColor=NAVY, spaceBefore=8, spaceAfter=3)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.3, leading=12.6, spaceAfter=3)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=1.5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, leading=10.2, textColor=colors.HexColor("#555555"), spaceAfter=6)
CELL = ParagraphStyle("CELL", parent=B, fontSize=7.8, leading=9.6, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
W = A4[0] - 3.2 * cm


def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [Paragraph(t, BUL, bulletText="•") for t in items]


def box(text, bg="#eef3f9", border="#2a6fb0"):
    st = ParagraphStyle("box", parent=B, backColor=colors.HexColor(bg), borderColor=colors.HexColor(border), borderWidth=0.9,
                        borderPadding=6, spaceBefore=4, spaceAfter=10)
    return Paragraph(text, st)


def table(rows, widths, shade=True):
    data = [[Paragraph(str(c), CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c7ccd1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf3"))]
    if shade:
        for i in range(2, len(rows), 2):
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fa")))
    t.setStyle(TableStyle(st)); return t


def figure(path, caption, max_h=8 * cm, max_w=W):
    w, h = PILImage.open(path).size
    width = min(max_w, max_h * w / h)
    return KeepTogether([Image(path, width=width, height=width * h / w), P(caption, CAP)])


n10s = C10[(C10.thresholds == "global") & (C10.quantity == "mean of seeds")]
n10e = C10[(C10.thresholds == "global") & (C10.quantity == "ensemble")]
ens = {L: row("FogNet ensemble", L, 0, "testing", True).HSS_mean for L in LEADS}

story = [P("FogNet on ERA5: a physical reference, what the models use, and the IGARSS draft", T),
         P("Work since 2 November &nbsp;·&nbsp; Debjit Majumder &nbsp;·&nbsp; supervisor meeting, 9 November 2026", SUB)]

story.append(box(
    "<b>Summary.</b><br/>"
    "• <b>Run 10</b> (no early stopping, ±3 h labels) replicates Run 9: single models gain slightly "
    f"({int((n10s.difference >= 0).sum())} of {len(n10s)} differences ≥ 0), the seed ensemble does not "
    f"({int((n10e.difference > 0).sum())} of {len(n10e)} positive). <b>Training-procedure experiments are closed</b>; the "
    "IGARSS model is the paper-faithful FogNet with a 3-seed ensemble (Run 7).<br/>"
    "• <b>New physical baseline - the forecaster's dew-point check</b>: 'fog if the air at the airport is almost saturated "
    "and the wind is light'. It is nearly as good as FogNet at saying whether there is fog <i>now</i> (HSS 0.37 vs 0.40) but "
    "fails at saying whether there will be fog in 6-12 h (0.13, 0.06), where FogNet keeps 0.37 and 0.22 (Section 2).<br/>"
    "• <b>What FogNet uses</b> (scramble one input, see how much worse the model gets): for fog now it uses the present "
    "near-surface saturation; for fog later it also uses the weather 12 h earlier; wind is used by every model (Section 3).<br/>"
    "• <b>IGARSS 2027 full first draft</b> written (4 pages, no subsections, 1 table, 2 figures). Needs supervisor input on "
    "authors, citations, funding and AI disclosure (Section 5). Portal opens tomorrow (10 Nov); deadline 11 January 2027."))

# 1. Run 10
story.append(P("1. Run 10: no early stopping with the ±3 h labels", H1))
story.append(P("Run 9 (2 November) showed a small single-model gain from training all 50 epochs with exact-time labels. Run 10 "
               "repeated it with the ±3 h labels (12 models, 61 h on the MIG slice) to see whether the effect replicates on a "
               "second set of targets. Everything else is identical to Run 7."))
rows = [["Lead", "Single: val", "Single: test", "Ensemble: val", "Ensemble: test"]]
for L in LEADS:
    rows.append([f"{L} h"] + [ci(r.difference, r.ci_low, r.ci_high) for r in
                              [cmp(C10, L, 3, "validation", "mean of seeds"), cmp(C10, L, 3, "testing", "mean of seeds"),
                               cmp(C10, L, 3, "validation", "ensemble"), cmp(C10, L, 3, "testing", "ensemble")]])
story.append(table(rows, [1.2 * cm] + [(W - 1.2 * cm) / 4] * 4))
story.append(P("Table 1. HSS difference Run 10 minus Run 7 (±3 h labels, single threshold), 95% paired day-block bootstrap "
               "interval; bold: excludes zero.", CAP))
story.append(figure(os.path.join(BOOKFIG, "r10_differences.png"), "Figure 1. No early stopping minus Run 7 for both label "
                    "definitions (Run 9: exact-time labels; Run 10: ±3 h labels), test and validation.", max_h=6.8 * cm))
story += bullets([
    "Single models: every difference is zero or positive, as in Run 9, but smaller (test +0.001 to +0.024); only 6 h "
    "validation excludes zero. Seed spread shrinks (test sd at 12 h 0.010 to 0.003).",
    "Ensemble: differences scatter around zero (test 6 h -0.020, 12 h -0.028, intervals include zero). Longer training "
    "removes seed variance, which averaging three seeds already does.",
    "The main result holds: the Run 10 ensemble beats logistic regression and persistence at 12 h on test (+0.118 [+0.06, "
    "+0.18]; +0.166 [+0.07, +0.25]); 0 h and 24 h tie, as in every run.",
    "<b>Decision:</b> longer training is not adopted. Runs 8a, 8b, 9 and 10 go into the paper as one robustness sentence.",
])

# 2. Dew-point rule
story.append(CondPageBreak(9 * cm))
story.append(P("2. A physical reference: the dew-point-depression rule", H1))

# ---- real worked examples from the test year (Cork), computed from the saved predictions ----
def preds(L):
    r = pd.read_csv(os.path.join(RE, f"lead_{L}h_w0", "reference_predictions.csv"))
    e = pd.read_csv(os.path.join(RE, f"lead_{L}h_w0", "ensemble_predictions.csv"))
    m = r.merge(e[["Station", "InputDate", "Date", "P_fog"]], on=["Station", "InputDate", "Date"])
    m = m[m.split == "testing"].copy()
    m["dpd"] = np.where(m.DPD_P_nonfog < 0.9999, -2 * np.log(np.clip(1 - m.DPD_P_nonfog, 1e-12, 1)), np.nan)
    m["rule"] = m.dpd <= DPD[L]["depression_K_global"]
    et = json.load(open(os.path.join(RE, f"lead_{L}h_w0", "ensemble_thresholds.json")))["threshold"]
    m["fn"] = m.P_fog >= 1 - et
    return m, 1 - et


M0, FT0 = preds(0)
M6, FT6 = preds(6)


def case(m, inp):
    return m[(m.Station == "EICK") & (m.InputDate == inp)].iloc[0]


a0, a6 = case(M0, 2022020706), case(M6, 2022020706)
b0, b6 = case(M0, 2022012800), case(M6, 2022012800)
assert a0.VIS_Cat == 0 and a0.rule and a6.VIS_Cat == 1 and a6.rule and not a6.fn
assert b6.VIS_Cat == 0 and not b6.rule and b6.fn and b0.VIS_Cat == 1


def counts(m, k):
    o = m.VIS_Cat == 0
    return int((m[k] & o).sum()), int((~m[k] & o).sum()), int((m[k] & ~o).sum())


story.append(P("<b>What it is.</b> Fog is air at the ground that is saturated with water vapour. The <i>dew-point "
               "depression</i> is the air temperature minus the dew-point temperature at 2 m. When it is large the air is dry; "
               "when it is near 0 K the air is saturated and fog can exist. It is the first thing a forecaster checks. The rule "
               "turns it into a forecast:"))
story.append(box("<b>Forecast fog if</b> &nbsp; (2 m temperature − 2 m dew point) ≤ <b>threshold</b> &nbsp; <b>and</b> &nbsp; "
                 "10 m wind &lt; 15 kt<br/>"
                 "Both values are read from ERA5 at the airport's grid point at the time the forecast is made (the input time t). "
                 "For a forecast 6 h ahead, the same check at time t is used as the forecast for t + 6 h.",
                 bg="#f4f1fa", border="#7d3c98"))
story.append(P("<b>How the threshold is chosen.</b> On the training years only (never the test year) every threshold from 0 K "
               "upwards is tried, and the one with the best HSS is kept, exactly as for FogNet's probability threshold. Result: "
               f"{DPD[0]['depression_K_global']:.2f} K for diagnosis (0 h) and {DPD[6]['depression_K_global']:.2f} K for 6 h, i.e. "
               "'almost saturated', which is physically what we would expect. The wind limit is the same 15 kt used to define a "
               "fog label."))
story.append(P("<b>Why add it?</b> Logistic regression and persistence are statistical baselines. A reviewer will ask: does a "
               "deep network do better than the forecaster's simplest physical check? This rule answers that."))

story.append(P("<b>Two real days from the test year at Cork</b>", B))
story.append(table([
    ["", "Day A: 7 Feb 2022, 06 UTC", "Day B: 28 Jan 2022, 00 UTC"],
    ["ERA5 dew-point depression at the input time", f"{a0.dpd:.2f} K (saturated)", f"{b6.dpd:.2f} K (not saturated)"],
    ["Rule at 0 h: is there fog now?", "fog - <b>correct</b> (fog observed at 06 UTC)",
     "no fog - <b>correct</b> (no fog at 00 UTC)"],
    ["Rule at 6 h: will there be fog in 6 h?", "fog (still saturated now) - <b>wrong</b>, the fog had cleared by 12 UTC",
     f"no fog ({b6.dpd:.2f} K is above {DPD[6]['depression_K_global']:.2f} K) - <b>wrong</b>, fog formed by 06 UTC"],
    ["FogNet ensemble at 6 h", f"fog probability {a6.P_fog:.2f}, below its threshold {FT6:.2f}: no fog - <b>correct</b>",
     f"fog probability {b6.P_fog:.2f}, above its threshold {FT6:.2f}: fog - <b>correct</b>"],
], [4.6 * cm, (W - 4.6 * cm) / 2, (W - 4.6 * cm) / 2], shade=False))
story.append(P("Table 2. The rule can only say 'the air is saturated now'. On day A the morning fog burned off by midday; on day B "
               "the air was still 1.4 K from saturation at midnight and cooled into fog by dawn. Neither change is visible in the "
               "present state at the airport; FogNet, which sees the 384 km area and the previous 12 h, got both right. "
               "(FogNet's fog thresholds look low because fog is rare - about 6% of samples; they are chosen on training data.)",
               CAP))

h0r, m0r, f0r = counts(M0, "rule"); h0f, m0f, f0f = counts(M0, "fn")
h6r, m6r, f6r = counts(M6, "rule"); h6f, m6f, f6f = counts(M6, "fn")
nfog = int((M6.VIS_Cat == 0).sum())
story.append(P(f"<b>Over the whole test year</b> (2022, {nfog} fog cases at Cork and Knock):", B))
story.append(table([
    ["", "Fog cases caught", "Fog cases missed", "False alarms", "HSS"],
    ["0 h - dew-point rule", h0r, m0r, f0r, f"{row('Dew-point rule', 0, 0, 'testing').HSS_mean:.2f}"],
    ["0 h - FogNet ensemble", h0f, m0f, f0f, f"{ens[0]:.2f}"],
    ["6 h - dew-point rule", h6r, m6r, f6r, f"{row('Dew-point rule', 6, 0, 'testing').HSS_mean:.2f}"],
    ["6 h - FogNet ensemble", h6f, m6f, f6f, f"{ens[6]:.2f}"],
], [5.0 * cm] + [(W - 5.0 * cm) / 4] * 4))
story.append(P(f"Table 3. At 0 h the two are similar. At 6 h the rule raises {f6r} false alarms (saturated now, clear later) and "
               f"still misses {m6r} of {nfog} fog cases; FogNet catches more fog with far fewer false alarms. HSS rewards correct "
               "fog and no-fog forecasts beyond what chance would give (0 = no skill, 1 = perfect).", CAP))

rows = [["Lead", "Threshold", "Persist.", "Dew-point rule", "Log. regr.", "FogNet single", "FogNet ens.", "Ens. − rule"]]
for L in LEADS:
    pe = row("Persistence", L, 0, "testing"); f = row("FogNet", L, 0, "testing")
    d = row("FogNet ensemble - Dew-point rule", L, 0, "testing", True)
    rows.append([f"{L} h", f"{DPD[L]['depression_K_global']:.2f} K", "-" if pe is None else f"{pe.HSS_mean:.3f}",
                 f"{row('Dew-point rule', L, 0, 'testing').HSS_mean:.3f}",
                 f"{row('Logistic regression', L, 0, 'testing').HSS_mean:.3f}",
                 f"{f.HSS_mean:.3f}±{f.HSS_std:.3f}", f"<b>{ens[L]:.3f}</b>", ci(d.HSS_mean, d.HSS_ci_low, d.HSS_ci_high)])
story.append(table(rows, [1.0 * cm, 1.6 * cm, 1.5 * cm, 1.9 * cm, 1.6 * cm, 2.3 * cm, 1.7 * cm, W - 11.6 * cm]))
story.append(P("Table 4. Test HSS 2022 of all methods (this is Table 1 of the paper). Last column: how much better the FogNet "
               "ensemble is than the rule, with a 95% bootstrap interval; bold = the interval excludes zero, i.e. the difference "
               "is not an accident of the particular days in the test year.", CAP))
story.append(figure(os.path.join(PAPERFIG, "hss_vs_lead.png"), "Figure 2. Paper Figure 1: test HSS against lead time for "
                    "(a) exact-time and (b) ±3 h labels. The purple dash-dot line is the dew-point rule. Shaded: 95% interval "
                    "of the FogNet ensemble.", max_h=5.6 * cm))
story.append(box("<b>Take-home message.</b> Saturation at the airport right now tells you whether there is fog right now (the rule "
                 "is almost as good as FogNet at 0 h). It does not tell you whether there will be fog in 6-12 h; for that, FogNet "
                 "uses the surrounding area and the previous 12 h, and its lead over the rule (+0.24 HSS at 6 h, +0.16 at 12 h) is "
                 "the clearest result of the study. At 24 h the daily cycle dominates and persistence is the strongest reference."))

# 3. Permutation importance
story.append(CondPageBreak(9 * cm))
story.append(P("3. What does FogNet actually use? Permutation importance", H1))
story.append(P("<b>The question.</b> FogNet receives 35 weather variables in five groups (wind, humidity on pressure levels, "
               "temperature/humidity profile, near-surface moisture, sea surface), each at three times (t − 12 h, t − 6 h and "
               "t). Which of these does the trained model rely on?"))
story.append(P("<b>The idea in one sentence:</b> take one input away from the model and see how much worse it gets. We cannot "
               "simply delete an input (the network expects it), so instead we <b>scramble</b> it: the model gets that input "
               "from a <i>different, randomly chosen day</i>, while everything else stays correct."))
story.append(P("<b>Example: is wind important for the 6 h forecast?</b>", B))
story.append(table([
    ["Test sample", "Wind maps given to FogNet", "All other inputs"],
    ["Cork, 7 Feb 2022 06 UTC", "Cork, 19 Aug 2022 18 UTC (another day)", "correct (7 Feb)"],
    ["Cork, 28 Jan 2022 00 UTC", "Cork, 3 Nov 2022 12 UTC (another day)", "correct (28 Jan)"],
    ["Knock, 2 Mar 2022 12 UTC", "Knock, 14 May 2022 00 UTC (another day)", "correct (2 Mar)"],
    ["... every test sample", "wind of a random other sample from the same station", "correct"],
], [4.4 * cm, 7.4 * cm, W - 11.8 * cm], shade=False))
story.append(P("Table 5. Illustration of one scramble (the dates in the second column are examples). The scrambled wind is still "
               "realistic Cork or Knock wind - it just belongs to the wrong day, so it says nothing about this day's fog.", CAP))
story += bullets([
    f"Step 1: score the trained model normally on the test year: HSS {ens[6]:.3f} at 6 h.",
    f"Step 2: scramble the wind (all 10 wind variables, all three times) and score again: HSS {ens[6] - pi('G1 wind', 6):.3f}.",
    f"Step 3: importance = the drop = {pi('G1 wind', 6):.3f}. A large drop means the model needed the wind.",
    f"Compare: scrambling humidity on pressure levels gives HSS {ens[6] - pi('G2 humidity (levels)', 6):.3f}, a drop of only "
    f"{pi('G2 humidity (levels)', 6):.3f}: the model hardly uses it.",
    "Repeat for each group, and also for each input time (e.g. give every sample the t − 12 h maps of another day, all 35 "
    "variables, keeping t − 6 h and t correct). Each scramble is done 5 times with different random orders and averaged. "
    "Nothing is retrained: it is the same trained model, so this tells us what <i>this</i> model uses.",
])

GROUPS = ["G1 wind", "G2 humidity (levels)", "G3 thermodynamic profile", "G4 moisture / microphysics", "G5 sea surface"]
TIMES = ["input time t-12 h", "input time t-6 h", "input time t"]
NICE = {"G1 wind": "Wind (G1)", "G2 humidity (levels)": "Humidity on pressure levels (G2)",
        "G3 thermodynamic profile": "Temperature/humidity profile (G3)",
        "G4 moisture / microphysics": "Near-surface moisture (G4)", "G5 sea surface": "Sea surface (G5)",
        "input time t-12 h": "All inputs at t − 12 h", "input time t-6 h": "All inputs at t − 6 h",
        "input time t": "All inputs at t (now)"}
rows = [["Scrambled input"] + [f"{L} h" for L in LEADS]]
rows.append(["<i>Normal HSS (nothing scrambled)</i>"] + [f"{ens[L]:.2f}" for L in LEADS])
for v in GROUPS + TIMES:
    cells = []
    for L in LEADS:
        m = pi(v, L)
        cells.append(f"<b>{m:+.2f}</b>" if m >= 0.1 else ("0.00" if abs(m) < 0.005 else f"{m:+.2f}"))
    rows.append([NICE[v]] + cells)
story.append(KeepTogether([table(rows, [6.0 * cm] + [(W - 6.0 * cm) / 4] * 4), P("Table 6. Drop in the FogNet ensemble's test HSS when one input is scrambled (bold: drop ≥ 0.10). Read down a "
               f"column: e.g. at 0 h, scrambling the profile (G3) takes the HSS from {ens[0]:.2f} to about "
               f"{ens[0] - pi('G3 thermodynamic profile', 0):.2f}. Values within about ±0.02 are noise. The validation years show "
               "the same pattern.", CAP)]))
story.append(figure(os.path.join(PAPERFIG, "importance.png"), "Figure 3. Paper Figure 2: the drops of Table 6 against lead "
                    "time. The dotted line is the normal HSS, i.e. the drop if the model lost all its skill.", max_h=6.3 * cm,
                    max_w=0.62 * W))
story.append(P("<b>What it shows</b>", B))
story += bullets([
    f"<b>For diagnosis (0 h), FogNet looks at the present.</b> Scrambling the inputs at t removes almost all skill "
    f"({ens[0]:.2f} to {ens[0] - pi('input time t', 0):.2f}); scrambling the inputs 12 h earlier changes nothing.",
    f"<b>For forecasts (6-24 h), it also looks back.</b> Scrambling the t − 12 h inputs now hurts: at 12 h the HSS falls from "
    f"{ens[12]:.2f} to {ens[12] - pi('input time t-12 h', 12):.2f}. The model uses how the weather has been changing over the "
    "last 12 h, not just the current state - exactly what the dew-point rule lacks.",
    "<b>Saturation near the ground drives the diagnosis</b> - the same information as the dew-point rule. At 0 h the biggest "
    "group drops are the temperature/humidity profile (G3) and near-surface moisture (G4).",
    "<b>Wind is the one group that every model uses</b> at 0, 6 and 12 h, in both validation and test, consistent with wind "
    "bringing in moist air and stirring the lowest air layer, which prevents or clears fog.",
])
story.append(P("<b>One subtlety: overlapping inputs.</b> G3 contains 2 m temperature, 2 m dew point and 2 m relative humidity; "
               "G4 contains the 2 m dew-point depression and 2 m specific humidity. They carry nearly the same information, like "
               "two witnesses who saw the same event. Each of the three trained models (seeds) listened to one witness:", B))
story.append(table([
    ["0 h, test year", "Seed 1", "Seed 2", "Seed 3"],
    ["Drop when G3 (profile) is scrambled"]
    + [f"{pi('G3 thermodynamic profile', 0, model=s):+.2f}" for s in ["seed_1", "seed_2", "seed_3"]],
    ["Drop when G4 (near-surface moisture) is scrambled"]
    + [f"{pi('G4 moisture / microphysics', 0, model=s):+.2f}" for s in ["seed_1", "seed_2", "seed_3"]],
], [7.0 * cm] + [(W - 7.0 * cm) / 3] * 3))
story.append(P("Table 7. Seed 1 relies on G4 and ignores G3; seeds 2 and 3 do the opposite. So both 'G3 is unimportant' and "
               "'G4 is unimportant' would be wrong - the models need near-surface saturation and take it from either group. "
               "Because of this, we only report findings that hold for every seed (wind; the inputs at t; the inputs at "
               "t − 12 h for forecasts). The sea surface, for example, matters for some seeds only and is not claimed.", CAP))

# 4. IGARSS draft
story.append(CondPageBreak(8 * cm))
story.append(P("4. IGARSS 2027 draft", H1))
story += bullets([
    "Full first draft in paper/igarss2027/main.tex (IEEE conference format). As requested, no subsections: Introduction, "
    "Data, Method, Results, Discussion, Conclusion.",
    "<b>Story:</b> FogNet driven by ERA5 at the issue time (a benchmark for NWP-driven models); honest comparison with "
    "statistical and physical references on identical samples, training thresholds, seed ensembles and paired bootstrap "
    "intervals; local state diagnoses, spatial context and history forecast; 24 h limited by the diurnal cycle.",
    "<b>Content:</b> Table 1 (test HSS of all methods, Table 2 above), Figure 1 (HSS vs lead, both label definitions), Figure "
    "2 (permutation importance), one robustness paragraph on the training variants.",
    "<b>Length:</b> about 2,500 words of body text plus 1 table and 2 figures; to be compiled on Overleaf to confirm it fits "
    "4 pages (references excluded). If it is over, the training-variants paragraph is the first to shorten.",
    "<b>Honest assessment:</b> the architecture is not ours, so the contribution is the evaluation: reanalysis-driven "
    "predictability, careful references (incl. the dew-point rule), and what the model uses. That is a reasonable IGARSS "
    "paper; it should not be sold as a new method.",
])

# 5. Questions
story.append(P("5. Decisions needed from you", H1))
story += bullets([
    "<b>Author list and order</b>, affiliations (school name), and whether a Met Éireann co-author is included.",
    "<b>Met Éireann fog climatology reference</b> for Cork and Knock in the introduction (which report or dataset to cite?).",
    "<b>Funding statement</b> and grant number for the acknowledgements.",
    "<b>AI-assistance disclosure.</b> IEEE requires disclosure of AI-generated text; an AI assistant was used for code and for "
    "drafting parts of the text. A sentence is drafted in the acknowledgements; please confirm the wording.",
    "Is the framing (evaluation study, benchmark for NWP-driven models) the one you want, or should the paper lead with the "
    "explainability results?",
])

# 6. Next steps
story.append(P("6. Proposed next steps", H1))
story += bullets([
    "<b>This week:</b> revise the draft with your comments; compile and fix the page budget; prepare the submission account "
    "(portal opens 10 November).",
    "<b>Next experiment - more training years:</b> define a fog label from visibility, wind and dew-point depression, check it "
    "against the present-weather rule on 2011-2022, then add 1990-2010 (Cork; Knock where reports exist). This is the next "
    "lever for skill now that training procedure is closed.",
    "<b>Optional before the deadline:</b> composite saliency maps for the 6-12 h forecasts (which regions of the patch matter); "
    "leave-one-year-out evaluation if computing time allows (narrower intervals than one test year).",
    "<b>Later (journal):</b> NWP inputs (UWC-W re-forecasts, DINI/HARMONIE archive), more stations when data allow.",
])
story.append(P("Definitions: HSS = Heidke skill score (0 = no skill, 1 = perfect). Single = mean of the three seed models, each "
               "with its own training threshold. Ensemble = the three models' fog probabilities averaged, one threshold chosen "
               "on training data. Paired day-block bootstrap = days resampled 2000 times, all forecasts scored on the same "
               "days. Full details: research log (reports/FogNet_ERA5_Research_Log.pdf), Chapters 13 and 16.", CAP))


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(1.6 * cm, 1.0 * cm, "FogNet on ERA5 - update for the supervisor meeting (9 November 2026)")
    c.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Page {d.page}"); c.restoreState()


SimpleDocTemplate(PDF, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm, bottomMargin=1.6 * cm,
                  title="FogNet on ERA5 - update 9 November 2026", author="Debjit Majumder").build(
    story, onFirstPage=footer, onLaterPages=footer)
print("PDF:", PDF)
