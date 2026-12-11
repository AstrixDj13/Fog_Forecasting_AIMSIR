"""Supervisor update, 7 December 2026: work since 9 November (short range, observation combination,
IGARSS paper 1 finished, paper 2 drafted, new XAI analyses, workbench cuDNN problem). Two pages."""
import os

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

REPO = r"C:\Users\debji\OneDrive\Desktop\PHD WORK\Fog_Forecasting_AIMSIR"
PDF = os.path.join(REPO, "reports", "FogNet_ERA5_update_2026-12-07.pdf")
FIG = os.path.join(REPO, "paper", "igarss2027", "figures", "hss_vs_lead.png")

ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1d3d5c")
T = ParagraphStyle("T", parent=ss["Title"], fontSize=15.5, leading=19, textColor=NAVY, spaceAfter=1)
SUB = ParagraphStyle("SUB", parent=ss["BodyText"], fontSize=9, alignment=1, textColor=colors.HexColor("#555555"), spaceAfter=5)
H1 = ParagraphStyle("H1", parent=ss["Heading2"], fontSize=11.5, textColor=NAVY, spaceBefore=5, spaceAfter=2)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.9, leading=11.6, spaceAfter=2)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=11, bulletIndent=2, spaceAfter=1)
CAP = ParagraphStyle("CAP", parent=B, fontSize=7.6, leading=9.4, textColor=colors.HexColor("#555555"), spaceAfter=3)
CELL = ParagraphStyle("CELL", parent=B, fontSize=7.8, leading=9.4, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
W = A4[0] - 3.0 * cm


def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [Paragraph(t, BUL, bulletText="•") for t in items]


def box(text, bg="#eef3f9", border="#2a6fb0"):
    st = ParagraphStyle("box", parent=B, backColor=colors.HexColor(bg), borderColor=colors.HexColor(border),
                        borderWidth=0.9, borderPadding=5, spaceBefore=3, spaceAfter=8)
    return Paragraph(text, st)


def table(rows, widths):
    data = [[Paragraph(str(c), CELLB if i == 0 or j == 0 else CELL) for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c7ccd1")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf3")),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t


story = [P("FogNet on ERA5: short range, two IGARSS papers, and what comes next", T),
         P("Work since 9 November &nbsp;·&nbsp; Debjit Majumder &nbsp;·&nbsp; PhD meeting, 7 December 2026", SUB)]

story.append(box(
    "<b>Summary.</b><br/>"
    "• <b>+3 h lead time added</b> (labels from METAR at 03/09/15/21 UTC, built from the existing ERA5 cubes). FogNet has "
    "skill at +3, +6 and +12 h (test HSS 0.31, 0.37, 0.22) and beats the station-only references at all three; persistence "
    "is the bar at +3 h (0.32), FogNet's margin over it grows to +0.12 at +12 h.<br/>"
    "• <b>Kyle's experiment: FogNet + fog observation at the issue time</b> (note for Kyle Lee, Met Éireann): helps at +3 h on validation (0.41 → 0.49) "
    "but not on the 2022 test year; left out of the paper as future work.<br/>"
    "• <b>IGARSS paper 1 finished</b> (4 pages, third person): Irish-context method section with a domain map and fog "
    "climatology, performance diagram, per-airport table, +3 h included.<br/>"
    "• <b>IGARSS paper 2 drafted</b>: permutation importance of FogNet's five predictor groups and three input times. "
    "Three new analyses for it are scripted (per airport, land/sea split of the sea-surface group, spatial maps).<br/>"
    "• <b>The GPU workbench is currently broken</b> (cuDNN fails on every convolution). The cause was found (a second, "
    "CUDA 13 set of libraries pulled in by the pod's package index); the repair is in progress (Section 6)."))

# 1. Short range
story.append(P("1. Short-range forecasts: +3, +6, +12 h (17–19 Nov; two-page summary sent to Kyle Lee)", H1))
story += bullets([
    "ERA5 is 6-hourly, so a +3 h lead needs labels between the input times. Labels at t + 3 h were built from METAR "
    "(±30 min, visibility &lt; 1000 m, wind &lt; 15 kt) directly from the existing cubes, without new S3 downloads; "
    "persistence now comes from the 0 h labels.",
    "Test (validation) HSS of the ensemble: +3 h 0.31 (0.42), +6 h 0.37 (0.34), +12 h 0.22 (0.28). Margin over logistic "
    "regression and the dew-point rule excludes zero on test at every lead. Over persistence: +0.01 at +3 h, +0.07 at +6 h, "
    "+0.12 [+0.00, +0.23] at +12 h.",
    "Caveat recorded in the paper: +3 h verifies at other hours (Cork-dominated night fog, Knock closed at night), so raw "
    "HSS across lead times describes different fog cases; only the margins over the references are comparable. Five seeds and "
    "training without early stopping at +3 h change the ensemble by less than its uncertainty."])

# 2. Combination
story.append(P("2. Kyle's experiment: FogNet combined with the observation at the issue time (1 Dec)", H1))
story += bullets([
    "Kyle's question after the short-range summary: persistence is hard to beat at +3 h, so does adding the fog "
    "observed at the airport at the issue time to FogNet beat both? Answered in a one-page note sent to him on 1 December.",
    "Logistic regression on FogNet's ensemble log-odds and the METAR fog state at t, fitted on training years (FogNet not "
    "retrained). +3 h: validation 0.41 → 0.49 (+0.08 [+0.03, +0.13]); test 0.33 → 0.31 (−0.02 [−0.10, +0.07], 54 fog cases). "
    "+6 and +12 h: no gain; the observation's weight falls from 1.6 to 0.5 with lead time.",
    "Decision taken: FogNet alone in the paper; a leave-one-year-out evaluation (needs retraining) would settle the +3 h gain."])

# 3. Paper 1
story.append(P("3. IGARSS paper 1: finished (\"Short-Range Fog Forecasting at Irish Airports from ERA5 Reanalysis\")", H1))
story += bullets([
    "Changes since the 9 November draft: +3 h lead; method section re-titled <i>FogNet forecasting framework in the Irish "
    "context</i> with a Lambert map of the two 32×32 input patches and monthly/hourly fog climatology of both airports (Fig. 1); "
    "performance diagram showing the gain comes from fewer false alarms (Fig. 3); per-airport table (Knock 6 h 0.42 is the "
    "clearest win); permutation importance moved out to paper 2 as agreed; whole text converted to third person "
    "(Michela's comments); fits 4 pages with references on page 5.",
    "Overleaf zip: <font face='Courier'>paper/igarss2027_overleaf.zip</font>."])
story.append(table([
    ["Test 2022 HSS", "0 h", "+3 h", "+6 h", "+12 h", "+24 h"],
    ["FogNet ensemble", "0.396", "0.306", "<b>0.369</b>", "<b>0.222</b>", "0.171"],
    ["Best reference", "0.374 (log. reg.)", "0.318 (persist.)", "0.249 (log. reg.)", "0.142 (log. reg.)", "0.153 (persist.)"],
], [3.1 * cm] + [(W - 3.1 * cm) / 5] * 5))
story.append(P("Table 1. From paper 1, Table 1 (both airports pooled, thresholds from training). Bold: 95% bootstrap interval of "
               "the margin over the best reference excludes zero.", CAP))
w, h = PILImage.open(FIG).size
fw = 12.5 * cm
story.append(KeepTogether([Image(FIG, width=fw, height=fw * h / w),
                           P("Figure 1. Paper 1, Fig. 2: HSS against lead time on validation and test years.", CAP)]))

# 4. Paper 2
story.append(P("4. IGARSS paper 2: drafted (\"What Drives Deep-Learning Fog Forecasts at Irish Airports?\")", H1))
story += bullets([
    "Same template as paper 1. Each predictor group (wind, humidity on levels, thermodynamic profile, moisture/microphysics, "
    "sea surface) and each input time is shuffled within station for each of the 3 seeds and the ensemble, 5 repeats, "
    "validation and test. 4 figures (scheme, heatmap, per-seed bars, input times), 2 tables. Zip: "
    "<font face='Courier'>paper/igarss2027importancegroup_overleaf.zip</font>.",
    "Findings: (i) the inputs at the issue time carry nearly all the skill (shuffled, HSS ≤ 0.02); (ii) the state 12 h earlier "
    "is unused at 0 h but costs about 0.20 at 6 h, and the time drops are non-additive (sum 0.77 vs HSS 0.37), so the model "
    "uses the evolution; (iii) wind is the only group every seed relies on up to 12 h (smallest drop over seeds 0.13 at 6 h); "
    "(iv) at 0 h seed 1 relies on moisture/microphysics (0.40) and seeds 2–3 on the thermodynamic profile (0.34–0.36): "
    "equally skilful models use different, redundant groups, so one model's importance is not a property of the physics; "
    "(v) the 'sea surface' group is ERA5 skin temperature, i.e. land temperature over land; (vi) validation and test agree "
    "(r = 0.96 over 128 values).",
    "To check: page fit on Overleaf; references cited from memory (McGovern, Breiman, Fisher, Strobl)."])

# 5. New analyses
story.append(P("5. New analyses for paper 2 (script ready, not yet run)", H1))
story += bullets([
    "<font face='Courier'>xai_station_spatial.py</font> (tested end to end on synthetic data): importance <b>per airport</b>; "
    "the sea-surface group shuffled over <b>sea cells only and land cells only</b> (mask from the 12 h change of skin "
    "temperature: Cork patch 31 % land, Knock 49 %); <b>spatial maps</b> of where the evidence for fog lies "
    "(occlusion and integrated gradients, fog vs non-fog cases, per seed, with the agreement between seeds).",
    "Later, after IGARSS: retraining without each group (value rather than reliance), more seeds, per-variable importance."])

# 6. Workbench
story.append(P("6. GPU workbench: cuDNN failure (6–7 Dec)", H1))
story += bullets([
    "<b>Symptom</b>: <font face='Courier'>CUDNN_STATUS_NOT_INITIALIZED</font> on the first convolution, also for a one-layer "
    "test, with the GPU slice idle (15 MiB of 10 GB used). So it affects training and all earlier scripts, not just the new one.",
    "<b>Cause</b>: the pod's pip installs from a Red Hat <i>CUDA 13</i> package index, so a full CUDA 13 set of NVIDIA "
    "libraries (incl. cuDNN 9.24) was installed alongside the CUDA 12 set that PyTorch 2.11+cu128 uses. The node's driver "
    "(575, CUDA ≤ 12.9) cannot run CUDA 13.",
    "<b>Status</b>: the CUDA 13 packages were removed, but some share files with their CUDA 12 counterparts (e.g. nvshmem), "
    "so PyTorch no longer imports. Fix: reinstall the exact CUDA 12 packages from PyPI "
    "(<font face='Courier'>--index-url https://pypi.org/simple</font>), or from uploaded wheels if the pod cannot reach PyPI. "
    "The new script also falls back to PyTorch's own convolutions if cuDNN fails.",
    "<b>Ask</b>: should IT be told that the image's package index (CUDA 13) does not match the node's driver (CUDA 12.9)? "
    "Any routine <font face='Courier'>pip install</font> on the pod will break it again."])

# 7. Questions
story.append(P("7. For discussion", H1))
story += bullets([
    "Paper 1: author list, funding statement, AI-use disclosure; Met Éireann citation for the fog climatology; airport "
    "elevations to confirm with Kyle. Ready to submit once these are settled?",
    "Paper 2: which of the three new analyses should go in (my suggestion: per-airport table and spatial maps; land/sea only "
    "if it changes the reading of the sea-surface group)?",
    "Submit both papers to IGARSS 2027 (deadline 11 January 2027), or paper 2 elsewhere?"])

doc = SimpleDocTemplate(PDF, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm,
                        bottomMargin=1.3 * cm, title="FogNet on ERA5 - update 7 December 2026", author="Debjit Majumder")
doc.build(story)
print("wrote", PDF)
