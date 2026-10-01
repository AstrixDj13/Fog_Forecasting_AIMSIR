# FogNet Base Case Pipeline Documentation

This document provides a comprehensive overview of the `fognet_base_case` pipeline. It covers the data acquisition, preprocessing, target labeling, deep learning model, and evaluation metrics used for predicting fog events in the Celtic Sea/Irish domain.

---

## 1. Input Data & Variables

The model ingests 3D spatial grids of **ERA5 Reanalysis** variables (N320 Zarr store, 6-hourly), organised into the paper's five physics-based predictor groups (`PHYSICAL_GROUPS` in `prepare_base_case_data.py`; Kamangir et al., 2021, Table 1 and Section 2.2).

| Cube | Channels per input time | Predictors |
|---|---|---|
| PhG1 — Wind | 10 | U at 10 m and on levels, V at 10 m and on levels |
| PhG2 — Turbulence / moisture | 4 | Specific humidity on levels |
| PhG3 — Thermodynamic profile | 11 | T at 2 m and on levels, Td at 2 m, RH at 2 m and on levels |
| PhG4 — Moisture / microphysics | 7 | Surface specific humidity, T − Td at 2 m, T at the LCL, vertical velocity on levels |
| PhG5 — Sea surface (384×384 in the model) | 3 | SST, Td2m − SST, T2m − SST |

Pressure levels: 1000, 925, 850 and 700 hPa, the available levels in the paper's surface–700 hPa layer.

RH, surface specific humidity, T at the LCL (Bolton 1980) and the SST differences are derived from `2t`, `2d`, `sp`, `skt`, `t` and `q`. SST is ERA5 skin temperature, which is SST over the sea and surface skin temperature over land, as the paper uses to fill land points. Paper predictors with no ERA5 source are omitted: friction velocity (G1), TKE (G2) and visibility (G4). Group 5 is stored at 32×32 and bicubic-upsampled to 384×384 inside FogNet (paper Section 2.4.7), which keeps the stored cubes small.

**Input times.** Each group stacks its predictors at *t* − 12 h, *t* − 6 h and *t* along the variable axis (`--history_hours`, default `6,12`), oldest first, as the paper stacks the predictors of several NAM times (Section 2.2). Channel counts are per input time; with three times the cubes hold 30, 12, 33, 21 and 9 channels (105 in total). ERA5 is 6-hourly, so these are the two previous analyses; no future fields are used.

Inputs are standardised per variable with the mean and standard deviation of the training years (saved as `norm_stats.npz` next to the trained model).

### Data Format & Preprocessing
* The continuous ERA5 data is cropped to the Irish domain bounding box: `50.12°N to 53.52°N` and `-11.29°W to -5.69°W`.
* **Resolution:** The spatial grids are interpolated to a fixed `32x32` grid; FogNet resamples Group 5 to `384x384`.
* **Shape:** Each group is saved as `(Time, H, W, Variables)`; the model receives `(Batch, 1, Variables, H, W)` per group.
* Each group is written as an uncompressed `.npy` cube per year, which the data loader memory-maps.

---

## 2. Target Variable (Labels)

The predictive target for the model is binary visibility classification at a **forecast lead time**: inputs at time *t* are labelled with the fog state at *t* + `lead_hours` (default 24 h, matching the paper's 24 h model). Each target CSV stores `InputDate` and `Date` (the label time). Unlike the paper, whose inputs include NAM forecasts valid up to the target time, the ERA5 inputs are analyses at *t* only.
> [!IMPORTANT]
> **FogNet Convention:** 
> Class `0` = Fog Event (Visibility < Threshold)
> Class `1` = Non-Fog Event (Visibility ≥ Threshold)

Due to the lack of continuous, uniform gridded visibility data, the pipeline supports three distinct modes for generating the ground-truth target variables:

### Mode A: Physics Proxy
* **Source:** ERA5 `t2m` (2-meter temperature) and `d2m` (2-meter dew point).
* **Calculation:** Fog is assumed if the temperature-dewpoint spread is extremely tight. 
* **Condition:** `(t2m - d2m) < 2.5K`.

### Mode B: Cloud Cover & Saturation Proxy
* **Source:** ERA5 `lcc` (Low Cloud Cover) alongside the T-Td spread.
* **Calculation:** Fog is assumed if the sky is heavily covered by low clouds near the surface, combined with near-saturation.
* **Condition:** `(lcc > 0.85)` AND `(t2m - d2m < 4.0K)`.

### Mode C: Ground Truth ASOS Stations (Recommended)
* **Source:** Real-world METAR/ASOS weather station reports from the **Iowa State Mesonet API**.
* **Station:** `EICK` (Cork), a single-station target like the paper's KRAS. Cork lies inside the ERA5 domain and is the second-foggiest Irish airport (~98 fog days/yr, 1991–2020, Met Éireann). Knock (EIKN), the foggiest, lies north of the domain (53.91°N > 53.52°N). Other stations can be given with `--asos_stations`; a time is then fog if any of them reports fog.
* **API Processing:** 
  1. The pipeline calls `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py`.
  2. Requests visibility (`vsby`, statute miles, converted to metres), wind speed (`sknt`, kt) and present weather (`wxcodes`).
* **Timestamp Alignment:** 
  For every 6-hourly label time, the script scans a **±30-minute window** of METAR reports.
* **Fog Identification:** A time is Fog (`Class = 0`) if a report in the window has
  1. visibility below `1000 m` (`--fog_threshold_vis`),
  2. a fog or mist weather code (`FG`, `BCFG`, `MIFG`, `PRFG`, `FZFG`, `BR`; not `VCFG`), as in the paper (Section 2.3), so low visibility from rain, snow or haze is not fog, and
  3. wind speed below `15 kt` (`--fog_max_wind_kt`), following Met Éireann advice that winds of 15–20 kt do not occur with fog.

  Otherwise it is Non-Fog (`Class = 1`). Times with no valid report are **dropped**, not imputed, as in the paper (Section 3.3).
* **Season:** all months are used, since fog at Cork varies little through the year (Met Éireann); `--months` can restrict the label months.

---

## 3. Model Architecture

The model is a PyTorch implementation of **FogNet** as described in Kamangir et al. (2021), Section 2.4 and Fig. 6 (`src/FogNet.py`, `src/FogNetConfig.py`). It is the benchmark for later models, so the architecture follows the paper; only the group contents are adapted to ERA5.

* **Five predictor groups:** G1–G4 at 32×32, and Group 5 (sea surface), bicubic-upsampled from 32×32 to 384×384 and reduced back to 32×32 by max-pool stride 3 and two 3×3×3 conv + 2×2 pool stages (Fig. 6).
* **Two parallel branches per group:**
  * *Variable-wise:* dense block (4 layers, 1×1×9 kernels, 12 filters each → 48 maps) → 1×1×Depth reduction → variable-wise (channel) attention with a shared bottleneck MLP.
  * *Spatial-wise:* 1×1×Depth reduction of the raw input → dense block (4 layers, 3×3×1 kernels → 48 maps) → spatial attention (channel-axis avg/max pooling, 7×7 conv, sigmoid).
* **Fusion:** the five variable-wise outputs are concatenated (32×32×5×48), and so are the five spatial-wise outputs. Each goes through a multiscale 3D dilated block (3×3×3 kernels, dilation 1/2/3, 48 filters each → 144 maps) and global average pooling.
* **Classification head:** the 144 + 144 = 288 features are concatenated, passed through dropout and a linear layer giving fog/non-fog logits.
* **Details not given in the paper** (reduction ratio 16 and 7×7 kernel, as in CBAM; BN + PReLU after the reduction, dilated and SST convolutions) are marked "Unspecified in paper" in the code.

---

## 4. Loss Function & Hyperparameters

Defaults follow Kamangir et al. (2021), Table 2 (24 h lead time) and Section 2.4.6.

* **Loss Function:** `nn.CrossEntropyLoss`, unweighted. As in the paper, class imbalance is handled by choosing the probability threshold that maximises the skill score on the training data, not by weighting the loss. `--class_weights` enables inverse-frequency class weights as an optional, non-paper variant.
* **Optimizer:** Adam, with the learning rate reduced by 10× when validation loss plateaus for 4 epochs (the paper's "dynamic learning rate").
* **Learning Rate:** `0.0009`
* **L2 Penalty:** `0.001` × Σw² over convolution weights only (implemented as Adam weight decay of `0.002` on those weights).
* **Filters:** `48` feature maps per branch
* **Dropout Rate:** `0.4`
* **Batch Size:** `32`
* **Epochs:** `50`, with **early stopping** on validation loss (patience `5`).

---

## 5. Evaluation Metrics

The output is evaluated using established categorical meteorological skill scores via the `cnn_evaluate.py` module. 

A standard 2x2 Contingency Matrix (Confusion Matrix) is formed:
* **Hits (tp):** Forecast Fog, Observed Fog
* **Misses (fn):** Forecast Non-Fog, Observed Fog
* **False Alarms (fp):** Forecast Fog, Observed Non-Fog
* **Correct Rejections (tn):** Forecast Non-Fog, Observed Non-Fog

> [!TIP]
> A small epsilon (`1e-6`) is added to the denominator of all metric calculations to prevent `scalar divide-by-zero` errors when the model predicts zero occurrences of a class (common in early training or small datasets).

### Key Metrics:
* **POD (Probability of Detection):** `Hit / (Hit + Miss)`. What fraction of observed fog events were correctly forecast?
* **FAR (False Alarm Ratio):** `FA / (Hit + FA)`. What fraction of forecast fog events actually did not occur?
* **CSI (Critical Success Index):** `Hit / (Hit + FA + Miss)`. Threat score, ignoring correct rejections.
* **HSS (Heidke Skill Score):** The primary benchmark metric. Measures the accuracy of the forecast relative to a random forecast. A value of 1 indicates a perfect forecast, 0 indicates no skill, and negative values indicate a worse-than-random forecast.
* **PSS (Peirce Skill Score):** Similar to HSS but unbiased by the base frequency of the event.

Outputs are serialized into CSV reports and threshold curves inside the `./base_case_output` directory.
