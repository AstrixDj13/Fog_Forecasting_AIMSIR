# FogNet Base Case Pipeline Documentation

This document provides a comprehensive overview of the `fognet_base_case` pipeline. It covers the data acquisition, preprocessing, target labeling, deep learning model, and evaluation metrics used for predicting fog events in the Celtic Sea/Irish domain.

---

## 1. Input Data & Variables

The model ingests 3D spatial grids of **ERA5 Reanalysis** variables (N320 Zarr store, 6-hourly), split into non-overlapping, physically motivated groups (`PHYSICAL_GROUPS` in `prepare_base_case_data.py`). Pressure-level variables use the 12 levels 1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150 and 100 hPa.

* **G1 — Dynamics (26 channels):** `u10`, `v10` and U/V wind at every pressure level.
* **G2 — Moisture (12 channels):** Specific humidity `q` at every pressure level.
* **G3 — Thermodynamics (14 channels):** `t2m`, `d2m` and temperature at every pressure level.
* **G4 — Vertical motion / stability (25 channels):** Vertical velocity `w` and geopotential `z` at every pressure level, plus surface geopotential.
* **Mixed Group (6 channels):** `lsm`, `msl`, `skt`, `sp`, `tcwv`, `tp`.
* **SST Group (1 channel):** Skin temperature `skt`, ERA5's closest analogue to sea surface temperature, embedded in a 383×383 array.

### Data Format & Preprocessing
* The continuous ERA5 data is cropped to the Irish domain bounding box: `50.12°N to 53.52°N` and `-11.29°W to -5.69°W`.
* **Resolution:** The spatial grids are interpolated to a fixed `32x32` grid (with the SST branch at `383x383`).
* **Spatio-Temporal Shape:** Model inputs are of the shape `(Batch, 32, 32, Channels)`.
* Preprocessing scripts bundle these channels into `.npz` files for rapid dataloader ingestion.

---

## 2. Target Variable (Labels)

The predictive target for the model is binary visibility classification.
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
* **Stations:** `EINN` (Shannon), `EIDW` (Dublin), `EIKN` (Knock), `EIWF` (Waterford), `EGAC` (Belfast).
* **API Processing:** 
  1. The pipeline calls `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py`.
  2. Queries the specific `ICAO` station codes for the variable `vsby` (visibility in statute miles).
  3. Converts `vsby` to meters (`vsby * 1609.34`).
* **Timestamp Alignment:** 
  For every 6-hourly ERA5 timestamp (e.g., 00:00, 06:00 UTC), the script scans a **±30-minute window** in the downloaded ASOS records.
* **Fog Identification:** 
  It calculates the `min()` visibility across all reporting stations in that window. If *any* station drops below `1000m`, the entire region for that timestamp is flagged as a Fog event (`Class = 0`). Otherwise, it is labeled Non-Fog (`Class = 1`). Missing data is back-filled using the regional majority class.

---

## 3. Model Architecture

The core model is a **3D Convolutional Neural Network (3D-CNN)** natively ported from Keras to **PyTorch**.

* **Input Branches:** Separate 3D convolutional blocks process each spatial group independently (G1, G2, G3, G4, Mixed, SST).
* **Spatial Feature Extraction:** Successive `Conv3D` and `MaxPool3D` layers compress the 32x32 spatial domain into high-dimensional feature vectors.
* **Fusion:** The latent representations of all branches are flattened and concatenated.
* **Classification Head:** A series of dense linear layers, interspersed with Dropout, funnel the concatenated features into a final 2-node output layer representing the logits for Fog and Non-Fog classes.

---

## 4. Loss Function & Hyperparameters

* **Loss Function:** `nn.CrossEntropyLoss` 
  * Because fog is a rare meteorological event (often < 5% of the dataset), the dataset is heavily imbalanced.
  * To prevent the model from blindly predicting "Non-Fog" 100% of the time, **Inverse-Frequency Class Weights** are dynamically calculated at runtime using `np.bincount` and injected directly into the CrossEntropyLoss criterion.
* **Optimizer:** Adam
* **Learning Rate:** `0.0009`
* **Weight Decay (L2 Penalty):** `0.001`
* **Filters:** `24` (Base convolution depth)
* **Dropout Rate:** `0.3` (To prevent overfitting)
* **Batch Size:** `32`
* **Early Stopping Patience:** `5` Epochs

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
