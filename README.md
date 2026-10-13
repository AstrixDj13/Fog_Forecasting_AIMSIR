# FogNet on ERA5 (Irish domain)

A PyTorch implementation of FogNet — a multiscale 3D CNN with double-branch dense block and attention mechanism — trained on ERA5 reanalysis for fog prediction over Ireland.

## Publications

This work builds on the original FogNet architecture:

[(2021) FogNet: A multiscale 3D CNN with double-branch dense block and attention mechanism for fog prediction](https://www.sciencedirect.com/science/article/pii/S2666827021000190)

    @article{kamangir2021fognet,
        title={FogNet: A multiscale 3D CNN with double-branch dense block and attention mechanism for fog prediction},
        author={Kamangir, Hamid and Collins, Waylon and Tissot, Philippe and King, Scott A and Dinh, Hue Thi Hong and Durham, Niall and Rizzo, James},
        journal={Machine Learning with Applications},
        pages={100038},
        year={2021},
        publisher={Elsevier}
    }

## Data

Inputs come from the ERA5 N320 Zarr store (`aifs-ea-an-oper-0001-mars-n320-1979-2023-6h-v8.zarr`) on S3. Each sample is an (input time, station) pair: a 32×32 patch of 3.4° × 5.6° (about 384 km, the paper's domain size) centred on the station, filled from the nearest ERA5 cells (great-circle distance, independent of the longitude convention; the matched corners are saved in `data/ERA5_INPUT/patch_<station>.json`). Stations are set with `--stations`; the run scripts use Cork (EICK) and Knock (EIKN), the stations with the most reliable fog records, and every year is used for every station.

`prepare_base_case_data.py` builds the paper's five physics-based predictor groups (Table 1 and Section 2.2 of Kamangir et al., 2021) from 26 ERA5 variables (`PHYSICAL_GROUPS`):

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

Fog labels (`--target_mode`):

- **A** — area-mean T2m − Td2m spread below a threshold
- **B** — low cloud cover and T − Td spread (falls back to A if `lcc` is absent)
- **C** — METAR reports of each patch's station from the Iowa State Mesonet API: fog if visibility < 1000 m with an FG/BR weather code and wind < 15 kt; times with no report are dropped (airports that close at night therefore have fewer samples)

**Fog label window** (mode C, `--fog_window_hours`). With 0 (default, as in the paper) a label time is fog if a fog report lies within ±30 min of it. With e.g. 3, it is fog if any report within ±3 h is fog, which captures fog events between the 6-hourly label times. Each window has its own label folders (`<lead>HOURS_W3/`); the input cubes are shared and reused, so a new window only downloads labels.

All months are used by default, since fog at Cork varies little through the year (Met Éireann); `--months` can restrict the label months.

Labels follow the FogNet convention: 0 = fog, 1 = non-fog.

**Lead times.** Inputs at time *t* are labelled with fog at *t* + lead. `--lead_hours` takes a list (default in `run_base_case.sh`: `0 6 12 24`); lead 0 is fog diagnosis at the input time. Input cubes do not depend on the lead time and are stored once per station-year; each lead time has its own label files, which select cube rows (`CubeRow`) and record `InputDate`, `Date` (label time) and `Station`. Labels for late-December inputs come from the following January; inputs with no label within the archive are dropped. Modes A and B are refused at lead 0, because their labels are computed from input fields.

## Quickstart

The whole pipeline runs from:

    bash run_base_case.sh

1. **Data preparation** — station-years whose cubes and labels already exist are skipped; use `--overwrite` (or delete `./data/`) to rebuild.
2. **Training** — for every fog label window in `FOG_WINDOWS` (default `0 3`) and lead time in `LEADS`, one run per seed in `SEEDS` (default `1 2 3`), each in `lead_<L>h_w<W>/seed_<N>/` with its model, normalisation statistics, skill reports, pooled and per-station scores under both threshold rules (`station_scores.csv`), per-sample probabilities (`predictions.csv`), confusion matrices, saliency map, `training_history.csv` and `run_summary.json`.
3. **Summary, reference forecasts and confidence intervals** — `summarize_runs.py` writes mean ± std over the seeds (`seed_summary.csv`; pooled and per station, both threshold rules, in `seed_summary_stations.csv`); `reference_baselines.py` scores climatology, persistence (not at lead 0) and a logistic regression on the same samples (`reference_baselines.csv`, per-sample predictions in `reference_predictions.csv`); `bootstrap_ci.py` gives day-block bootstrap intervals for the HSS and for FogNet's margin over logistic regression and persistence (`bootstrap_ci.csv`).
4. **Skill against lead time** — `lead_summary.py` collects all lead times and windows into `lead_summary.csv`, `hss_vs_lead_w<W>.png` and `hss_vs_lead_windows.png`.

Everything a pipeline run produces is saved in its own folder, `base_case_output/Run_<YYYYMMDD_HHMMSS>/`, together with `pipeline.log` (the full console output), `run_config.txt` (settings, git commit, start and finish times) and `uncommitted.diff` (any code changes not yet committed).

Years, target mode, station, lead time, input history, batch size, epochs and seeds are set at the top of the script. All skill scores use the HSS-optimal threshold chosen on the training years, applied unchanged to validation and test (paper Section 3.1). Because fog frequency and forecast calibration differ between stations, scores are also given with one threshold per station, each chosen on that station's training samples (`thresholds = per_station`); the single threshold (`global`) is the paper's rule.

**Hyperparameter search** (paper Section 2.4.6), after the data has been prepared once:

    bash grid_search.sh

Stage 0 prepares any missing data. Stage 1 trains every L2 / dropout setting within the paper's Table 2 ranges, plus a no-regularisation diagnostic, with two seeds each; settings are ranked by mean best validation loss (the paper's criterion) with validation HSS alongside (`grid_summary.csv`), and only settings within the paper's ranges can be selected (`best_config.txt`). Stage 2 trains the selected setting with every seed; stage 3 adds the seed summary and reference forecasts. To run the lead-time sweep with the selected setting, copy it into `LEARNING_RATE`, `WEIGHT_PENALTY` and `DROPOUT` in `run_base_case.sh` (default: the paper's values). Everything goes to `base_case_output/Grid_<YYYYMMDD_HHMMSS>/`. Each training run also writes `training_history.csv` and `run_summary.json`.

Individual steps:

    python prepare_base_case_data.py --start_year 2011 --end_year 2022 --target_mode C --stations EICK,EIKN --lead_hours 0,6,12,24 [--fog_window_hours 3]
    python src/train.py --help
    python evaluate_only.py --run_dir base_case_output/Run_<timestamp>/seed_1
    python generate_xai_plots.py --run_dir base_case_output/Run_<timestamp>/seed_1
    python summarize_runs.py --runs base_case_output/Run_<timestamp>/lead_24h_w0/seed_*
    python reference_baselines.py --lead_hours 24 --stations EICK,EIKN [--label_tag _W3]
    python bootstrap_ci.py --lead_dir base_case_output/Run_<timestamp>/lead_24h_w0
    python lead_summary.py --sweep_dir base_case_output/Run_<timestamp>

`evaluate_only.py` and `generate_xai_plots.py` read the years, stations, lead time and label set from the run's `run_summary.json`. `src/train.py --label_tag _W3` trains on the ±3 h labels.

## Output data layout

    data/
    ├── ERA5_INPUT/                          shared by all lead times
    │   ├── ERA5_CUBE_2019_EICK_PhG1.npy     (input times, 32, 32, channels)
    │   ├── ...                              PhG1-PhG5 for every year and station
    │   └── patch_EICK.json                  patch centre, matched corners, match distances
    ├── 0HOURS/TARGET/target2019_EICK_0.csv  labels per lead time
    ├── 24HOURS/TARGET/target2019_EICK_24.csv
    ├── 24HOURS_W3/TARGET/target2019_EICK_24.csv   labels with the +/-3 h fog window
    └── METAR/                               cached METAR downloads

Cubes are uncompressed `.npy` files, which training, evaluation and XAI memory-map directly (about 0.6 GB per station-year).

## Optimal threshold

The model outputs fog / non-fog probabilities. Instead of 0.5, the threshold that maximises the skill score is selected on the training data and written to the training report in the output directory. `src/applyThreshold.py` converts probabilities to classes with a chosen threshold, and `src/calcMetrics.py` computes outcome metrics.
