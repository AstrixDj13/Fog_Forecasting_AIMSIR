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

Inputs come from the ERA5 N320 Zarr store (`aifs-ea-an-oper-0001-mars-n320-1979-2023-6h-v8.zarr`) on S3, regridded by nearest neighbour to a 32×32 grid over `50.12–53.52°N, 11.29–5.69°W`.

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
- **C** — METAR reports from the Iowa State Mesonet API, Cork (EICK) by default: fog if visibility < 1000 m with an FG/BR weather code and wind < 15 kt; times with no report are dropped

All months are used by default, since fog at Cork varies little through the year (Met Éireann); `--months` can restrict the label months.

Labels follow the FogNet convention: 0 = fog, 1 = non-fog.

**Lead time.** Inputs at time *t* are labelled with fog at *t* + `--lead_hours` (default 24, set as `LEAD_HOURS` in `run_base_case.sh`), so the model forecasts rather than nowcasts. Each target CSV records both times: `InputDate` (input) and `Date` (label). Labels for late-December inputs come from the following January; inputs with no label within the archive are dropped.

## Quickstart

The whole pipeline runs from:

    bash run_base_case.sh

1. **Data preparation** — skipped when cubes and targets for every year already exist; delete `./data/24HOURS/` to regenerate.
2. **Training** — one run per seed in `SEEDS` (default `1 2 3 4 5`), each in `seed_<N>/` with its model, normalisation statistics, skill reports, confusion matrices and saliency map.
3. **Summary and reference forecasts** — `summarize_runs.py` writes mean ± std over the seeds to `seed_summary.csv`; `reference_baselines.py` scores climatology, persistence and a logistic regression on the same samples (`reference_baselines.csv`).

Everything a pipeline run produces is saved in its own folder, `base_case_output/Run_<YYYYMMDD_HHMMSS>/`, together with `pipeline.log` (the full console output), `run_config.txt` (settings, git commit, start and finish times) and `uncommitted.diff` (any code changes not yet committed).

Years, target mode, station, lead time, input history, batch size, epochs and seeds are set at the top of the script. All skill scores use the HSS-optimal threshold chosen on the training years, applied unchanged to validation and test (paper Section 3.1).

**Hyperparameter search** (paper Section 2.4.6), after the data has been prepared once:

    bash grid_search.sh

Stage 1 trains one run per L2 / dropout setting within the paper's Table 2 ranges and ranks them by best validation loss (`grid_summary.csv`); stage 2 trains the best setting with every seed; stage 3 adds the seed summary and reference forecasts. Everything goes to `base_case_output/Grid_<YYYYMMDD_HHMMSS>/`. Each training run also writes `training_history.csv` and `run_summary.json`.

Individual steps:

    python prepare_base_case_data.py --start_year 2018 --end_year 2023 --target_mode C
    python src/train.py --help
    python evaluate_only.py --run_dir base_case_output/Run_<timestamp>/seed_1
    python generate_xai_plots.py --run_dir base_case_output/Run_<timestamp>/seed_1
    python summarize_runs.py --runs base_case_output/Run_<timestamp>/seed_*

Without `--run_dir` / `--runs`, these scripts use the newest `Run_*` folder.
    python reference_baselines.py

## Output data layout

    data/24HOURS/
    ├── INPUT
    │   ├── ERA5_CUBE_2019_PhG1_24.npy
    │   ├── ERA5_CUBE_2019_PhG2_24.npy
    │   ├── ERA5_CUBE_2019_PhG3_24.npy
    │   ├── ERA5_CUBE_2019_PhG4_24.npy
    │   └── ERA5_CUBE_2019_PhG5_24.npy
    └── TARGET
        └── target2019_24.csv

Cubes are written as uncompressed `.npy` files, which training, evaluation and XAI memory-map directly (about 0.6 GB per year at 32×32).

## Optimal threshold

The model outputs fog / non-fog probabilities. Instead of 0.5, the threshold that maximises the skill score is selected on the training data and written to the training report in the output directory. `src/applyThreshold.py` converts probabilities to classes with a chosen threshold, and `src/calcMetrics.py` computes outcome metrics.
