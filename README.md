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

`prepare_base_case_data.py` splits the 83 ERA5 variables into non-overlapping, physically motivated groups (`PHYSICAL_GROUPS`):

| Cube | Channels | Variables |
|---|---|---|
| PhG1 — Dynamics | 26 | `u10, v10`, U/V at 12 pressure levels |
| PhG2 — Moisture | 12 | `q` at 12 pressure levels |
| PhG3 — Thermodynamics | 14 | `t2m, d2m`, T at 12 pressure levels |
| PhG4 — Vertical motion / stability | 25 | `w`, `z` at 12 pressure levels, surface `z` |
| MIXED — Surface diagnostics | 6 | `lsm, msl, skt, sp, tcwv, tp` |
| SST | 1 | `skt`, embedded in a 383×383 array |

Pressure levels: 1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100 hPa.

Fog labels (`--target_mode`):

- **A** — area-mean T2m − Td2m spread below a threshold
- **B** — low cloud cover and T − Td spread (falls back to A if `lcc` is absent)
- **C** — ASOS/METAR visibility from the Iowa State Mesonet API

Labels follow the FogNet convention: 0 = fog, 1 = non-fog.

## Quickstart

The whole pipeline (data preparation, then training and evaluation) runs from:

    bash run_base_case.sh

Years, target mode, ASOS stations, batch size and epochs are set at the top of the script. Data preparation is skipped when cubes for every year already exist; delete `./data/` to regenerate.

Individual steps:

    python prepare_base_case_data.py --start_year 2018 --end_year 2023 --target_mode A
    python src/train.py --help
    python evaluate_only.py
    python generate_xai_plots.py

## Output data layout

    data/24HOURS/
    ├── INPUT
    │   ├── ERA5_CUBE_2019_PhG1_24.npz
    │   ├── ERA5_CUBE_2019_PhG2_24.npz
    │   ├── ERA5_CUBE_2019_PhG3_24.npz
    │   ├── ERA5_CUBE_2019_PhG4_24.npz
    │   ├── ERA5_MIXED_CUBE_2019_24.npz
    │   └── ERA5_SST_CUBE_2019.npz
    └── TARGET
        └── target2019_24.csv

If an uncompressed `.npy` sits next to an `.npz`, training memory-maps the `.npy` instead, so delete those too when regenerating cubes.

## Optimal threshold

The model outputs fog / non-fog probabilities. Instead of 0.5, the threshold that maximises the skill score is selected on the training data and written to the training report in the output directory. `src/applyThreshold.py` converts probabilities to classes with a chosen threshold, and `src/calcMetrics.py` computes outcome metrics.
