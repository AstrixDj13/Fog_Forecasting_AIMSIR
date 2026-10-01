"""
prepare_base_case_data.py
=========================
Prepares FogNet input cubes and target labels from OpenShift ERA5 Zarr Data.

TARGET_MODE controls how fog labels are derived:
  A  - Physics proxy: T2m - Td2m spread < 2.5 C
  B  - ERA5 visibility (using cloud cover & spread)
  C  - ASOS station data (downloads from Iowa State Mesonet API)

Usage:
  python prepare_base_case_data.py --start_year 2018 --end_year 2023 --target_mode A --lead_hours 24

Inputs at time t are labelled with fog at t + lead_hours (a forecast, as in FogNet).
Each group stacks its predictors at t - 12 h, t - 6 h and t (--history_hours).
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import io
import time
sys.path.insert(0, os.path.expanduser("~/persistent_packages"))
import xarray as xr
import s3fs
import dask
from dask.distributed import Client, LocalCluster
from collections import OrderedDict
from datetime import datetime, timedelta
from scipy.spatial import cKDTree

# ─── Argument Parsing ────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--start_year", type=int, default=2021, help="Start year")
parser.add_argument("--end_year", type=int, default=2022, help="End year (inclusive)")
parser.add_argument("--years", default=None,
    help="Comma-separated list of years; overrides --start_year/--end_year")
parser.add_argument("--lead_hours", type=int, default=24,
    help="Forecast lead time: inputs at time t are labelled with fog at t + lead_hours. Default=24")
parser.add_argument(
    "--target_mode", choices=["A", "B", "C"], default="A",
    help="Label source: A=T-Td proxy, B=ERA5 visibility (CDS), C=ASOS stations"
)
parser.add_argument(
    "--asos_stations", default="EICK",
    help="Comma-separated METAR station IDs for mode C; fog if any station reports fog. Default=EICK (Cork)"
)
parser.add_argument(
    "--fog_max_wind_kt", type=float, default=15.0,
    help="Mode C: reports with wind speed at or above this (kt) are not counted as fog. Default=15 kt"
)
parser.add_argument(
    "--months", default="all",
    help="Comma-separated months (of the label time) to keep, or 'all'. Default=all")
parser.add_argument(
    "--history_hours", default="6,12",
    help="Comma-separated hours before t whose fields are stacked with those at t "
         "(e.g. '6,12' -> t-12, t-6, t); '' for t only. Default=6,12")
parser.add_argument(
    "--fog_threshold_vis", type=float, default=1000.0,
    help="Visibility threshold in metres for fog (modes B & C). Default=1000m"
)
parser.add_argument(
    "--fog_threshold_spread", type=float, default=2.5,
    help="T-Td spread threshold in Kelvin for fog (mode A). Default=2.5 K"
)
args = parser.parse_args()

# ─── Paths ───────────────────────────────────────────────────────────────────
output_input_dir  = f"./data/{args.lead_hours}HOURS/INPUT/"
output_target_dir = f"./data/{args.lead_hours}HOURS/TARGET/"

os.makedirs(output_input_dir,  exist_ok=True)
os.makedirs(output_target_dir, exist_ok=True)

print(f"Target labeling mode: {args.target_mode}")
print(f"Lead time: {args.lead_hours} h")
months = None if args.months.lower() == "all" else {int(m) for m in args.months.split(",")}
print(f"Months kept (label time): {'all' if months is None else sorted(months)}")
history_hours = sorted({int(h) for h in args.history_hours.split(",") if h.strip()}, reverse=True)
offsets_hours = [-h for h in history_hours] + [0]          # oldest first, e.g. [-12, -6, 0]
print(f"Input times: {', '.join('t' if o == 0 else f't{o:+d} h' for o in offsets_hours)}")

# ─── S3 Zarr Connection ──────────────────────────────────────────────────────
def open_zarr_dataset():
    """Connects to the S3 bucket using os.environ and returns the xarray Dataset."""
    try:
        fs = s3fs.S3FileSystem(
            key=os.environ.get("AWS_ACCESS_KEY_ID"),
            secret=os.environ.get("AWS_SECRET_ACCESS_KEY"),
            client_kwargs={"endpoint_url": os.environ.get("AWS_S3_ENDPOINT")}
        )
        bucket = os.environ.get("AWS_S3_BUCKET", "shared-bucket")
        store = s3fs.S3Map(root=f"{bucket}/ml-datasets/aifs-ea-an-oper-0001-mars-n320-1979-2023-6h-v8.zarr", s3=fs, check=False)
        ds = xr.open_zarr(store, consolidated=False)
        return ds
    except Exception as e:
        print(f"Error connecting to S3 Zarr: {e}")
        sys.exit(1)

# ─── Grid Interpolation (Nearest Neighbor via cKDTree) ───────────────────────
def get_interpolation_indices(ds, target_shape=(32, 32)):
    """
    Finds the 1D cell indices in the Zarr store that map to the regular 32x32 
    Irish domain bounding box grid using a KDTree.
    """
    lats = ds["latitudes"].values
    lons = ds["longitudes"].values
    
    valid_mask = np.isfinite(lats) & np.isfinite(lons)
    valid_indices = np.where(valid_mask)[0]
    input_coords = np.column_stack((lats[valid_mask], lons[valid_mask]))
    
    # Irish domain bounding box
    out_lats = np.linspace(53.52, 50.12, target_shape[0])  # North to South usually for images
    out_lons = np.linspace(-11.29, -5.69, target_shape[1]) # West to East
    
    out_lon_grid, out_lat_grid = np.meshgrid(out_lons, out_lats)
    target_coords = np.column_stack((out_lat_grid.ravel(), out_lon_grid.ravel()))
    
    tree = cKDTree(input_coords)
    distances, kdtree_indices = tree.query(target_coords)
    indices = valid_indices[kdtree_indices]
    
    return indices, target_shape

# ─── Channel Definitions ─────────────────────────────────────────────────────
# Predictors follow Kamangir et al. (2021), Table 1 and Section 2.2, using the
# ERA5 variables available in the anemoi Zarr store. The paper covers the layer
# from the surface to 700 hPa; the available levels in that layer are:
LEVELS = [1000, 925, 850, 700]

# Raw ERA5 variables to fetch: FogNet name -> Zarr variable name
VAR_MAPPING = OrderedDict(
    [('u10', '10u'), ('v10', '10v'), ('t2m', '2t'), ('d2m', '2d'), ('sp', 'sp'), ('skt', 'skt')]
    + [(f"{p}{lev}", f"{p}_{lev}") for p in ('t', 'u', 'v', 'q', 'w') for lev in LEVELS]
)


def _levels(prefix):
    return [f"{prefix}{lev}" for lev in LEVELS]


# The 5 physics-based groups of Section 2.2, in the paper's order. Paper
# predictors with no ERA5 source are omitted: FRICV (G1), TKE (G2), VIS (G4).
PHYSICAL_GROUPS = OrderedDict([
    # G1 wind: U/V at 10 m and on levels
    ('PhG1', ['u10'] + _levels('u') + ['v10'] + _levels('v')),
    # G2 turbulence/moisture: specific humidity on levels
    ('PhG2', _levels('q')),
    # G3 thermodynamic profile: TMP 2 m and levels, DPT 2 m, RH 2 m and levels
    ('PhG3', ['t2m'] + _levels('t') + ['d2m', 'rh2m'] + _levels('rh')),
    # G4 moisture/microphysics: surface Q, TMP-DPT, T at the LCL, vertical velocity on levels
    ('PhG4', ['q2m', 'tmp_dpt', 'tlcl'] + _levels('w')),
    # G5 sea surface: SST, DPT-SST, TMP-SST. Saved at 32 x 32; FogNet resamples it to
    # the paper's 384 x 384 grid with bicubic interpolation (Section 2.4.7).
    ('PhG5', ['sst', 'dpt_sst', 'tmp_sst']),
])


def _saturation_vapour_pressure(t_k):
    """Saturation vapour pressure over water in hPa (Bolton 1980, eq. 10); t_k in K."""
    return 6.112 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))


def derive_features(raw):
    """
    Build every predictor in PHYSICAL_GROUPS from the raw ERA5 fields.

    raw: dict of FogNet name -> array (T, 32, 32). Units: K, Pa, m/s, kg/kg, Pa/s.
    Derived fields:
      rh2m, rh{lev}  relative humidity (%), from T and Td at 2 m, and from T, q, p on levels
      q2m            2 m specific humidity (kg/kg), from Td and surface pressure
      tmp_dpt        dew point depression T2m - Td2m (K)
      tlcl           temperature at the lifted condensation level (K), Bolton (1980) eq. 15
      sst            ERA5 skin temperature: SST over the sea and, as in the paper
                     (Section 2.4.7), surface skin temperature over land
      dpt_sst, tmp_sst   Td2m - SST and T2m - SST (K)
    """
    f = dict(raw)
    t2m, d2m = raw['t2m'], raw['d2m']
    e2m = _saturation_vapour_pressure(d2m)                      # actual vapour pressure, hPa
    f['rh2m'] = 100.0 * e2m / _saturation_vapour_pressure(t2m)
    for lev in LEVELS:
        q = raw[f'q{lev}']
        e = q * lev / (0.622 + 0.378 * q)                       # vapour pressure, hPa
        f[f'rh{lev}'] = 100.0 * e / _saturation_vapour_pressure(raw[f't{lev}'])
    p_sfc = raw['sp'] / 100.0                                   # Pa -> hPa
    f['q2m'] = 0.622 * e2m / (p_sfc - 0.378 * e2m)
    f['tmp_dpt'] = t2m - d2m
    f['tlcl'] = 1.0 / (1.0 / (d2m - 56.0) + np.log(t2m / d2m) / 800.0) + 56.0
    f['sst'] = raw['skt']
    f['dpt_sst'] = d2m - raw['skt']
    f['tmp_sst'] = t2m - raw['skt']
    return {k: v.astype(np.float32) for k, v in f.items()}


# ─── Feature Extraction ──────────────────────────────────────────────────────
def extract_features(ds_slice, indices, target_shape=(32, 32)):
    """Fetch the raw variables for the 32 x 32 domain and return all predictors (see derive_features)."""
    zarr_vars = ds_slice.attrs.get("variables", [])
    if not zarr_vars:
        raise ValueError("The 'variables' attribute is missing from the Zarr dataset.")
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    missing = [v for v in VAR_MAPPING.values() if v not in var_to_idx]
    if missing:
        raise ValueError(f"Variables missing from the Zarr store: {missing}")

    print(f"    Fetching {len(VAR_MAPPING)} variables for bounding box from S3...")
    # Slicing cell=indices before .values makes Dask read only the domain's grid cells.
    subset = ds_slice["data"].isel(
        variable=[var_to_idx[v] for v in VAR_MAPPING.values()],
        ensemble=0,
        cell=indices
    ).values                                                    # (T, n_vars, 1024)
    subset = np.nan_to_num(subset, nan=0.0)

    raw = {name: subset[:, i, :].reshape(-1, target_shape[0], target_shape[1])
           for i, name in enumerate(VAR_MAPPING)}
    return derive_features(raw)


# ─── Cube Saving ─────────────────────────────────────────────────────────────
def save_cube(features, rows_per_offset, prefix, var_names):
    """
    Save a (samples, H, W, D) cube. The variable axis stacks var_names at each input
    time, oldest first: D = [vars at t-12 h, vars at t-6 h, vars at t], as the paper
    stacks the predictors of each NAM time (Section 2.2). The order within the
    stack is unspecified in the paper.

    rows_per_offset: for each input time, the row of `features` for every sample.
    """
    cube = np.stack([features[v][rows] for rows in rows_per_offset for v in var_names], axis=-1)
    # Uncompressed .npy so training can memory-map it. Written to a temporary file
    # and renamed, so an interrupted run never leaves a truncated cube behind.
    path = os.path.join(output_input_dir, f"{prefix}.npy")
    with open(path + ".tmp", "wb") as fh:
        np.save(fh, cube.astype(np.float32))
    os.replace(path + ".tmp", path)

# ─── Target Mode A: T-Td Spread ──────────────────────────────────────────────
def targets_mode_a(ds_slice, indices, target_shape, threshold_k):
    """Derive fog labels from temperature-dewpoint spread at each time in ds_slice."""
    print(f"  [Mode A] Computing T-Td spread labels (threshold={threshold_k} K)...")
    
    zarr_vars = ds_slice.attrs.get("variables", [])
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    
    t2m_idx = var_to_idx['2t']
    d2m_idx = var_to_idx['2d']
    
    # Slice cell=indices BEFORE .values to prevent OOM
    t2m_flat = ds_slice['data'].isel(variable=t2m_idx, ensemble=0, cell=indices).values
    d2m_flat = ds_slice['data'].isel(variable=d2m_idx, ensemble=0, cell=indices).values
    
    t2m = t2m_flat.reshape(-1, target_shape[0], target_shape[1])
    d2m = d2m_flat.reshape(-1, target_shape[0], target_shape[1])
    times = pd.to_datetime(ds_slice["dates"].values)
    
    spread = t2m - d2m                        # (T, H, W)
    spread_mean = spread.mean(axis=(1, 2))    # (T,) — area-averaged spread
    
    # FogNet convention: 0 = Fog, 1 = Non-Fog
    is_fog = spread_mean < threshold_k
    fog_label = (~is_fog).astype(int)
    vis_proxy = spread_mean * 400.0           # rough proxy for display only
    
    fog_count = is_fog.sum()
    total = len(fog_label)
    print(f"  [Mode A] Fog events: {fog_count}/{total} ({fog_count/total*100:.1f}%)")

    df = pd.DataFrame({
        'Date':    [t.strftime('%Y%m%d%H') for t in times],
        'VIS':     vis_proxy,
        'VIS_Cat': fog_label
    })
    return df

# ─── Target Mode B: ERA5 Low Cloud Cover ─────────────────────────────────────
def targets_mode_b(ds_slice, indices, target_shape, spread_threshold_k):
    """
    Mode B using LCC and T-Td spread at each time in ds_slice.
    If the Zarr store has no 'lcc', falls back to Mode A with spread_threshold_k.
    """
    print(f"  [Mode B] Two-condition fog criterion: LCC > 0.85 AND T-Td < 4 K ...")
    
    zarr_vars = ds_slice.attrs.get("variables", [])
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    
    if 'lcc' not in var_to_idx:
        print(f"  [Mode B] ERROR: No 'lcc' variable in Zarr store. Falling back to Mode A.")
        return targets_mode_a(ds_slice, indices, target_shape, spread_threshold_k)
        
    t2m_idx = var_to_idx['2t']
    d2m_idx = var_to_idx['2d']
    lcc_idx = var_to_idx['lcc']
    
    # Slice cell=indices BEFORE .values to prevent OOM
    t2m_flat = ds_slice['data'].isel(variable=t2m_idx, ensemble=0, cell=indices).values
    d2m_flat = ds_slice['data'].isel(variable=d2m_idx, ensemble=0, cell=indices).values
    lcc_flat = ds_slice['data'].isel(variable=lcc_idx, ensemble=0, cell=indices).values
    
    t2m = t2m_flat.reshape(-1, target_shape[0], target_shape[1])
    d2m = d2m_flat.reshape(-1, target_shape[0], target_shape[1])
    lcc = lcc_flat.reshape(-1, target_shape[0], target_shape[1])
    times = pd.to_datetime(ds_slice["dates"].values)

    spread_mean = (t2m - d2m).mean(axis=(1, 2))          # (T,)
    lcc_mean    = lcc.mean(axis=(1, 2))

    # Two-condition fog: high LCC AND near-saturation
    # FogNet convention: 0 = Fog, 1 = Non-Fog
    is_fog = (lcc_mean > 0.85) & (spread_mean < 4.0)
    fog_label = (~is_fog).astype(int)  # Invert: True (fog) -> 0, False -> 1

    fog_count = is_fog.sum()
    total = len(fog_label)
    print(f"  [Mode B] Fog events: {fog_count}/{total} ({fog_count/total*100:.1f}%)")

    df = pd.DataFrame({
        'Date':    [t.strftime('%Y%m%d%H') for t in times],
        'LCC':     lcc_mean,
        'TdSpread': spread_mean,
        'VIS_Cat': fog_label
    })
    return df

# ─── Target Mode C: METAR Station Data ───────────────────────────────────────
def _reports_fog_or_mist(wxcodes):
    """True if a METAR present-weather group reports fog or mist at the station.

    Matches FG (incl. BCFG, MIFG, PRFG, FZFG) and BR; VCFG (fog in the vicinity)
    is excluded.
    """
    if not isinstance(wxcodes, str):
        return False
    return any((tok.endswith("FG") or tok.endswith("BR")) and not tok.startswith("VC")
               for tok in wxcodes.split())


METAR_CACHE_DIR = "./data/METAR/"
RETRY_STATUS = {429, 500, 502, 503, 504}


def _download_metar(params, cache_name, attempts=6, first_wait_s=30):
    """
    Return the Iowa State Mesonet CSV for `params`, retrying temporary failures
    (HTTP 429/5xx, timeouts, connection errors) with exponential backoff
    (30 s, 60 s, 120 s, ...). Successful downloads are cached in METAR_CACHE_DIR,
    so reruns do not query the service again.
    """
    import requests
    cache_path = os.path.join(METAR_CACHE_DIR, cache_name)
    if os.path.exists(cache_path):
        print(f"  [Mode C] Using cached METAR data {cache_path}")
        with open(cache_path, encoding="utf-8") as fh:
            return fh.read()

    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, params=params, timeout=300)
            if resp.status_code == 200:
                os.makedirs(METAR_CACHE_DIR, exist_ok=True)
                with open(cache_path + ".tmp", "w", encoding="utf-8") as fh:
                    fh.write(resp.text)
                os.replace(cache_path + ".tmp", cache_path)
                return resp.text
            if resp.status_code not in RETRY_STATUS:
                raise RuntimeError(f"[Mode C] METAR API returned {resp.status_code}")
            problem = f"HTTP {resp.status_code}"
        except (requests.ConnectionError, requests.Timeout) as err:
            problem = type(err).__name__
        if attempt == attempts:
            raise RuntimeError(f"[Mode C] METAR download failed after {attempts} attempts ({problem})")
        wait = first_wait_s * 2 ** (attempt - 1)
        print(f"  [Mode C] {problem}; retrying in {wait} s (attempt {attempt + 1}/{attempts})...")
        time.sleep(wait)


def targets_mode_c(ds_slice, station_ids_str, threshold_m, max_wind_kt):
    """
    Fog labels from METAR reports (Iowa State Mesonet API) at each time in ds_slice.

    Following Kamangir et al. (2021), Section 2.3, low visibility counts as fog only
    when the station reports fog or mist (FG/BR). Following Met Eireann advice,
    reports with wind speed >= max_wind_kt are never counted as fog.

    A time is fog (0) if any report within +/-30 min at any station has
    visibility < threshold_m, an FG/BR weather code and wind < max_wind_kt;
    non-fog (1) if it has valid reports but none qualifies; missing (-1) if there
    is no report with a valid visibility. Missing times are dropped by the caller,
    as in the paper (Section 3.3).
    """
    stations = [s.strip().upper() for s in station_ids_str.split(',')]
    print(f"  [Mode C] Fetching METAR data for stations: {stations}")

    times = pd.to_datetime(ds_slice['dates'].values)
    start_dt = min(times) - timedelta(hours=1)
    end_dt   = max(times) + timedelta(days=1)

    params = {
        'station':  stations, 'data': ['vsby', 'sknt', 'wxcodes'],
        'year1': start_dt.year, 'month1': start_dt.month, 'day1': start_dt.day,
        'year2': end_dt.year, 'month2': end_dt.month, 'day2': end_dt.day,
        'tz': 'Etc/UTC', 'format': 'onlycomma', 'latlon': 'no',
        'missing': 'M', 'trace': 'T', 'direct': 'no', 'report_type': ['3', '4'],
    }

    print("  [Mode C] Downloading from Iowa State Mesonet API...")
    cache_name = f"{'_'.join(stations)}_{start_dt:%Y%m%d}_{end_dt:%Y%m%d}.csv"
    text = _download_metar(params, cache_name)

    obs = pd.read_csv(io.StringIO(text), comment='#', na_values=['M'])
    if obs.empty or 'vsby' not in obs.columns:
        raise RuntimeError("[Mode C] No METAR observations parsed. Response sample:\n" + text[:500])
    obs['valid'] = pd.to_datetime(obs['valid'])
    obs['vis_m'] = pd.to_numeric(obs['vsby'], errors='coerce') * 1609.34     # statute miles -> m
    obs['sknt'] = pd.to_numeric(obs['sknt'], errors='coerce')
    obs['fog_wx'] = obs['wxcodes'].apply(_reports_fog_or_mist)
    # Missing wind does not veto fog; only a reported strong wind does.
    calm_enough = ~(obs['sknt'] >= max_wind_kt)
    obs['is_fog'] = (obs['vis_m'] < threshold_m) & obs['fog_wx'] & calm_enough
    obs = obs.dropna(subset=['vis_m']).set_index('valid').sort_index()

    fog_labels, vis_values, n_wind_vetoed = [], [], 0
    for t in times:
        window = obs.loc[t - timedelta(minutes=30):t + timedelta(minutes=30)]
        if window.empty:
            fog_labels.append(-1)
            vis_values.append(np.nan)
            continue
        fog_labels.append(0 if window['is_fog'].any() else 1)
        vis_values.append(window['vis_m'].min())
        low_fog = (window['vis_m'] < threshold_m) & window['fog_wx']
        if low_fog.any() and not window['is_fog'].any():
            n_wind_vetoed += 1

    fog_labels = np.array(fog_labels)
    n_valid = int((fog_labels >= 0).sum())
    if n_valid == 0:
        raise RuntimeError("[Mode C] All timestamps are missing METAR observations")
    fog_count = int((fog_labels == 0).sum())
    print(f"  [Mode C] Fog events: {fog_count}/{n_valid} ({fog_count/n_valid*100:.1f}%)  "
          f"missing: {len(fog_labels) - n_valid}  removed by wind rule: {n_wind_vetoed}")

    df = pd.DataFrame({
        'Date':    [t.strftime('%Y%m%d%H') for t in times],
        'VIS':     vis_values,
        'VIS_Cat': fog_labels
    })
    return df

# ─── Main Pipeline ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting Dask LocalCluster...")
    cluster = LocalCluster(n_workers=4, threads_per_worker=2, memory_limit='4GB')
    client = Client(cluster)
    print(f"Dask dashboard: {client.dashboard_link}")
    
    print("Opening Zarr store from S3...")
    ds = open_zarr_dataset()
    
    print("Computing KDTree interpolation indices for 32x32 regular grid...")
    indices, target_shape = get_interpolation_indices(ds)
    
    times_array = pd.to_datetime(ds["dates"].values)
    step_hours = int(round(np.median(np.diff(times_array.values)) / np.timedelta64(1, 'h')))
    if args.lead_hours % step_hours != 0:
        raise ValueError(f"--lead_hours must be a multiple of the {step_hours} h data interval")
    n_lead = args.lead_hours // step_hours
    lead = args.lead_hours
    if any(o % step_hours for o in offsets_hours):
        raise ValueError(f"--history_hours must be multiples of the {step_hours} h data interval")
    offset_steps = [o // step_hours for o in offsets_hours]

    years = ([int(y) for y in args.years.split(',')] if args.years
             else range(args.start_year, args.end_year + 1))

    for year in years:
        print(f"\nProcessing {year}...")
        valid_idx = np.where(times_array.year == year)[0]
        if len(valid_idx) == 0:
            raise ValueError(f"No data found for year {year} in Zarr store. Halting pipeline.")

        # Each input time t is labelled with fog at t + lead. Labels for the last
        # inputs of the year come from the start of the next year; inputs whose
        # label time lies beyond the end of the archive are dropped.
        # History fields for the first inputs of the year come from the end of the
        # previous year; inputs without the full history in the archive are dropped.
        label_idx = valid_idx + n_lead
        keep = (label_idx < len(times_array)) & (valid_idx + min(offset_steps) >= 0)
        input_idx, label_idx = valid_idx[keep], label_idx[keep]
        gaps = (times_array[label_idx] - times_array[input_idx]) != pd.Timedelta(hours=lead)
        for o, k in zip(offsets_hours, offset_steps):
            gaps |= (times_array[input_idx + k] - times_array[input_idx]) != pd.Timedelta(hours=o)
        if gaps.any():
            raise ValueError(f"{int(gaps.sum())} samples in {year} have input, history or label times "
                             "at the wrong spacing (gap in the Zarr time axis)")
        if (~keep).any():
            print(f"  Dropping {int((~keep).sum())} inputs without a label {lead} h ahead "
                  "or without the full input history.")

        ds_label = ds.isel(time=label_idx)
        if args.target_mode == "A":
            df = targets_mode_a(ds_label, indices, target_shape, args.fog_threshold_spread)
        elif args.target_mode == "B":
            df = targets_mode_b(ds_label, indices, target_shape, args.fog_threshold_spread)
        elif args.target_mode == "C":
            df = targets_mode_c(ds_label, args.asos_stations, args.fog_threshold_vis, args.fog_max_wind_kt)

        # Keep labelled samples whose label time falls in the selected months.
        label_months = times_array[label_idx].month
        in_season = np.ones(len(df), bool) if months is None else np.isin(label_months, list(months))
        mask = in_season & (df['VIS_Cat'].values >= 0)
        print(f"  Keeping {int(mask.sum())}/{len(df)} samples "
              f"({int((~in_season).sum())} outside selected months, "
              f"{int((in_season & (df['VIS_Cat'].values < 0)).sum())} with no observation)")
        input_idx = input_idx[mask]
        df = df[mask].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"No samples left for {year} after filtering")

        # Fetch every time needed (inputs and their history) once
        needed = np.unique(np.concatenate([input_idx + k for k in offset_steps]))
        print(f"  Extracting and regridding features for {len(needed)} times...")
        features = extract_features(ds.isel(time=needed), indices, target_shape)
        rows_per_offset = [np.searchsorted(needed, input_idx + k) for k in offset_steps]

        n_samples = len(input_idx)
        for group, var_names in PHYSICAL_GROUPS.items():
            save_cube(features, rows_per_offset, f"ERA5_CUBE_{year}_{group}_{lead}", var_names)

        assert len(df) == n_samples, "Targets and input cubes are misaligned"
        df.insert(0, 'InputDate', [t.strftime('%Y%m%d%H') for t in times_array[input_idx]])
        path = os.path.join(output_target_dir, f"target{year}_{lead}.csv")
        df.to_csv(path, index=False)
        print(f"  Targets saved -> {path}  (Date = label time, InputDate = input time)")

        print(f"Finished {year}. Generated {n_samples} samples.")

    client.close()
    cluster.close()
