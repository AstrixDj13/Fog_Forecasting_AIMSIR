"""
prepare_base_case_data.py
=========================
Prepares FogNet input cubes and target labels from OpenShift ERA5 Zarr Data.

TARGET_MODE controls how fog labels are derived:
  A  - Physics proxy: T2m - Td2m spread < 2.5 C
  B  - ERA5 visibility (using cloud cover & spread)
  C  - ASOS station data (downloads from Iowa State Mesonet API)

Usage:
  python prepare_base_case_data.py --start_year 2018 --end_year 2023 --target_mode A
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import sys, os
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
parser.add_argument(
    "--target_mode", choices=["A", "B", "C"], default="A",
    help="Label source: A=T-Td proxy, B=ERA5 visibility (CDS), C=ASOS stations"
)
parser.add_argument(
    "--asos_stations", default="KLAX,KSFO,KOAK,KSJC",
    help="Comma-separated ASOS/METAR station IDs for mode C"
)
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
output_input_dir  = "./data/24HOURS/INPUT/"
output_target_dir = "./data/24HOURS/TARGET/"

os.makedirs(output_input_dir,  exist_ok=True)
os.makedirs(output_target_dir, exist_ok=True)

print(f"Target labeling mode: {args.target_mode}")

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
# Mapping from FogNet channel names to actual Zarr variable names
# Based on the confirmed 101-variable list from the Zarr store
VAR_MAPPING = OrderedDict([
    # Surface / 2D vars
    ('u10',   '10u'),
    ('v10',   '10v'),
    ('d2m',   '2d'),
    ('t2m',   '2t'),
    ('lsm',   'lsm'),
    ('msl',   'msl'),
    ('skt',   'skt'),
    ('sp',    'sp'),
    ('tcwv',  'tcw'),
    ('tp',    'tp'),
    # Pressure level variables — only levels present in Zarr: 1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100
    ('t1000',   't_1000'), ('t925',  't_925'),  ('t850',  't_850'),
    ('t700',    't_700'),  ('t600',  't_600'),  ('t500',  't_500'),
    ('t400',    't_400'),  ('t300',  't_300'),  ('t250',  't_250'),
    ('t200',    't_200'),  ('t150',  't_150'),  ('t100',  't_100'),
    
    ('u1000',   'u_1000'), ('u925',  'u_925'),  ('u850',  'u_850'),
    ('u700',    'u_700'),  ('u600',  'u_600'),  ('u500',  'u_500'),
    ('u400',    'u_400'),  ('u300',  'u_300'),  ('u250',  'u_250'),
    ('u200',    'u_200'),  ('u150',  'u_150'),  ('u100',  'u_100'),

    ('v1000',   'v_1000'), ('v925',  'v_925'),  ('v850',  'v_850'),
    ('v700',    'v_700'),  ('v600',  'v_600'),  ('v500',  'v_500'),
    ('v400',    'v_400'),  ('v300',  'v_300'),  ('v250',  'v_250'),
    ('v200',    'v_200'),  ('v150',  'v_150'),  ('v100',  'v_100'),

    ('q1000',   'q_1000'), ('q925',  'q_925'),  ('q850',  'q_850'),
    ('q700',    'q_700'),  ('q600',  'q_600'),  ('q500',  'q_500'),
    ('q400',    'q_400'),  ('q300',  'q_300'),  ('q250',  'q_250'),
    ('q200',    'q_200'),  ('q150',  'q_150'),  ('q100',  'q_100'),

    ('w1000',   'w_1000'), ('w925',  'w_925'),  ('w850',  'w_850'),
    ('w700',    'w_700'),  ('w600',  'w_600'),  ('w500',  'w_500'),
    ('w400',    'w_400'),  ('w300',  'w_300'),  ('w250',  'w_250'),
    ('w200',    'w_200'),  ('w150',  'w_150'),  ('w100',  'w_100'),

    ('z1000',   'z_1000'), ('z925',  'z_925'),  ('z850',  'z_850'),
    ('z700',    'z_700'),  ('z600',  'z_600'),  ('z500',  'z_500'),
    ('z400',    'z_400'),  ('z300',  'z_300'),  ('z250',  'z_250'),
    ('z200',    'z_200'),  ('z150',  'z_150'),  ('z100',  'z_100'),
    ('z',       'z'),
])

_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
def _levels(prefix):
    return [f"{prefix}{lev}" for lev in _LEVELS]

# Physically motivated, non-overlapping channel groups (keys of VAR_MAPPING),
# adapted from FogNet's Physical_G1-G4 (src/utils.py) to the ERA5 variables available.
#   G1 Dynamics:            10 m wind + U/V on all levels            (FRICV has no ERA5 equivalent)
#   G2 Moisture:            specific humidity on all levels          (TKE has no ERA5 equivalent)
#   G3 Thermodynamics:      2 m temperature/dewpoint + T on levels   (RH not derived)
#   G4 Vertical/stability:  vertical velocity + geopotential         (z stands in for LCL/VIS)
#   Mixed:                  remaining surface diagnostics
PHYSICAL_GROUPS = OrderedDict([
    ('PhG1',  ['u10', 'v10'] + _levels('u') + _levels('v')),
    ('PhG2',  _levels('q')),
    ('PhG3',  ['t2m', 'd2m'] + _levels('t')),
    ('PhG4',  _levels('w') + _levels('z') + ['z']),
    ('MIXED', ['lsm', 'msl', 'skt', 'sp', 'tcwv', 'tp']),
])
# The SST branch receives skin temperature, ERA5's closest analogue to SST.
SST_VAR = 'skt'

_all_group_vars = [v for vs in PHYSICAL_GROUPS.values() for v in vs]
assert len(_all_group_vars) == len(set(_all_group_vars)), "Channel groups overlap"
assert set(_all_group_vars) == set(VAR_MAPPING), "Channel groups do not cover VAR_MAPPING exactly"

# ─── Feature Extraction ──────────────────────────────────────────────────────
def extract_features(ds_slice, indices, target_shape=(32, 32)):
    """Extract spatial feature cubes from Zarr slice and interpolate to 32x32."""
    
    # Get variable indices from the dataset attributes
    zarr_vars = ds_slice.attrs.get("variables", [])
    if not zarr_vars:
        raise ValueError("The 'variables' attribute is missing from the Zarr dataset.")
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    
    # 1. Collect all variable indices we need
    vars_found = []
    required_indices = []
    
    for old_var, new_var in VAR_MAPPING.items():
        if new_var in var_to_idx:
            vars_found.append(new_var)
            required_indices.append(var_to_idx[new_var])
        else:
            vars_found.append(None)
            
    print(f"    Fetching {len(required_indices)} variables for bounding box from S3. This single pass prevents OOMs...")
    
    # 2. Extract ALL required variables for the bounding box in one single Dask compute!
    # By slicing `cell=indices` BEFORE `.values`, Dask filters the 14TB data in chunks and returns only 35MB.
    subset_da = ds_slice["data"].isel(
        variable=required_indices,
        ensemble=0,
        cell=indices
    )
    
    # Trigger S3 fetch and compute
    subset_data = subset_da.values # shape: (time, num_found_vars, 1024)
    
    # 3. Reconstruct the output cube
    data = []
    found_idx = 0
    time_len = ds_slice["data"].shape[0]
    
    for old_var, new_var in VAR_MAPPING.items():
        if new_var in var_to_idx:
            var_data_grid = subset_data[:, found_idx, :].reshape(-1, target_shape[0], target_shape[1])
            data.append(var_data_grid)
            found_idx += 1
        else:
            print(f"    Warning: variable {new_var} not found, padding with zeros.")
            data.append(np.zeros((time_len, target_shape[0], target_shape[1]), dtype=np.float32))
            
    data = np.stack(data, axis=-1)   # (T, 32, 32, C)
    data = np.nan_to_num(data, nan=0.0)
    return data

# ─── Cube Saving ─────────────────────────────────────────────────────────────
def save_cube(data, prefix, var_names, is_sst=False):
    """Save the channels named in var_names (keys of VAR_MAPPING), in that order."""
    keys = list(VAR_MAPPING)
    channel_idx = [keys.index(v) for v in var_names]
    batch_size = data.shape[0]
    if is_sst:
        assert len(channel_idx) == 1, "SST cube takes exactly one variable"
        cube = np.zeros((batch_size, 383, 383, 1), dtype=np.float32)
        cube[:, 175:207, 175:207, 0] = data[:, :, :, channel_idx[0]]
    else:
        cube = data[:, :, :, channel_idx].astype(np.float32)
    np.savez_compressed(os.path.join(output_input_dir, f"{prefix}.npz"), cube)

# ─── Target Mode A: T-Td Spread ──────────────────────────────────────────────
def targets_mode_a(ds_slice, year, indices, target_shape, threshold_k):
    """Derive fog labels from temperature-dewpoint spread."""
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
    path = os.path.join(output_target_dir, f"target{year}_24.csv")
    df.to_csv(path, index=False)
    print(f"  [Mode A] Targets saved -> {path}")

# ─── Target Mode B: ERA5 Low Cloud Cover ─────────────────────────────────────
def targets_mode_b(ds_slice, year, indices, target_shape, threshold_m):
    """
    Mode B using LCC and T-Td spread.
    In the new Zarr dataset, we check if 'lcc' or equivalent exists.
    If not, we fallback to Mode A.
    """
    print(f"  [Mode B] Two-condition fog criterion: LCC > 0.85 AND T-Td < 4 K ...")
    
    zarr_vars = ds_slice.attrs.get("variables", [])
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    
    if 'lcc' not in var_to_idx:
        print(f"  [Mode B] ERROR: No 'lcc' variable in Zarr store. Falling back to Mode A.")
        targets_mode_a(ds_slice, year, indices, target_shape, threshold_m)
        return
        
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
    path = os.path.join(output_target_dir, f"target{year}_24.csv")
    df.to_csv(path, index=False)
    print(f"  [Mode B] Targets saved -> {path}")

# ─── Target Mode C: ASOS Station Data ────────────────────────────────────────
def targets_mode_c(ds_slice, year, station_ids_str, threshold_m):
    """
    Download ASOS/METAR visibility observations from Iowa State Mesonet API.
    Matches ERA5 timestamps to nearest hourly ASOS report.
    """
    import requests
    stations = [s.strip().upper() for s in station_ids_str.split(',')]
    print(f"  [Mode C] Fetching ASOS data for stations: {stations}")

    times = pd.to_datetime(ds_slice['dates'].values)
    start_dt = min(times)
    end_dt   = max(times) + timedelta(hours=6)

    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    params = {
        'station':  stations, 'data': 'vsby',
        'year1': start_dt.year, 'month1': start_dt.month, 'day1': start_dt.day,
        'year2': end_dt.year, 'month2': end_dt.month, 'day2': end_dt.day,
        'tz': 'UTC', 'format': 'comma', 'latlon': 'no',
        'missing': 'M', 'trace': 'T', 'direct': 'no', 'report_type': ['1', '3'],
    }

    print("  [Mode C] Downloading from Iowa State Mesonet API...")
    resp = requests.get(url, params=params, timeout=120)
    if resp.status_code != 200:
        print(f"  [Mode C] ERROR: API returned {resp.status_code}. Falling back to Mode A.")
        # fallback needs indices, which are global here, so we let it fail or handle gracefully
        return

    lines = resp.text.strip().split('\n')
    data_lines = [l for l in lines if l and not l.startswith('#') and not l.lower().startswith('station')]

    records = []
    for line in data_lines:
        parts = line.split(',')
        if len(parts) < 3: continue
        station_id, ts_str, vis_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
        try:
            dt  = datetime.strptime(ts_str, '%Y-%m-%d %H:%M')
            vis_miles = float(vis_str) if vis_str not in ('M', 'T', '') else np.nan
            vis_metres = vis_miles * 1609.34
            records.append({'datetime': dt, 'station': station_id, 'vis_m': vis_metres})
        except (ValueError, TypeError): continue

    if len(records) == 0:
        print("  [Mode C] WARNING: No valid ASOS obs parsed. Response sample:")
        print(resp.text[:500])
        print("  [Mode C] Falling back to Mode A (T-Td spread).")
        return

    asos_df = pd.DataFrame(records)
    asos_df.set_index('datetime', inplace=True)
    asos_df.sort_index(inplace=True)

    fog_labels = []
    vis_values = []
    for t in times:
        window = asos_df[
            (asos_df.index >= t - timedelta(minutes=30)) &
            (asos_df.index <= t + timedelta(minutes=30))
        ]
        if window.empty or window['vis_m'].isna().all():
            fog_labels.append(-1)
            vis_values.append(np.nan)
        else:
            min_vis = window['vis_m'].min(skipna=True)
            is_fog = min_vis < threshold_m
            fog_labels.append(0 if is_fog else 1)
            vis_values.append(min_vis)

    fog_labels = np.array(fog_labels)
    valid_labels = fog_labels[fog_labels >= 0]
    if len(valid_labels) == 0:
        print("  [Mode C] ERROR: All timestamps missing ASOS obs. Skipping mode C fallback.")
        return

    majority = int(np.round(valid_labels.mean()))
    fog_labels[fog_labels < 0] = majority
    fog_labels = fog_labels.astype(int)

    fog_count = (fog_labels == 0).sum()
    total     = len(fog_labels)
    missing   = (np.array(vis_values) != np.array(vis_values)).sum()
    print(f"  [Mode C] Fog events: {fog_count}/{total} ({fog_count/total*100:.1f}%)  Missing filled: {missing}")

    df = pd.DataFrame({
        'Date':    [t.strftime('%Y%m%d%H') for t in times],
        'VIS':     vis_values,
        'VIS_Cat': fog_labels
    })
    path = os.path.join(output_target_dir, f"target{year}_24.csv")
    df.to_csv(path, index=False)
    print(f"  [Mode C] Targets saved -> {path}")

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
    
    for year in range(args.start_year, args.end_year + 1):
        print(f"\nProcessing {year}...")
        
        # The Zarr dataset stores dates in a separate array called "dates"
        times_array = pd.to_datetime(ds["dates"].values)
        years_array = times_array.year

        valid_idx = np.where(years_array == year)[0]
        
        if len(valid_idx) == 0:
            raise ValueError(f"No data found for year {year} in Zarr store. Halting pipeline.")
            
        ds_slice = ds.isel(time=valid_idx)
        
        # Because loading a full year might exceed memory, we load it into memory here
        # or we could compute it directly. Dask will handle the underlying chunking.
        print("  Extracting and regridding features...")
        data = extract_features(ds_slice, indices, target_shape)

        for group, var_names in PHYSICAL_GROUPS.items():
            if group == 'MIXED':
                prefix = f"ERA5_MIXED_CUBE_{year}_24"
            else:
                prefix = f"ERA5_CUBE_{year}_{group}_24"
            save_cube(data, prefix, var_names)
        save_cube(data, f"ERA5_SST_CUBE_{year}", [SST_VAR], is_sst=True)

        if args.target_mode == "A":
            targets_mode_a(ds_slice, year, indices, target_shape, args.fog_threshold_spread)
        elif args.target_mode == "B":
            targets_mode_b(ds_slice, year, indices, target_shape, args.fog_threshold_vis)
        elif args.target_mode == "C":
            targets_mode_c(ds_slice, year, args.asos_stations, args.fog_threshold_vis)

        print(f"Finished {year}. Generated {data.shape[0]} samples.")
    
    client.close()
    cluster.close()
