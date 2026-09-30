"""
Loading of FogNet input cubes, shared by training, evaluation and XAI so that all
three apply exactly the same transform.

Each year has one cube per predictor group, written by prepare_base_case_data.py:
    ERA5_CUBE_{year}_PhG{1..5}_{horizon}.npz   array (T, H, W, D)
All groups are 32 x 32; FogNet resamples PhG5 (sea surface) to 384 x 384 itself.
D stacks each group's predictors at every input time (e.g. t-12 h, t-6 h, t).

Inputs are standardised per variable (per group and depth index) with the mean and
standard deviation of the training years. The paper does not describe its scaling;
these statistics are saved next to the trained model and reused at inference.
"""
import functools
import os

import numpy as np
import torch
from torch.utils.data import Dataset

GROUPS = ['PhG1', 'PhG2', 'PhG3', 'PhG4', 'PhG5']
CUBE_TEMPLATE = "ERA5_CUBE_{year}_{group}_{horizon}.npz"


def cube_files(cube_dir, years, horizon):
    """One list of per-year cube paths for each group, in GROUPS order."""
    return [[os.path.join(cube_dir, CUBE_TEMPLATE.format(year=y, group=g, horizon=horizon))
             for y in years] for g in GROUPS]


def load_cube(path):
    """Load a cube, preferring an uncompressed .npy (memory-mapped) next to the .npz."""
    npy_path = path.replace('.npz', '.npy')
    if os.path.exists(npy_path):
        return np.load(npy_path, mmap_mode='r')
    return np.load(path)['arr_0']


def compute_norm_stats(file_groups, chunk=64):
    """Per-variable mean and std over all samples and grid points of the given files."""
    stats = []
    for files in file_groups:
        total, total_sq, count = None, None, 0
        for path in files:
            arr = load_cube(path)
            for start in range(0, arr.shape[0], chunk):
                block = np.asarray(arr[start:start + chunk], dtype=np.float64)
                s = block.sum(axis=(0, 1, 2))
                sq = (block ** 2).sum(axis=(0, 1, 2))
                total = s if total is None else total + s
                total_sq = sq if total_sq is None else total_sq + sq
                count += block.shape[0] * block.shape[1] * block.shape[2]
        mean = total / count
        std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0.0))
        std[std < 1e-12] = 1.0
        stats.append((mean.astype(np.float32), std.astype(np.float32)))
    return stats


def save_norm_stats(path, stats):
    arrays = {}
    for g, (mean, std) in zip(GROUPS, stats):
        arrays[f"{g}_mean"], arrays[f"{g}_std"] = mean, std
    np.savez(path, **arrays)


def load_norm_stats(path):
    data = np.load(path)
    return [(data[f"{g}_mean"], data[f"{g}_std"]) for g in GROUPS]


class FogNetDataset(Dataset):
    """
    Lazily loads the 5 group cubes for a list of years and yields
    ((x_g1, ..., x_g5), label), each x of shape (1, D, H, W), standardised.

    Compressed .npz files cannot be memory-mapped, so each file is decompressed
    once and kept in an LRU cache of max_cache_files years per group.
    """
    def __init__(self, file_groups, labels, norm_stats, max_cache_files=None, log=None):
        assert len(file_groups) == len(GROUPS)
        self._file_groups = file_groups
        self._norm = norm_stats
        self._log = log or (lambda msg: None)
        cache_size = max_cache_files * len(GROUPS) if max_cache_files else None
        self._array_cache = functools.lru_cache(maxsize=cache_size)(self._load_file)

        # Cumulative sample counts per year, from the first group's cubes
        self._cum_sizes, running = [], 0
        for fi in range(len(file_groups[0])):
            running += self._array_cache(0, fi).shape[0]
            self._cum_sizes.append(running)
        self._total = self._cum_sizes[-1]

        # Model input shapes (C, D, H, W), from an actual transformed row
        self.shapes = [tuple(self._get_row(g, 0, 0).shape) for g in range(len(GROUPS))]

        if hasattr(labels, 'values'):
            labels = labels.values
        labels = np.asarray(labels, dtype=np.int64).ravel()
        if len(labels) != self._total:
            raise ValueError(f"{len(labels)} labels for {self._total} input samples")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def _load_file(self, group_idx, fi):
        path = self._file_groups[group_idx][fi]
        self._log(f"loading {GROUPS[group_idx]} {os.path.basename(path)}")
        return load_cube(path)

    def _file_and_local(self, idx):
        for fi, cum in enumerate(self._cum_sizes):
            if idx < cum:
                return fi, idx - (self._cum_sizes[fi - 1] if fi > 0 else 0)
        raise IndexError(f"Index {idx} out of range ({self._total} total samples)")

    def _get_row(self, group_idx, fi, local):
        mean, std = self._norm[group_idx]
        row = (np.asarray(self._array_cache(group_idx, fi)[local], dtype=np.float32) - mean) / std  # (H, W, D)
        return torch.from_numpy(np.ascontiguousarray(row.transpose(2, 0, 1)[None]))           # (1, D, H, W)

    def __len__(self):
        return self._total

    def __getitem__(self, idx):
        fi, local = self._file_and_local(idx)
        return tuple(self._get_row(g, fi, local) for g in range(len(GROUPS))), self.labels[idx]
