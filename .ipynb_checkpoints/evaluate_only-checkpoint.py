import os
os.environ["LD_LIBRARY_PATH"] = "/lib64:/usr/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

import functools
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import sys
sys.path.append('./src')
from FogNet import FogNet
import cnn_evaluate
import utils


# ---------------------------------------------------------------------------
# FogNetDataset — copied verbatim (transform logic) from train.py so that
# shapes/ordering exactly match what produced best_model.pth.
# ---------------------------------------------------------------------------
class FogNetDataset(torch.utils.data.Dataset):
    def __init__(self, file_groups, labels, max_cache_files=None):
        self.g1_files, self.g2_files, self.g3_files, \
        self.g4_files, self.mixed_files, self.mur_files = file_groups
        self._all_file_lists = [
            self.g1_files, self.g2_files, self.g3_files,
            self.g4_files, self.mixed_files, self.mur_files
        ]
        self._group_names = ['g1', 'g2', 'g3', 'g4', 'mixed', 'mur']

        cache_size = max_cache_files * len(self._all_file_lists) if max_cache_files else None
        self._array_cache = functools.lru_cache(maxsize=cache_size)(self._load_file)

        # Build cumulative sample index by probing g1 files
        self._cum_sizes = []
        running = 0
        for fi, fp in enumerate(self.g1_files):
            arr = self._array_cache(0, fi)
            running += arr.shape[0]
            self._cum_sizes.append(running)
        self._total = self._cum_sizes[-1]

        # Shapes computed via an actual transformed row (not raw array shape) —
        # this guarantees the shape matches what __getitem__ produces.
        self.g1_shape    = tuple(self._get_row(0, 0, 0).shape)
        self.g2_shape    = tuple(self._get_row(1, 0, 0).shape)
        self.g3_shape    = tuple(self._get_row(2, 0, 0).shape)
        self.g4_shape    = tuple(self._get_row(3, 0, 0).shape)
        self.mixed_shape = tuple(self._get_row(4, 0, 0).shape)
        self.mur_shape   = tuple(self._get_row(5, 0, 0).shape)

        if hasattr(labels, 'values'):        # pandas Series / DataFrame column
            labels = labels.values
        labels = np.asarray(labels, dtype=np.int64).ravel()
        self.labels = torch.tensor(labels, dtype=torch.long)

    def _load_file(self, group_idx, fi):
        """Load one file. Prefers uncompressed .npy with mmap_mode='r' for speed."""
        fp = self._all_file_lists[group_idx][fi]
        npy_path = fp.replace('.npz', '.npy')
        if os.path.exists(npy_path):
            return np.load(npy_path, mmap_mode='r')
        return np.load(fp)['arr_0']   # compressed fallback

    def _file_and_local(self, idx):
        for fi, cum in enumerate(self._cum_sizes):
            if idx < cum:
                local = idx - (self._cum_sizes[fi - 1] if fi > 0 else 0)
                return fi, local
        raise IndexError(f"Index {idx} out of range ({self._total} total samples)")

    def _get_row(self, group_idx, fi, local):
        arr = self._array_cache(group_idx, fi)
        row = np.array(arr[local], dtype=np.float32)   # (H, W, D)
        if row.ndim == 3:
            row = np.expand_dims(row, axis=-1)          # (H, W, D, 1)
        if row.ndim == 4:
            row = row.transpose(3, 2, 0, 1)              # -> (C, D, H, W)
        return torch.from_numpy(row)

    def __len__(self):
        return self._total

    def __getitem__(self, idx):
        fi, local = self._file_and_local(idx)
        return tuple(self._get_row(g, fi, local) for g in range(6)), self.labels[idx]


def predict(model, loader, device):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = [inp.to(device) for inp in inputs]
            probs = torch.softmax(model(*inputs), dim=1)
            all_preds.append(probs.cpu().numpy())
    return np.vstack(all_preds)


def fmt(v):
    return f'{v:.4f}' if v == v else 'NaN'


def write_metrics_report(ytrue, ypred, metric, filename):
    opt_thresh, acc_list, result_list = cnn_evaluate.skilled_metrics(ytrue, ypred, metric)
    with open(filename, 'w') as f:
        f.write(f'Optimal Threshold: {opt_thresh:.4f}\n')
        labels = ['Hit', 'Miss', 'FA', 'CR', 'POD', 'F', 'FAR', 'CSI', 'PSS', 'HSS', 'ORSS', 'CSS', 'SEDI']
        for label, val in zip(labels, acc_list):
            f.write(f'{label}: {val:.4f}\n' if not (val != val) else f'{label}: NaN\n')
    return opt_thresh, acc_list, result_list


def get_device():
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f"Using device: {dev} ({torch.cuda.get_device_name(0)})")
        return dev
    try:
        _ = torch.zeros(1).cuda()
        dev = torch.device('cuda')
        print(f"Using device: {dev} (MIG/driver quirk, forced allocation succeeded)")
        return dev
    except Exception:
        pass
    print("WARNING: No CUDA device found. Falling back to CPU.")
    return torch.device('cpu')


# ---------------------------------------------------------------------------
# Match the exact setup used for training (years, horizon, dirs)
# ---------------------------------------------------------------------------
horizon = "24"
train_years = "2011,2012,2013,2014,2015,2016,2017,2019,2021".split(",")
val_years   = "2018,2020".split(",")
test_years  = "2022".split(",")
all_years   = val_years + train_years + test_years

cubeDir   = f"./data/{horizon}HOURS/INPUT/"
targetDir = f"./data/{horizon}HOURS/TARGET/"

# NOTE: templates use .npz to match train.py's originals — FogNetDataset._load_file
# will automatically prefer the faster memory-mapped .npy file if it exists on disk.
g1t   = "NETCDF_NAM_CUBE_{year}_PhG1_{horizon}.npz"
g2t   = "NETCDF_NAM_CUBE_{year}_PhG2_{horizon}.npz"
g3t   = "NETCDF_NAM_CUBE_{year}_PhG3_{horizon}.npz"
g4t   = "NETCDF_NAM_CUBE_{year}_PhG4_{horizon}.npz"
mixt  = "NETCDF_MIXED_CUBE_{year}_{horizon}.npz"
murt  = "NETCDF_SST_CUBE_{year}.npz"


def build_files(years):
    return [
        [os.path.join(cubeDir, g1t.format(year=y, horizon=horizon)) for y in years],
        [os.path.join(cubeDir, g2t.format(year=y, horizon=horizon)) for y in years],
        [os.path.join(cubeDir, g3t.format(year=y, horizon=horizon)) for y in years],
        [os.path.join(cubeDir, g4t.format(year=y, horizon=horizon)) for y in years],
        [os.path.join(cubeDir, mixt.format(year=y, horizon=horizon)) for y in years],
        [os.path.join(cubeDir, murt.format(year=y)) for y in years],
    ]


target_class = utils.targets(
    [f"target{y}_{horizon}.csv" for y in all_years],
    list(range(len(val_years), len(val_years) + len(train_years))),
    list(range(len(val_years))),
    list(range(len(val_years) + len(train_years),
               len(val_years) + len(train_years) + len(test_years))),
    targetDir, 0
)
target_list = target_class.binary_target()
Training_targets   = target_list[0]
Validation_targets = target_list[2]
Testing_targets    = target_list[4]

device = get_device()

train_dataset = FogNetDataset(build_files(train_years), Training_targets, max_cache_files=4)
val_dataset   = FogNetDataset(build_files(val_years),   Validation_targets, max_cache_files=len(val_years))
test_dataset  = FogNetDataset(build_files(test_years),  Testing_targets, max_cache_files=len(test_years))

model = FogNet(
    input_nam_G1_shape=train_dataset.g1_shape,
    input_nam_G2_shape=train_dataset.g2_shape,
    input_nam_G3_shape=train_dataset.g3_shape,
    input_nam_G4_shape=train_dataset.g4_shape,
    input_nam_mixed_shape=train_dataset.mixed_shape,
    input_mur_shape=train_dataset.mur_shape,
    filters=24, dropout=0.3, num_classes=2
).to(device)
model.load_state_dict(torch.load('./base_case_output/best_model.pth', map_location=device))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

y_train = predict(model, train_loader, device)
y_val   = predict(model, val_loader, device)
y_test  = predict(model, test_loader, device)

subdir = './base_case_output/'
_, tr_acc, _   = write_metrics_report(Training_targets,   y_train, 'HSS', subdir + 'BaseCase_S3_training_report.txt')
_, val_acc, _  = write_metrics_report(Validation_targets, y_val,   'HSS', subdir + 'BaseCase_S3_validation_report.txt')
_, test_acc, _ = write_metrics_report(Testing_targets,    y_test,  'HSS', subdir + 'BaseCase_S3_testing_report.txt')

print(f"Train  -> HSS: {fmt(tr_acc[9])}, POD: {fmt(tr_acc[4])}, FAR: {fmt(tr_acc[6])}")
print(f"Valid  -> HSS: {fmt(val_acc[9])}, POD: {fmt(val_acc[4])}, FAR: {fmt(val_acc[6])}")
print(f"Test   -> HSS: {fmt(test_acc[9])}, POD: {fmt(test_acc[4])}, FAR: {fmt(test_acc[6])}")
print(f"Reports saved to: {subdir}")