'''
Program: train.py
Purpose: trains 3D CNN FogNet model from scratch (PyTorch version)
'''

#################
# Load packages #
#################
import os
import os.path
import gc
import resource
import functools
import random
import pandas
from optparse import OptionParser
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np

# FogNet packages
import utils
import cnn_evaluate
import sys
from FogNet import FogNet

def log_mem(tag):
    """Print current peak RSS memory usage."""
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[MEM] {tag}: {mb:.0f} MB", flush=True)

class ChunkSampler(Sampler):
    """
    Yields data indices by first shuffling the order of files (years), 
    and then shuffling the data indices within each file.
    
    This guarantees that the DataLoader only draws from one year at a time,
    eliminating cache thrashing while still randomizing the data order!
    """
    def __init__(self, dataset):
        self.dataset = dataset
        
    def __iter__(self):
        boundaries = [0] + self.dataset._cum_sizes
        file_indices = list(range(len(self.dataset._cum_sizes)))
        random.shuffle(file_indices)  # Shuffle order of years
        
        final_indices = []
        for fi in file_indices:
            start = boundaries[fi]
            end = boundaries[fi+1]
            chunk_indices = list(range(start, end))
            random.shuffle(chunk_indices)  # Shuffle rows within the year
            final_indices.extend(chunk_indices)
            
        return iter(final_indices)

    def __len__(self):
        return len(self.dataset)

class FogNetDataset(Dataset):
    """
    Cached-loading Dataset for compressed .npz cubes.

    Because np.savez_compressed produces zip archives, mmap_mode='r' is silently
    ignored and NumPy decompresses the full array anyway.  Instead we decompress
    each file ONCE and cache the result.  An LRU cache (max_cache_files per group)
    bounds memory: at most max_cache_files years are held in RAM simultaneously.

    With shuffle=True the DataLoader jumps between years unpredictably, so a
    cache_size >= num_years is needed to avoid thrashing.  The default (None)
    caches everything — equivalent to the old eager load but done on first access
    rather than all at once up front.
    """
    def __init__(self, file_groups, labels, max_cache_files=None):
        self.g1_files, self.g2_files, self.g3_files, \
        self.g4_files, self.mixed_files, self.mur_files = file_groups
        self._all_file_lists = [
            self.g1_files, self.g2_files, self.g3_files,
            self.g4_files, self.mixed_files, self.mur_files
        ]
        self._group_names = ['g1', 'g2', 'g3', 'g4', 'mixed', 'mur']

        # LRU cache: (group_idx, file_idx) -> decompressed ndarray
        # maxsize=None means unlimited (cache all files forever once loaded)
        cache_size = max_cache_files * len(self._all_file_lists) if max_cache_files else None
        self._array_cache = functools.lru_cache(maxsize=cache_size)(self._load_file)

        # Build cumulative sample index by probing g1 files
        self._cum_sizes = []
        running = 0
        for fi, fp in enumerate(self.g1_files):
            arr = self._array_cache(0, fi)   # group 0 = g1
            running += arr.shape[0]
            self._cum_sizes.append(running)
        self._total = self._cum_sizes[-1]

        # Record shapes for model init by actually simulating a row fetch
        # This guarantees the shape matches what __getitem__ produces
        self.g1_shape    = tuple(self._get_row(0, 0, 0).shape)
        self.g2_shape    = tuple(self._get_row(1, 0, 0).shape)
        self.g3_shape    = tuple(self._get_row(2, 0, 0).shape)
        self.g4_shape    = tuple(self._get_row(3, 0, 0).shape)
        self.mixed_shape = tuple(self._get_row(4, 0, 0).shape)
        self.mur_shape   = tuple(self._get_row(5, 0, 0).shape)

        # Ensure labels is a flat 1-D numpy array regardless of whether utils.targets
        # returns a numpy array, pandas Series, or list
        if hasattr(labels, 'values'):        # pandas Series / DataFrame column
            labels = labels.values
        labels = np.asarray(labels, dtype=np.int64).ravel()
        self.labels = torch.tensor(labels, dtype=torch.long)

    def _load_file(self, group_idx, fi):
        """Load one file. Prefers uncompressed .npy with mmap_mode='r' for speed."""
        fp = self._all_file_lists[group_idx][fi]
        npy_path = fp.replace('.npz', '.npy')
        
        if os.path.exists(npy_path):
            log_mem(f"[MEMMAP] mapping {self._group_names[group_idx]}/file_{fi} ({os.path.basename(npy_path)})")
            return np.load(npy_path, mmap_mode='r')
            
        log_mem(f"[Cache MISS] before decompressing {self._group_names[group_idx]}/file_{fi} ({os.path.basename(fp)})")
        arr = np.load(fp)['arr_0']   # no mmap_mode — file is compressed
        log_mem(f"[Cache MISS] after  decompressing {self._group_names[group_idx]}/file_{fi} — shape={arr.shape}")
        return arr

    def _file_and_local(self, idx):
        """Map global index -> (file_index, local_index)."""
        for fi, cum in enumerate(self._cum_sizes):
            if idx < cum:
                local = idx - (self._cum_sizes[fi - 1] if fi > 0 else 0)
                return fi, local
        raise IndexError(f"Index {idx} out of range ({self._total} total samples)")

    def _get_row(self, group_idx, fi, local):
        arr = self._array_cache(group_idx, fi)
        row = np.array(arr[local], dtype=np.float32)  # copy single row. shape: (H, W, D)
        if row.ndim == 3:
            # The raw data is (H, W, D). Keras CNNs expected (H, W, D, 1).
            row = np.expand_dims(row, axis=-1)
        if row.ndim == 4:                              # (H,W,D,C) -> (C,D,H,W)
            row = row.transpose(3, 2, 0, 1)
        return torch.from_numpy(row)

    def __len__(self):
        return self._total

    def __getitem__(self, idx):
        fi, local = self._file_and_local(idx)
        return (
            self._get_row(0, fi, local),   # g1
            self._get_row(1, fi, local),   # g2
            self._get_row(2, fi, local),   # g3
            self._get_row(3, fi, local),   # g4
            self._get_row(4, fi, local),   # mixed
            self._get_row(5, fi, local),   # mur
        ), self.labels[idx]


def predict(model, data_loader, device):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for inputs, _ in data_loader:
            inputs = [inp.to(device) for inp in inputs]
            outputs = model(*inputs)
            probs = torch.softmax(outputs, dim=1)
            all_preds.append(probs.cpu().numpy())
    return np.vstack(all_preds)

class DummyHistory:
    def __init__(self, t_loss, v_loss, t_acc, v_acc):
        self.history = {'loss': t_loss, 'val_loss': v_loss, 'accuracy': t_acc, 'val_accuracy': v_acc}

#################
# Parse options #
#################
parser = OptionParser()
# Project
parser.add_option("-n", "--name",
    help="Model name [default = %default].",
    default="test")

# Directories
parser.add_option("-d", "--directory",
    help="Fog dataset directory\n[default = %default].",
    default="/data1/fog/Dataset/") 
parser.add_option("-o", "--output_directory",
    help="Output results directory [default = %default].")
parser.add_option(      "--force",
    help="Force overwrite of existing output directory [default = %default].",
    default=False, action="store_true")

# Data
parser.add_option("-t", "--time_horizon",
    help="Prediction time horizon [default = %default].",
    default="24")
parser.add_option(      "--train_years",
    help="Comma-delimited list of training years [default = %default].",
    default="2013,2014,2015,2016,2017")
parser.add_option(      "--val_years",
    help="Comma-delimited list of validation years [default = %default].",
    default="2009,2010,2011,2012")
parser.add_option(      "--test_years",
    help="Comma-delimited list of testing years [default = %default].",
    default="2018,2019,2020")

# Fog definitions
parser.add_option("-v", "--visibility_class",
    help="Visibility class [default = %default].",
    default=0)

# Hyperparameters
parser.add_option("-b", "--batch_size",
    help="Training batch size [default = %default].",
    default=32, type="int")
parser.add_option("-e", "--epochs",
    help="Training epochs [default = %default].",
    default=30, type="int")
parser.add_option(      "--learning_rate",
    help="Learning rate [default = %default].",
    default=0.0001, type="float")
parser.add_option(      "--weight_penalty",
    help="Weight penalty [default = %default].",
    default=0.001, type="float")
parser.add_option(      "--filters",
    help="Number of filters [default = %default].",
    default=24, type="int")
parser.add_option(      "--dropout",
    help="Droput rate [default = %default].",
    default=0.3, type="float")
parser.add_option(      "--num_gpus",
    help="Number of GPUs to use [default = %default].",
    default=4, type="int")
(options, args) = parser.parse_args()

print("")
print("FogNet")
print("------")

model_name = options.name
print("Model name: {}".format(model_name))
horizon = options.time_horizon
print("Prediction horizon: {} hours".format(horizon))

visibilityClasses = [1600, 3200, 6400]
try:
    visibilityClass = int(options.visibility_class)
    assert (visibilityClass >= 0 and visibilityClass < len(visibilityClasses))
except:
    print("Invalid visibility class {}. Expected integer in range [0, {}]".format(
        visibilityClass, len(visibilityClasses)))
    print("Exiting...")
    exit(1)
print("Visibility class {} --> {}".format(visibilityClass, visibilityClasses[visibilityClass]))

dataDir = options.directory
if not os.path.isdir(dataDir):
    print("Cannot find data directory: {}".format(dataDir))
    print("Exiting...")
    exit(1)
print("Data directory: {}".format(dataDir))

outDir = options.output_directory
force=options.force
if outDir is None:
    print("Must specify an output directory with `-o`")
    print("Exiting...")
    exit(1)
if os.path.isdir(outDir) and force==False:
    print("Output directory {} already exists! Use '--force' to overwrite.".format(outDir))
    print("Exiting...")
    exit(1)
if not os.path.isdir(outDir):
    os.makedirs(outDir)
print("Output directory: {}".format(outDir))

trainYears = options.train_years.split(",")
print("Training years: {}".format(trainYears))
valYears = options.val_years.split(",")
print("Validation years: {}".format(valYears))
testYears = options.test_years.split(",")
print("Testing years: {}".format(testYears))

allYears = valYears + trainYears + testYears
start = 0
stop = len(valYears)
valYearIdxs = list(range(start, stop))
start = stop
stop = stop + len(trainYears)
trainYearIdxs = list(range(start, stop))
start = stop
stop = stop + len(testYears)
testYearIdxs = list(range(start, stop))

cubeDir = "{}/{}HOURS/INPUT/".format(dataDir, horizon)
targetDir = "{}/{}HOURS/TARGET/".format(dataDir, horizon)

batchSize = options.batch_size
epochs = options.epochs
learningRate = options.learning_rate
wd = options.weight_penalty
filters = options.filters
dropout = options.dropout
nGPU = options.num_gpus

print("Hyperparameters:")
print("    batch size: {}".format(batchSize))
print("    learning rate: {}".format(learningRate))
print("    weight penalty: {}".format(wd))
print("    number of filters: {}".format(filters))
print("    dropout rate: {}".format(dropout))

###########################
# Check available devices #
###########################
def _get_device():
    """Robust device detection that handles MIG GPUs and driver quirks."""
    # Allow manual override via environment variable
    force_cpu = os.environ.get('FOGNET_FORCE_CPU', '').lower() in ('1', 'true', 'yes')
    if force_cpu:
        print("Using device: cpu (forced via FOGNET_FORCE_CPU)")
        return torch.device('cpu')
    
    # Standard check
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f"Using device: {dev} ({torch.cuda.get_device_name(0)})")
        return dev
    
    # Fallback: try allocating a small tensor directly (works on some MIG setups)
    try:
        _ = torch.zeros(1).cuda()
        dev = torch.device('cuda')
        print(f"Using device: {dev} (MIG/driver quirk, forced allocation succeeded)")
        return dev
    except Exception as e:
        pass
    
    print("WARNING: No CUDA device found. Falling back to CPU. Training will be slow!")
    print("  If you have a GPU, ensure CUDA_VISIBLE_DEVICES is set correctly.")
    print("  For MIG: export CUDA_VISIBLE_DEVICES=MIG-<UUID>")
    return torch.device('cpu')

device = _get_device()

############################
# Setup input data rasters #
############################
nam_G1_template = "NETCDF_NAM_CUBE_{year}_PhG1_{horizon}.npz"
nam_G1_names = [nam_G1_template.format(year=year, horizon=horizon) for year in allYears]
nam_G2_template = "NETCDF_NAM_CUBE_{year}_PhG2_{horizon}.npz"
nam_G2_names = [nam_G2_template.format(year=year, horizon=horizon) for year in allYears]
nam_G3_template = "NETCDF_NAM_CUBE_{year}_PhG3_{horizon}.npz"
nam_G3_names = [nam_G3_template.format(year=year, horizon=horizon) for year in allYears]
nam_G4_template = "NETCDF_NAM_CUBE_{year}_PhG4_{horizon}.npz"
nam_G4_names = [nam_G4_template.format(year=year, horizon=horizon) for year in allYears]
mixed_file_template = "NETCDF_MIXED_CUBE_{year}_{horizon}.npz"
mixed_file_names = [mixed_file_template.format(year=year, horizon=horizon) for year in allYears]
mur_file_template = "NETCDF_SST_CUBE_{year}.npz"
mur_file_names = [mur_file_template.format(year=year) for year in allYears]
targets_file_template = "target{year}_{horizon}.csv"
targets_file_names = [targets_file_template.format(year=year, horizon=horizon) for year in allYears]

subdir_name = outDir + "/"
if not os.path.exists(subdir_name):
    os.makedirs(subdir_name)

# Load targets (CSV files — small, fine to keep in memory)
target_class = utils.targets(
    targets_file_names, trainYearIdxs, valYearIdxs, testYearIdxs,
    targetDir,
    visibilityClass,
)
target_list = target_class.binary_target()
Training_targets   = np.asarray(target_list[0], dtype=np.int64).ravel()
Validation_targets = np.asarray(target_list[2], dtype=np.int64).ravel()
Testing_targets    = np.asarray(target_list[4], dtype=np.int64).ravel()

################
# Train FogNet #
################
log_mem("before dataset construction")

# Build per-split file path lists (lazy dataset reads from disk, no concatenation)
def _year_files(template_fn, years):
    return [template_fn(y) for y in years]

train_g1    = _year_files(lambda y: os.path.join(cubeDir, nam_G1_template.format(year=y, horizon=horizon)),    [allYears[i] for i in trainYearIdxs])
train_g2    = _year_files(lambda y: os.path.join(cubeDir, nam_G2_template.format(year=y, horizon=horizon)),    [allYears[i] for i in trainYearIdxs])
train_g3    = _year_files(lambda y: os.path.join(cubeDir, nam_G3_template.format(year=y, horizon=horizon)),    [allYears[i] for i in trainYearIdxs])
train_g4    = _year_files(lambda y: os.path.join(cubeDir, nam_G4_template.format(year=y, horizon=horizon)),    [allYears[i] for i in trainYearIdxs])
train_mixed = _year_files(lambda y: os.path.join(cubeDir, mixed_file_template.format(year=y, horizon=horizon)),[allYears[i] for i in trainYearIdxs])
train_mur   = _year_files(lambda y: os.path.join(cubeDir, mur_file_template.format(year=y)),                   [allYears[i] for i in trainYearIdxs])

val_g1    = _year_files(lambda y: os.path.join(cubeDir, nam_G1_template.format(year=y, horizon=horizon)),    [allYears[i] for i in valYearIdxs])
val_g2    = _year_files(lambda y: os.path.join(cubeDir, nam_G2_template.format(year=y, horizon=horizon)),    [allYears[i] for i in valYearIdxs])
val_g3    = _year_files(lambda y: os.path.join(cubeDir, nam_G3_template.format(year=y, horizon=horizon)),    [allYears[i] for i in valYearIdxs])
val_g4    = _year_files(lambda y: os.path.join(cubeDir, nam_G4_template.format(year=y, horizon=horizon)),    [allYears[i] for i in valYearIdxs])
val_mixed = _year_files(lambda y: os.path.join(cubeDir, mixed_file_template.format(year=y, horizon=horizon)),[allYears[i] for i in valYearIdxs])
val_mur   = _year_files(lambda y: os.path.join(cubeDir, mur_file_template.format(year=y)),                   [allYears[i] for i in valYearIdxs])

test_g1    = _year_files(lambda y: os.path.join(cubeDir, nam_G1_template.format(year=y, horizon=horizon)),    [allYears[i] for i in testYearIdxs])
test_g2    = _year_files(lambda y: os.path.join(cubeDir, nam_G2_template.format(year=y, horizon=horizon)),    [allYears[i] for i in testYearIdxs])
test_g3    = _year_files(lambda y: os.path.join(cubeDir, nam_G3_template.format(year=y, horizon=horizon)),    [allYears[i] for i in testYearIdxs])
test_g4    = _year_files(lambda y: os.path.join(cubeDir, nam_G4_template.format(year=y, horizon=horizon)),    [allYears[i] for i in testYearIdxs])
test_mixed = _year_files(lambda y: os.path.join(cubeDir, mixed_file_template.format(year=y, horizon=horizon)),[allYears[i] for i in testYearIdxs])
test_mur   = _year_files(lambda y: os.path.join(cubeDir, mur_file_template.format(year=y)),                   [allYears[i] for i in testYearIdxs])

# ── How to tune max_cache_files ──────────────────────────────────────────────
# Each call to _load_file prints a [MEM] line before/after decompression.
# ── How to tune max_cache_files ──────────────────────────────────────────────
# We now use ChunkSampler for training, meaning the DataLoader only reads from 
# ONE year at a time before moving to the next. This prevents thrashing completely!
# With .npy mmaps, memory usage is virtually zero!
# ─────────────────────────────────────────────────────────────────────────────
N_TRAIN_YEARS = len(train_g1)
N_CACHE = 2   # Only 2 years needed in cache because of ChunkSampler!
print(f"Dataset cache: {N_CACHE} year-files per group (out of {N_TRAIN_YEARS} training years)", flush=True)

train_dataset = FogNetDataset(
    [train_g1, train_g2, train_g3, train_g4, train_mixed, train_mur],
    Training_targets,
    max_cache_files=N_CACHE
)
log_mem("after train_dataset (lazy, no full numpy copy)")

val_dataset = FogNetDataset(
    [val_g1, val_g2, val_g3, val_g4, val_mixed, val_mur],
    Validation_targets,
    max_cache_files=1   # Val set doesn't shuffle, so it only ever needs 1 year in memory!
)
log_mem("after val_dataset")

test_dataset = FogNetDataset(
    [test_g1, test_g2, test_g3, test_g4, test_mixed, test_mur],
    Testing_targets,
    max_cache_files=1  # Test set doesn't shuffle, so it only ever needs 1 year in memory!
)
log_mem("after test_dataset")

gc.collect()

train_sampler = ChunkSampler(train_dataset)
# Using num_workers=4 to parallelize batch creation.
# This works safely with the ChunkSampler keeping memory bounds strictly enforced!
train_loader      = DataLoader(train_dataset, batch_size=batchSize, sampler=train_sampler, num_workers=4, pin_memory=(device.type=='cuda'))
train_eval_loader = DataLoader(train_dataset, batch_size=batchSize, shuffle=False, num_workers=4, pin_memory=(device.type=='cuda'))
val_loader        = DataLoader(val_dataset,   batch_size=batchSize, shuffle=False, num_workers=4, pin_memory=(device.type=='cuda'))
test_loader       = DataLoader(test_dataset,  batch_size=batchSize, shuffle=False, num_workers=4, pin_memory=(device.type=='cuda'))

model = FogNet(
    input_nam_G1_shape=train_dataset.g1_shape,
    input_nam_G2_shape=train_dataset.g2_shape,
    input_nam_G3_shape=train_dataset.g3_shape,
    input_nam_G4_shape=train_dataset.g4_shape,
    input_nam_mixed_shape=train_dataset.mixed_shape,
    input_mur_shape=train_dataset.mur_shape,
    filters=filters, dropout=dropout, num_classes=2
).to(device)
log_mem("after model init")

optimizer = optim.Adam(model.parameters(), lr=learningRate, weight_decay=wd)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=4)

# Compute class weights to handle severe class imbalance
class_counts = np.bincount(Training_targets, minlength=2)
print(f"Training class counts (0=Fog, 1=Non-Fog): {class_counts}")
if np.any(class_counts == 0):
    weights = torch.ones(2)
else:
    # Inverse frequency weighting
    weights = torch.tensor([1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float32)
    weights = weights / weights.sum() * 2.0  # Normalize so they sum to 2
    
print(f"Applied class weights: {weights.numpy()}")
weights = weights.to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

best_val_loss = float('inf')
patience_counter = 0
patience = 15

train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in train_loader:
        inputs = [inp.to(device) for inp in inputs]
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(*inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * labels.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = [inp.to(device) for inp in inputs]
            labels = labels.to(device)
            outputs = model(*inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
            
    val_epoch_loss = val_loss / val_total
    val_epoch_acc = val_correct / val_total
    
    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)
    val_losses.append(val_epoch_loss)
    val_accs.append(val_epoch_acc)
    
    print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f} - accuracy: {epoch_acc:.4f} - val_loss: {val_epoch_loss:.4f} - val_accuracy: {val_epoch_acc:.4f}")
    
    # Step the learning rate scheduler based on validation loss
    scheduler.step(val_epoch_loss)
    
    if val_epoch_loss < best_val_loss:
        best_val_loss = val_epoch_loss
        patience_counter = 0
        torch.save(model.state_dict(), os.path.join(subdir_name, 'best_model.pth'))
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

# Load best model for evaluation
model.load_state_dict(torch.load(os.path.join(subdir_name, 'best_model.pth')))

history = DummyHistory(train_losses, val_losses, train_accs, val_accs)
loss_name = subdir_name + 'loss.png'
_ = cnn_evaluate.plot_loss_function(history, loss_name)

column_names = ["C0_Prob", "C1_Prob"]
y_training_cat_prob = predict(model, train_eval_loader, device)
VIS_Prob_TRAIN = pandas.DataFrame(y_training_cat_prob, columns = column_names)
VIS_Prob_TRAIN.to_csv(subdir_name + 'VIS_Prob_TRAIN.csv')

y_validation_cat_prob = predict(model, val_loader, device)
VIS_Prob_VALID = pandas.DataFrame(y_validation_cat_prob, columns = column_names)
VIS_Prob_VALID.to_csv(subdir_name + 'VIS_Prob_VALID.csv')

y_testing_cat_prob = predict(model, test_loader, device)
VIS_Prob_TEST = pandas.DataFrame(y_testing_cat_prob, columns = column_names)
VIS_Prob_TEST.to_csv(subdir_name + 'VIS_Prob_TEST.csv')

# --- Plot Confusion Matrices ---
cnn_evaluate.plot_confusion_matrix(Training_targets, y_training_cat_prob, subdir_name + 'Train_Confusion_Matrix.png', title="Train Confusion Matrix")
cnn_evaluate.plot_confusion_matrix(Validation_targets, y_validation_cat_prob, subdir_name + 'Val_Confusion_Matrix.png', title="Validation Confusion Matrix")
cnn_evaluate.plot_confusion_matrix(Testing_targets, y_testing_cat_prob, subdir_name + 'Test_Confusion_Matrix.png', title="Test Confusion Matrix")

# --- Generate XAI Saliency Map ---
def generate_saliency_map(mdl, d_loader, dev, save_name):
    import matplotlib.pyplot as plt
    mdl.eval()
    for inputs, labels in d_loader:
        fog_idx = (labels == 0).nonzero(as_tuple=True)[0]
        if len(fog_idx) == 0:
            continue
        idx = fog_idx[0]
        # Require gradients for the input tensors to compute saliency
        inputs_grad = [inp[idx:idx+1].clone().detach().to(dev).requires_grad_(True) for inp in inputs]
        outputs = mdl(*inputs_grad)
        score = outputs[0, 0] # Score for Fog class
        mdl.zero_grad()
        score.backward()
        
        # Saliency of the first input group (usually G1, the largest feature set)
        saliency = inputs_grad[0].grad.data.abs().squeeze().cpu().numpy()
        # Average across channels and depth to get 2D spatial focus map
        if saliency.ndim > 2:
            saliency_2d = np.mean(saliency, axis=(0, 1))
        else:
            saliency_2d = saliency
            
        plt.figure(figsize=(6,6))
        plt.imshow(saliency_2d, cmap='hot', interpolation='nearest')
        plt.colorbar(label='Gradient Magnitude')
        plt.title("CNN Spatial Saliency for Fog Prediction")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_name, dpi=150)
        plt.close()
        break

print("Generating XAI Saliency Map...")
generate_saliency_map(model, test_loader, device, subdir_name + 'XAI_Saliency_Map.png')

Tr_name   = subdir_name + model_name + '_training_report.txt'
val_name  = subdir_name + model_name + '_validation_report.txt'
test_name = subdir_name + model_name + '_testing_report.txt'

def write_metrics_report(ytrue, ypred, metric, filename):
    opt_thresh, acc_list, result_list = cnn_evaluate.skilled_metrics(ytrue, ypred, metric)
    with open(filename, 'w') as f:
        f.write(f'Optimal Threshold: {opt_thresh:.4f}\n')
        labels = ['Hit','Miss','FA','CR','POD','F','FAR','CSI','PSS','HSS','ORSS','CSS','SEDI']
        for label, val in zip(labels, acc_list):
            f.write(f'{label}: {val:.4f}\n' if not (val != val) else f'{label}: NaN\n')
    return opt_thresh, acc_list, result_list

def fmt(v):
    return f'{v:.4f}' if v == v else 'NaN'

training_threshold, tr_acc, _   = write_metrics_report(Training_targets, y_training_cat_prob, 'HSS', Tr_name)
_, val_acc, _                    = write_metrics_report(Validation_targets, y_validation_cat_prob, 'HSS', val_name)
_, test_acc, _                   = write_metrics_report(Testing_targets, y_testing_cat_prob, 'HSS', test_name)

print(f"\n=== Evaluation Results ===")
print(f"Train  -> HSS: {fmt(tr_acc[9])}, POD: {fmt(tr_acc[4])}, FAR: {fmt(tr_acc[6])}")
print(f"Valid  -> HSS: {fmt(val_acc[9])}, POD: {fmt(val_acc[4])}, FAR: {fmt(val_acc[6])}")
print(f"Test   -> HSS: {fmt(test_acc[9])}, POD: {fmt(test_acc[4])}, FAR: {fmt(test_acc[6])}")
print(f"Reports saved to: {subdir_name}")
