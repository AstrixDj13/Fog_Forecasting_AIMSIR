'''
Program: train.py
Purpose: trains 3D CNN FogNet model from scratch (PyTorch version)
'''

#################
# Load packages #
#################
import os.path
import pandas
from optparse import OptionParser
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

# FogNet packages
import utils
import cnn_evaluate
import sys
from FogNet import FogNet

class FogNetDataset(Dataset):
    def __init__(self, data_list, labels):
        self.g1 = self._to_tensor(data_list[0])
        self.g2 = self._to_tensor(data_list[1])
        self.g3 = self._to_tensor(data_list[2])
        self.g4 = self._to_tensor(data_list[3])
        self.mixed = self._to_tensor(data_list[4])
        self.mur = self._to_tensor(data_list[5])
        self.labels = torch.tensor(labels, dtype=torch.long)

    def _to_tensor(self, arr):
        # Keras array is (N, H, W, D, C) -> PyTorch (N, C, D, H, W)
        t = torch.tensor(arr, dtype=torch.float32)
        return t.permute(0, 4, 3, 1, 2)

    def __len__(self):
        return self.g1.size(0)

    def __getitem__(self, idx):
        return (self.g1[idx], self.g2[idx], self.g3[idx], self.g4[idx], self.mixed[idx], self.mur[idx]), self.labels[idx]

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
    default=0.0009, type="float")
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

training_list   = utils.load_Cat_cube_data(nam_G1_names,
    nam_G2_names, nam_G3_names, nam_G4_names, mixed_file_names, mur_file_names, cubeDir, trainYearIdxs)
validation_list = utils.load_Cat_cube_data(nam_G1_names,
    nam_G2_names, nam_G3_names, nam_G4_names, mixed_file_names, mur_file_names, cubeDir, valYearIdxs)
testing_list    = utils.load_Cat_cube_data(nam_G1_names,
    nam_G2_names, nam_G3_names, nam_G4_names, mixed_file_names, mur_file_names, cubeDir, testYearIdxs)

target_class = utils.targets(
    targets_file_names, trainYearIdxs, valYearIdxs, testYearIdxs,
    targetDir,
    visibilityClass,
)
target_list = target_class.binary_target()

Training_targets = target_list[0]
Validation_targets = target_list[2]
Testing_targets = target_list[4]

subdir_name = outDir + "/"
if not os.path.exists(subdir_name):
    os.makedirs(subdir_name)

################
# Train FogNet #
################
train_dataset = FogNetDataset(training_list, Training_targets)
val_dataset = FogNetDataset(validation_list, Validation_targets)
test_dataset = FogNetDataset(testing_list, Testing_targets)

train_loader = DataLoader(train_dataset, batch_size=batchSize, shuffle=True)
train_eval_loader = DataLoader(train_dataset, batch_size=batchSize, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size=batchSize, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batchSize, shuffle=False)

model = FogNet(
    input_nam_G1_shape=train_dataset.g1.shape[1:],
    input_nam_G2_shape=train_dataset.g2.shape[1:],
    input_nam_G3_shape=train_dataset.g3.shape[1:],
    input_nam_G4_shape=train_dataset.g4.shape[1:],
    input_nam_mixed_shape=train_dataset.mixed.shape[1:],
    input_mur_shape=train_dataset.mur.shape[1:],
    filters=filters, dropout=dropout, num_classes=2
).to(device)

optimizer = optim.Adam(model.parameters(), lr=learningRate, weight_decay=wd)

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
patience = 5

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
