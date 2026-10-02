import os
os.environ["LD_LIBRARY_PATH"] = "/lib64:/usr/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import sys
import argparse
import glob
sys.path.append('./src')
from FogNet import FogNet
from fognet_data import FogNetDataset, cube_files, load_norm_stats
import cnn_evaluate
import utils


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
parser = argparse.ArgumentParser(description="Re-evaluate a trained FogNet run.")
parser.add_argument("--run_dir", default=os.path.join((sorted(glob.glob("./base_case_output/Run_*")) or ["./base_case_output"])[-1], "seed_1"),
                    help="Folder with best_model.pth and norm_stats.npz [default: seed_1 of the newest Run_* folder]")
subdir = os.path.join(parser.parse_args().run_dir, "")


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

# Normalisation statistics saved by train.py from the training years
norm_stats = load_norm_stats(os.path.join(subdir, 'norm_stats.npz'))
train_dataset = FogNetDataset(cube_files(cubeDir, train_years, horizon), Training_targets, norm_stats, max_cache_files=4)
val_dataset   = FogNetDataset(cube_files(cubeDir, val_years, horizon),   Validation_targets, norm_stats, max_cache_files=len(val_years))
test_dataset  = FogNetDataset(cube_files(cubeDir, test_years, horizon),  Testing_targets, norm_stats, max_cache_files=len(test_years))

model = FogNet(*train_dataset.shapes, filters=48, dropout=0.4, num_classes=2).to(device)
model.load_state_dict(torch.load(os.path.join(subdir, 'best_model.pth'), map_location=device))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

y_train = predict(model, train_loader, device)
y_val   = predict(model, val_loader, device)
y_test  = predict(model, test_loader, device)

# Threshold chosen on training data, applied to val/test (paper Section 3.1)
threshold, (tr_acc, val_acc, test_acc) = cnn_evaluate.evaluate_with_training_threshold(
    (Training_targets, y_train), (Validation_targets, y_val), (Testing_targets, y_test))

splits = [('training', Training_targets, y_train, tr_acc),
          ('validation', Validation_targets, y_val, val_acc),
          ('testing', Testing_targets, y_test, test_acc)]
print(f"Threshold {threshold:.3f} (chosen on training data)")
for split, ytrue, yprob, scores in splits:
    cnn_evaluate.write_metrics_report(f"{subdir}BaseCase_S3_{split}_report.txt", threshold, scores, split)
    cnn_evaluate.plot_confusion_matrix(ytrue, yprob, f"{subdir}{split.capitalize()}_Confusion_Matrix.png",
                                       title=f"{split.capitalize()} Confusion Matrix", threshold=threshold)
    print(f"{split.capitalize():<11}-> HSS: {fmt(scores[9])}, PSS: {fmt(scores[8])}, POD: {fmt(scores[4])}, FAR: {fmt(scores[6])}")
print(f"Reports saved to: {subdir}")
