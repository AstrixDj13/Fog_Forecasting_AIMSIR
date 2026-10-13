import os
os.environ["LD_LIBRARY_PATH"] = "/lib64:/usr/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import sys
import argparse
import json
import glob
sys.path.append('./src')
from FogNet import FogNet
from fognet_data import FogNetDataset, load_split, sample_keys, load_norm_stats
import cnn_evaluate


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
# Re-create the run's samples from its run_summary.json (years, stations, lead time)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Re-evaluate a trained FogNet run.")
parser.add_argument("--run_dir", default=os.path.join((sorted(glob.glob("./base_case_output/Run_*")) or ["./base_case_output"])[-1], "seed_1"),
                    help="Folder with best_model.pth, norm_stats.npz and run_summary.json [default: seed_1 of the newest Run_* folder]")
subdir = os.path.join(parser.parse_args().run_dir, "")
with open(os.path.join(subdir, "run_summary.json")) as fh:
    run = json.load(fh)
horizon, stations, data_dir = run['lead_hours'], run['stations'], run.get('data_dir', './data/')
print(f"Run {subdir}: lead {horizon} h, stations {stations}")

tag = run.get('label_tag', '')
train_files, train_rows, train_t = load_split(data_dir, sample_keys(run['train_years'], stations), horizon, tag)
val_files,   val_rows,   val_t   = load_split(data_dir, sample_keys(run['val_years'], stations), horizon, tag)
test_files,  test_rows,  test_t  = load_split(data_dir, sample_keys(run['test_years'], stations), horizon, tag)
Training_targets, Validation_targets, Testing_targets = (t['VIS_Cat'].to_numpy() for t in (train_t, val_t, test_t))

device = get_device()

# Normalisation statistics saved by train.py from the training years
norm_stats = load_norm_stats(os.path.join(subdir, 'norm_stats.npz'))
train_dataset = FogNetDataset(train_files, train_rows, Training_targets, norm_stats, max_cache_files=2)
val_dataset   = FogNetDataset(val_files,   val_rows,   Validation_targets, norm_stats, max_cache_files=2)
test_dataset  = FogNetDataset(test_files,  test_rows,  Testing_targets, norm_stats, max_cache_files=2)

model = FogNet(*train_dataset.shapes, filters=run['filters'], dropout=run['dropout'], num_classes=2).to(device)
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
tables = dict(zip(cnn_evaluate.SPLIT_NAMES, [train_t, val_t, test_t]))
station_rows, _, station_thresholds = cnn_evaluate.station_score_table(
    {split: (ytrue, yprob, tables[split]['Station'].to_numpy()) for split, ytrue, yprob, _ in splits})
pd.DataFrame(station_rows).to_csv(os.path.join(subdir, 'station_scores.csv'), index=False)
print("Per-station thresholds: " + ", ".join(f"{st} {t:.3f}" for st, t in station_thresholds.items()))
for r in station_rows:
    if r['split'] != 'training':
        print(f"  {r['thresholds']:<12}{r['split']:<11}{r['station']:<6} HSS {fmt(r['HSS'])} ({r['fog']} fog)")
print(f"Reports saved to: {subdir}")
