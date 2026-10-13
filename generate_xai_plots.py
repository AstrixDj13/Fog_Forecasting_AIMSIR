import os

# --- MIG/CUDA driver-compat fix: must run BEFORE torch touches CUDA ---
os.environ["LD_LIBRARY_PATH"] = "/lib64:/usr/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import argparse
import json
import glob
sys.path.append('./src')
from FogNet import FogNet
from fognet_data import FogNetDataset, load_split, load_norm_stats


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


def safe_saliency_2d(saliency):
    """Robustly collapse an arbitrary-ndim saliency array to 2D (H, W)."""
    if saliency.ndim > 2:
        return saliency.reshape(-1, *saliency.shape[-2:]).mean(axis=0)
    elif saliency.ndim == 1:
        return None  # degenerate — caller should skip
    return saliency


def main():
    parser = argparse.ArgumentParser(description="Saliency map for a trained FogNet run.")
    parser.add_argument("--run_dir", default=os.path.join((sorted(glob.glob("./base_case_output/Run_*")) or ["./base_case_output"])[-1], "seed_1"),
                        help="Folder with best_model.pth and norm_stats.npz [default: seed_1 of the newest Run_* folder]")
    parser.add_argument("--station", default=None, help="Station of the test sample [default: first station of the run]")
    args = parser.parse_args()
    run_dir = args.run_dir
    device = get_device()

    # 1. Test samples of the run (first test year, chosen station), standardised as in training
    with open(os.path.join(run_dir, "run_summary.json")) as fh:
        run = json.load(fh)
    station = args.station or run['stations'][0]
    key = f"{run['test_years'][0]}_{station}"
    files, rows, targets_df = load_split(run.get('data_dir', './data/'), [key], run['lead_hours'], run.get('label_tag', ''))
    targets = targets_df['VIS_Cat'].values
    fog_indices = np.where(targets == 0)[0]
    if len(fog_indices) == 0:
        print(f"No fog events found in {key}.")
        return
    print(f"Found {len(fog_indices)} fog events in {key} (lead {run['lead_hours']} h).")
    norm_stats = load_norm_stats(os.path.join(run_dir, 'norm_stats.npz'))
    dataset = FogNetDataset(files, rows, targets, norm_stats, max_cache_files=1)

    def load_inputs(idx):
        return [x.unsqueeze(0) for x in dataset[idx][0]]

    # 3. Model + weights
    model = FogNet(*dataset.shapes, filters=run['filters'], dropout=run['dropout'], num_classes=2).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, 'best_model.pth'), map_location=device))
    model.eval()

    # 4. Scan fog events, pick one where the model is NOT saturated (prob closer to 0.5)
    best_idx, best_gap = None, float('inf')
    with torch.no_grad():
        for idx in fog_indices[:20]:  # check up to 20 candidates
            inputs = [inp.to(device) for inp in load_inputs(idx)]
            probs = torch.softmax(model(*inputs), dim=1)[0]
            gap = abs(probs[0].item() - 0.5)  # distance from decision boundary
            if gap < best_gap:
                best_gap, best_idx = gap, idx
                best_probs = probs.cpu().numpy()

    print(f"Selected index {best_idx} — Fog prob: {best_probs[0]:.4f}, No-Fog prob: {best_probs[1]:.4f}")

    inputs = load_inputs(best_idx)
    inputs_grad = [inp.clone().detach().to(device).requires_grad_(True) for inp in inputs]

    # 5. Forward + backward for saliency
    outputs = model(*inputs_grad)
    print("Raw logits:", outputs.detach().cpu().numpy())
    score = outputs[0, 0]
    model.zero_grad()
    score.backward()

    saliency = inputs_grad[0].grad.data.abs().squeeze().cpu().numpy()
    print("Saliency raw shape:", saliency.shape, "min/max/mean:",
          saliency.min(), saliency.max(), saliency.mean())

    saliency_2d = safe_saliency_2d(saliency)
    if saliency_2d is None:
        print(f"Saliency collapsed to 1D shape {saliency.shape} — cannot plot as image.")
        return

    # Percentile-based color scaling avoids single outlier pixels dominating
    vmin, vmax = np.percentile(saliency_2d, [1, 99])

    plt.figure(figsize=(6, 6))
    plt.imshow(saliency_2d, cmap='hot', interpolation='nearest', vmin=vmin, vmax=vmax)
    plt.colorbar(label='Gradient Magnitude')
    plt.title(f"CNN Spatial Saliency — idx {best_idx} (Fog prob={best_probs[0]:.2f})")
    plt.axis('off')
    plt.tight_layout()

    save_path = os.path.join(run_dir, 'XAI_Saliency_Map_Standalone.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Done! XAI plot saved to {save_path}")


if __name__ == '__main__':
    main()