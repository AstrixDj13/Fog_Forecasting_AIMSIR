import os

# --- MIG/CUDA driver-compat fix: must run BEFORE torch touches CUDA ---
os.environ["LD_LIBRARY_PATH"] = "/lib64:/usr/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
sys.path.append('./src')
from FogNet import FogNet


def transform_row(arr_slice):
    row = np.array(arr_slice, dtype=np.float32)
    if row.ndim == 3:
        row = np.expand_dims(row, axis=-1)
    if row.ndim == 4:
        row = row.transpose(3, 2, 0, 1)
    return torch.from_numpy(row).unsqueeze(0)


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
    device = get_device()

    # 1. Load targets, find fog events, and rank by model confidence later
    target_path = './data/24HOURS/TARGET/target2022_24.csv'
    targets_df = pd.read_csv(target_path)
    targets = targets_df['VIS_Cat'].values
    fog_indices = np.where(targets == 0)[0]
    if len(fog_indices) == 0:
        print("No fog events found in 2022 test data.")
        return
    print(f"Found {len(fog_indices)} fog events in test set.")

    # 2. Load the 6 inputs (memory-mapped)
    data_dir = './data/24HOURS/INPUT/'
    f_g1 = np.load(os.path.join(data_dir, 'NETCDF_NAM_CUBE_2022_PhG1_24.npy'), mmap_mode='r')
    f_g2 = np.load(os.path.join(data_dir, 'NETCDF_NAM_CUBE_2022_PhG2_24.npy'), mmap_mode='r')
    f_g3 = np.load(os.path.join(data_dir, 'NETCDF_NAM_CUBE_2022_PhG3_24.npy'), mmap_mode='r')
    f_g4 = np.load(os.path.join(data_dir, 'NETCDF_NAM_CUBE_2022_PhG4_24.npy'), mmap_mode='r')
    f_mix = np.load(os.path.join(data_dir, 'NETCDF_MIXED_CUBE_2022_24.npy'), mmap_mode='r')
    f_mur = np.load(os.path.join(data_dir, 'NETCDF_SST_CUBE_2022.npy'), mmap_mode='r')

    # 3. Model + weights
    def load_inputs(idx):
        t_g1 = transform_row(f_g1[idx]); t_g2 = transform_row(f_g2[idx])
        t_g3 = transform_row(f_g3[idx]); t_g4 = transform_row(f_g4[idx])
        t_mix = transform_row(f_mix[idx]); t_mur = transform_row(f_mur[idx])
        return [t_g1, t_g2, t_g3, t_g4, t_mix, t_mur]

    sample_inputs = load_inputs(fog_indices[0])
    model = FogNet(
        input_nam_G1_shape=tuple(sample_inputs[0].shape[1:]),
        input_nam_G2_shape=tuple(sample_inputs[1].shape[1:]),
        input_nam_G3_shape=tuple(sample_inputs[2].shape[1:]),
        input_nam_G4_shape=tuple(sample_inputs[3].shape[1:]),
        input_nam_mixed_shape=tuple(sample_inputs[4].shape[1:]),
        input_mur_shape=tuple(sample_inputs[5].shape[1:]),
        filters=24, dropout=0.3, num_classes=2
    ).to(device)
    model.load_state_dict(torch.load('./base_case_output/best_model.pth', map_location=device))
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

    save_path = './base_case_output/XAI_Saliency_Map_Standalone.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Done! XAI plot saved to {save_path}")


if __name__ == '__main__':
    main()