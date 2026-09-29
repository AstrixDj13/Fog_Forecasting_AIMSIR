import os
import glob
import numpy as np
import time

def main():
    data_dir = './data/24HOURS/INPUT'
    if not os.path.exists(data_dir):
        print(f"Error: {data_dir} not found.")
        return

    npz_files = glob.glob(os.path.join(data_dir, '*.npz'))
    print(f"Found {len(npz_files)} .npz files. Uncompressing to .npy to enable fast memory-mapping...")

    start_time = time.time()
    for i, f in enumerate(npz_files):
        npy_path = f.replace('.npz', '.npy')
        if os.path.exists(npy_path):
            print(f"[{i+1}/{len(npz_files)}] Skipping {os.path.basename(npy_path)} (already exists)")
            continue
        
        print(f"[{i+1}/{len(npz_files)}] Extracting {os.path.basename(f)} -> {os.path.basename(npy_path)} ... ", end="", flush=True)
        t0 = time.time()
        
        # Load compressed array
        data = np.load(f)['arr_0']
        
        # Save as uncompressed .npy
        np.save(npy_path, data)
        
        t1 = time.time()
        print(f"done in {t1-t0:.1f}s")

    print(f"All done in {(time.time() - start_time):.1f}s! You can now resume training at maximum speed.")

if __name__ == '__main__':
    main()
