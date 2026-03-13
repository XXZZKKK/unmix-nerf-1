"""
Convert all .npy hyperspectral files from float64 to float32.
This halves the file size (42 MiB -> 21 MiB per image) and eliminates
the dtype-conversion memory spike during training / evaluation.

Usage:
    python _convert_npy_to_float32.py
"""

import numpy as np
from pathlib import Path
import sys


def convert_directory(root: Path, dry_run: bool = False):
    npy_files = sorted(root.rglob("*.npy"))
    converted = 0
    skipped = 0
    for p in npy_files:
        arr = np.load(p, mmap_mode="r")
        if arr.dtype == np.float64:
            if dry_run:
                print(f"[would convert] {p}  shape={arr.shape}  {arr.nbytes/1048576:.1f} MiB")
            else:
                arr32 = arr.astype(np.float32)
                np.save(p, arr32)
                print(f"[converted] {p}  float64 -> float32  ({arr.nbytes/1048576:.1f} -> {arr32.nbytes/1048576:.1f} MiB)")
                del arr32
            converted += 1
        else:
            skipped += 1
        del arr
    print(f"\nDone. Converted: {converted}, Already float32 (skipped): {skipped}")


if __name__ == "__main__":
    data_root = Path("data/processed/hotdog")
    if not data_root.exists():
        print(f"Directory not found: {data_root}")
        sys.exit(1)

    if "--dry-run" in sys.argv:
        print("=== DRY RUN (no files will be modified) ===\n")
        convert_directory(data_root, dry_run=True)
    else:
        print(f"Converting all float64 .npy files under {data_root} to float32 ...\n")
        convert_directory(data_root, dry_run=False)
