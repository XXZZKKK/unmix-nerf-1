"""
Create a sparse version of transforms.json for faster training.
Uniformly samples 20 train + 20 eval frames from the full dataset.
"""
import json
import numpy as np
import os
import shutil

src = r"G:\vscode_git\UnMix-NeRF-1\data\processed\hotdog\transforms.json"
dst_dir = r"G:\vscode_git\UnMix-NeRF-1\data\processed\hotdog_sparse"
dst = os.path.join(dst_dir, "transforms.json")

NUM_TRAIN = 20
NUM_EVAL = 20

with open(src, "r") as f:
    meta = json.load(f)

train_frames = [fr for fr in meta["frames"] if "train" in fr["file_path"]]
eval_frames = [fr for fr in meta["frames"] if "eval" in fr["file_path"]]

print(f"Original: Train={len(train_frames)}, Eval={len(eval_frames)}")

# Uniform sampling
np.random.seed(42)
train_indices = np.sort(np.round(np.linspace(0, len(train_frames) - 1, NUM_TRAIN)).astype(int))
eval_indices = np.sort(np.round(np.linspace(0, len(eval_frames) - 1, NUM_EVAL)).astype(int))

sampled_train = [train_frames[i] for i in train_indices]
sampled_eval = [eval_frames[i] for i in eval_indices]

print(f"Sampled: Train={len(sampled_train)}, Eval={len(sampled_eval)}")
print("Train samples:", [f["file_path"] for f in sampled_train])
print("Eval samples:", [f["file_path"] for f in sampled_eval])

# Build sparse transforms.json - keep all metadata, just reduce frames
sparse_meta = {k: v for k, v in meta.items() if k != "frames"}
sparse_meta["frames"] = sampled_train + sampled_eval

# Create output directory structure with symlinks to avoid copying images
os.makedirs(dst_dir, exist_ok=True)

# Create symlinks for train and eval directories pointing to original data
src_dir = r"G:\vscode_git\UnMix-NeRF-1\data\processed\hotdog"
for subdir in ["train", "eval"]:
    link = os.path.join(dst_dir, subdir)
    target = os.path.join(src_dir, subdir)
    if not os.path.exists(link):
        # On Windows, use junction for directories
        os.system(f'mklink /J "{link}" "{target}"')
        print(f"Created junction: {link} -> {target}")

# Write sparse transforms
with open(dst, "w") as f:
    json.dump(sparse_meta, f, indent=4)

print(f"\nSparse transforms written to: {dst}")
print(f"Total frames: {len(sparse_meta['frames'])}")
