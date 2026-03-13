import json
m = json.load(open(r"G:\vscode_git\UnMix-NeRF-1\data\processed\hotdog\transforms.json"))
trains = [f for f in m["frames"] if "train" in f["file_path"]]
evals = [f for f in m["frames"] if "eval" in f["file_path"]]
print(f"Total frames: {len(m['frames'])}")
print(f"Train: {len(trains)}, Eval: {len(evals)}")
# show some sample paths
for f in trains[:3]:
    print(f"  train: {f['file_path']}")
for f in evals[:3]:
    print(f"  eval: {f['file_path']}")
