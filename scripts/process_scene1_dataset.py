from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import Imath
import numpy as np
import OpenEXR
import torch
from PIL import Image

from unmixnerf.utils.spec_to_rgb import ColourSystem


WAVELENGTHS = list(range(450, 651, 10))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert raw scene1 EXR views into UnMix-NeRF dataset format.")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(r"G:\vscode_git\UnMix-NeRF-1\dataset_raw\scene1"),
        help="Source scene directory containing exr/ and poses_bounds.npy",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path(r"G:\vscode_git\UnMix-NeRF-1\data\processed\scene1"),
        help="Destination processed dataset directory",
    )
    parser.add_argument("--train-count", type=int, default=26, help="Number of views assigned to train split.")
    parser.add_argument(
        "--channel-reduction",
        choices=("s0", "mean"),
        default="s0",
        help="How to collapse multi-channel EXR data into a single spectral band image.",
    )
    return parser.parse_args()


def read_exr_scalar(path: Path, reduction: str) -> np.ndarray:
    exr_file = OpenEXR.InputFile(str(path))
    header = exr_file.header()
    data_window = header["dataWindow"]
    width = data_window.max.x - data_window.min.x + 1
    height = data_window.max.y - data_window.min.y + 1
    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    channel_names = sorted(header["channels"].keys())
    channel_arrays = [
        np.frombuffer(exr_file.channel(channel_name, pixel_type), dtype=np.float32).reshape(height, width)
        for channel_name in channel_names
    ]
    stacked = np.stack(channel_arrays, axis=-1)
    if stacked.shape[-1] == 1 or reduction == "s0":
        return stacked[..., 0]
    return stacked.mean(axis=-1)


def build_spectral_cube(view_dir: Path, reduction: str) -> np.ndarray:
    band_images = []
    for wavelength in WAVELENGTHS:
        exr_path = view_dir / f"{wavelength}.exr"
        if not exr_path.exists():
            raise FileNotFoundError(f"Missing spectral band: {exr_path}")
        band_images.append(read_exr_scalar(exr_path, reduction))
    cube = np.stack(band_images, axis=-1).astype(np.float32)
    cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(cube, 0.0, 1.0).astype(np.float32)


def spectral_to_srgb(cube: np.ndarray) -> np.ndarray:
    converter = ColourSystem(bands=WAVELENGTHS, cs="sRGB", device="cpu")
    with torch.no_grad():
        rgb = converter(torch.from_numpy(cube))
    rgb = rgb.cpu().numpy()
    return np.clip(rgb, 0.0, 1.0)


def load_llff_poses(scene_dir: Path) -> tuple[np.ndarray, int, int, float]:
    poses_bounds = np.load(scene_dir / "poses_bounds.npy")
    poses = poses_bounds[:, :-2].reshape(-1, 3, 5).astype(np.float32)
    poses = np.concatenate([poses[:, :, 1:2], -poses[:, :, 0:1], poses[:, :, 2:5]], axis=2)
    height = int(round(float(poses[0, 0, 4])))
    width = int(round(float(poses[0, 1, 4])))
    focal = float(poses[0, 2, 4])
    return poses[:, :, :4], height, width, focal


def make_transforms(dst_dir: Path, poses: np.ndarray, height: int, width: int, focal: float, train_count: int) -> dict:
    frames = []
    for index, pose in enumerate(poses):
        split = "train" if index < train_count else "eval"
        frame_id = index + 1
        stem = f"r_{frame_id:03d}"
        relative_png = f"./{split}/{stem}.png"
        relative_npy = f"./{split}/{stem}.npy"
        pose_4x4 = np.eye(4, dtype=np.float32)
        pose_4x4[:3, :4] = pose
        frames.append(
            {
                "file_path": relative_png,
                "hyperspectral_file_path": relative_npy,
                "transform_matrix": pose_4x4.tolist(),
            }
        )

    camera_angle_x = 2.0 * math.atan(width / (2.0 * focal))
    return {
        "camera_angle_x": camera_angle_x,
        "fl_x": focal,
        "fl_y": focal,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "w": width,
        "h": height,
        "wavelengths": WAVELENGTHS,
        "frames": frames,
    }


def main() -> None:
    args = parse_args()
    src_dir: Path = args.src
    dst_dir: Path = args.dst
    exr_root = src_dir / "exr"

    view_dirs = sorted(path for path in exr_root.iterdir() if path.is_dir())
    if len(view_dirs) != 30:
        raise ValueError(f"Expected 30 views under {exr_root}, found {len(view_dirs)}")
    if not 0 < args.train_count < len(view_dirs):
        raise ValueError(f"train-count must be between 1 and {len(view_dirs) - 1}")

    poses, pose_height, pose_width, focal = load_llff_poses(src_dir)
    if len(poses) != len(view_dirs):
        raise ValueError(f"Pose count {len(poses)} does not match view count {len(view_dirs)}")

    (dst_dir / "train").mkdir(parents=True, exist_ok=True)
    (dst_dir / "eval").mkdir(parents=True, exist_ok=True)

    for index, view_dir in enumerate(view_dirs):
        split = "train" if index < args.train_count else "eval"
        frame_id = index + 1
        stem = f"r_{frame_id:03d}"
        cube = build_spectral_cube(view_dir, args.channel_reduction)
        if cube.shape[:2] != (pose_height, pose_width):
            raise ValueError(
                f"Image size mismatch for {view_dir.name}: EXR {cube.shape[:2]} vs poses {(pose_height, pose_width)}"
            )
        rgb = spectral_to_srgb(cube)

        np.save(dst_dir / split / f"{stem}.npy", cube.astype(np.float32))
        Image.fromarray((rgb * 255.0).round().astype(np.uint8)).save(dst_dir / split / f"{stem}.png")
        print(f"[{index + 1:02d}/{len(view_dirs)}] wrote {split}/{stem}.npy and {split}/{stem}.png")

    transforms = make_transforms(dst_dir, poses, pose_height, pose_width, focal, args.train_count)
    with open(dst_dir / "transforms.json", "w", encoding="utf-8") as file:
        json.dump(transforms, file, indent=4)

    print(f"Done. Dataset written to: {dst_dir}")


if __name__ == "__main__":
    main()
