from __future__ import annotations

import argparse
import json
from pathlib import Path

import Imath
import numpy as np
import OpenEXR
import torch
from PIL import Image

from unmixnerf.utils.spec_to_rgb import ColourSystem


WAVELENGTHS = list(range(450, 651, 10))
SPLIT_MAP = {"train": "train", "val": "eval"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process cbox_sphere into UnMix-NeRF dataset layout.")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(r"G:\vscode_git\UnMix-NeRF-1\dataset_raw\cbox_sphere"),
        help="Source raw cbox_sphere directory.",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path(r"G:\vscode_git\UnMix-NeRF-1\data\processed\cbox_sphere"),
        help="Destination processed directory.",
    )
    return parser.parse_args()


def read_s0_exr(path: Path) -> np.ndarray:
    exr_file = OpenEXR.InputFile(str(path))
    header = exr_file.header()
    data_window = header["dataWindow"]
    width = data_window.max.x - data_window.min.x + 1
    height = data_window.max.y - data_window.min.y + 1
    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    channel = np.frombuffer(exr_file.channel("s0", pixel_type), dtype=np.float32).reshape(height, width)
    return np.clip(channel, 0.0, 1.0).astype(np.float32)


def build_cube(src_root: Path, raw_split: str, stem: str) -> np.ndarray:
    band_images = []
    for wavelength in WAVELENGTHS:
        exr_path = src_root / str(wavelength) / raw_split / f"{stem}.exr"
        if not exr_path.exists():
            raise FileNotFoundError(f"Missing spectral band file: {exr_path}")
        band_images.append(read_s0_exr(exr_path))
    cube = np.stack(band_images, axis=-1)
    cube = np.nan_to_num(cube, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(cube, 0.0, 1.0).astype(np.float32)


def spectral_to_srgb(cube: np.ndarray, converter: ColourSystem) -> np.ndarray:
    with torch.no_grad():
        rgb = converter(torch.from_numpy(cube))
    return np.clip(rgb.cpu().numpy(), 0.0, 1.0)


def camera_params(meta: dict, height: int, width: int) -> dict:
    camera_angle_x = float(meta["camera_angle_x"])
    focal = 0.5 * width / np.tan(0.5 * camera_angle_x)
    return {
        "camera_angle_x": camera_angle_x,
        "fl_x": float(focal),
        "fl_y": float(focal),
        "cx": width / 2.0,
        "cy": height / 2.0,
        "w": width,
        "h": height,
        "camera_model": "OPENCV",
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "wavelengths": WAVELENGTHS,
    }


def load_meta(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    args = parse_args()
    src_root: Path = args.src
    dst_root: Path = args.dst
    dst_root.mkdir(parents=True, exist_ok=True)
    (dst_root / "train").mkdir(parents=True, exist_ok=True)
    (dst_root / "eval").mkdir(parents=True, exist_ok=True)

    train_meta = load_meta(src_root / "transforms_train.json")
    val_meta = load_meta(src_root / "transforms_val.json")

    first_train_stem = Path(train_meta["frames"][0]["file_path"]).name
    sample_cube = build_cube(src_root, "train", first_train_stem)
    height, width = sample_cube.shape[:2]
    converter = ColourSystem(bands=WAVELENGTHS, cs="sRGB", device="cpu")

    merged_meta = camera_params(train_meta, height, width)
    merged_meta["frames"] = []

    for raw_split, meta in (("train", train_meta), ("val", val_meta)):
        output_split = SPLIT_MAP[raw_split]
        for index, frame in enumerate(meta["frames"], start=1):
            stem = Path(frame["file_path"]).name
            cube = build_cube(src_root, raw_split, stem)
            rgb = spectral_to_srgb(cube, converter)

            np.save(dst_root / output_split / f"{stem}.npy", cube.astype(np.float32))
            Image.fromarray((rgb * 255.0).round().astype(np.uint8)).save(dst_root / output_split / f"{stem}.png")

            merged_frame = dict(frame)
            merged_frame["file_path"] = f"./{output_split}/{stem}.png"
            merged_frame["hyperspectral_file_path"] = f"./{output_split}/{stem}.npy"
            merged_meta["frames"].append(merged_frame)
            print(f"[{raw_split}:{index:02d}/{len(meta['frames'])}] wrote {output_split}/{stem}.png and .npy")

    with open(dst_root / "transforms.json", "w", encoding="utf-8") as file:
        json.dump(merged_meta, file, indent=4)

    print(f"Done. Dataset written to: {dst_root}")


if __name__ == "__main__":
    main()
