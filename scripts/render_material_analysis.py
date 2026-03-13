"""
渲染并导出 abundance 的材料分析特征图。

仅输出：
1. Material Mixing Entropy Map
2. Abundance Spatial Gradient Map

使用方式：
    python scripts/render_material_analysis.py --config-path <config.yml路径>
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import sys
from contextlib import nullcontext
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def patch_posixpath_for_windows() -> None:
    """兼容读取由 Linux 训练环境保存的 config.yml。"""
    if os.name == "nt":
        pathlib.PosixPath = pathlib.WindowsPath


def configure_utf8_console_io() -> None:
    """避免 Windows 控制台输出 Unicode 时触发编码错误。"""
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Render material analysis maps from trained UnMix-NeRF results.")
    parser.add_argument("--config-path", type=str, required=True, help="Path to the config.yml file.")
    parser.add_argument("--split", type=str, default="eval", choices=["train", "eval"], help="Data split to render.")
    parser.add_argument("--max-images", type=int, default=-1, help="Maximum number of images to process.")
    parser.add_argument("--eps", type=float, default=1e-6, help="Epsilon for stable entropy computation.")
    parser.add_argument(
        "--gradient-aggregation",
        type=str,
        default="l2",
        choices=["l2", "sum"],
        help="How to aggregate multi-channel gradients.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Default: <config_dir>/rendered_outputs_material_analysis",
    )
    return parser.parse_args()


def normalize_abundances_per_pixel(abundances: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """将每个像素的 abundance 向量归一化到通道和为 1。"""
    abundances = torch.clamp(abundances, min=0.0)
    abundance_sum = abundances.sum(dim=-1, keepdim=True)
    normalized = abundances / (abundance_sum + eps)
    valid_mask = (abundance_sum > eps).to(abundances.dtype)
    return normalized * valid_mask


def compute_material_mixing_entropy(abundances: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """基于香农熵计算每个像素位置的材料混合度。"""
    return -(abundances * torch.log(abundances + eps)).sum(dim=-1)


def compute_abundance_gradient_map(abundances: torch.Tensor, aggregation: str = "l2") -> torch.Tensor:
    """使用 Sobel 算子计算 abundance 空间梯度，并聚合成单通道特征图。"""
    num_materials = abundances.shape[-1]
    abundance_nchw = abundances.permute(2, 0, 1).unsqueeze(0).to(torch.float32)

    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    kernel_x = sobel_x.view(1, 1, 3, 3).repeat(num_materials, 1, 1, 1)
    kernel_y = sobel_y.view(1, 1, 3, 3).repeat(num_materials, 1, 1, 1)

    abundance_padded = F.pad(abundance_nchw, (1, 1, 1, 1), mode="replicate")
    grad_x = F.conv2d(abundance_padded, kernel_x, groups=num_materials)
    grad_y = F.conv2d(abundance_padded, kernel_y, groups=num_materials)
    grad_mag_per_channel = torch.sqrt(grad_x.square() + grad_y.square() + 1e-12).squeeze(0)

    if aggregation == "sum":
        return grad_mag_per_channel.sum(dim=0)
    return torch.sqrt(grad_mag_per_channel.square().sum(dim=0) + 1e-12)


def normalize_entropy_map(entropy_map: np.ndarray, num_materials: int) -> np.ndarray:
    """使用理论最大熵 log(K) 将熵图归一化到 [0, 1]。"""
    if num_materials <= 1:
        return np.zeros_like(entropy_map, dtype=np.float32)
    max_entropy = float(math.log(num_materials))
    return np.clip(entropy_map.astype(np.float32) / max(max_entropy, 1e-12), 0.0, 1.0)


def normalize_minmax(feature_map: np.ndarray) -> np.ndarray:
    """对任意二维特征图做 min-max 归一化。"""
    feature_map = feature_map.astype(np.float32)
    min_value = float(np.min(feature_map))
    max_value = float(np.max(feature_map))
    if max_value - min_value < 1e-12:
        return np.zeros_like(feature_map, dtype=np.float32)
    return np.clip((feature_map - min_value) / (max_value - min_value), 0.0, 1.0)


def save_feature_map_png(feature_map: np.ndarray, save_path: Path, title: str, cmap: str) -> None:
    """保存带 colorbar 的二维特征图。"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    im = ax.imshow(feature_map, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.axis("off")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized value", rotation=270, labelpad=18)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def update_config_paths_for_local_runtime(config, config_path: Path):
    """将 config 中的路径修正为当前本地目录结构。"""
    result_dir = config_path.parent.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    local_data_root = repo_root / "data" / "processed"
    checkpoint_dir = result_dir / "nerfstudio_models"

    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"No checkpoint directory found at {checkpoint_dir}")

    # 直接绑定 checkpoint 目录，避免依赖 RESULT_DIR 的层级结构。
    config.get_base_dir = lambda: result_dir
    config.get_checkpoint_dir = lambda: checkpoint_dir
    config.load_dir = checkpoint_dir

    dataparser = config.pipeline.datamanager.dataparser
    scene_name = None
    if getattr(dataparser, "data", None) is not None:
        scene_name = Path(dataparser.data).name
    if not scene_name:
        scene_name = str(config.experiment_name).split("-t", 1)[0]

    candidate_data_dir = local_data_root / scene_name
    if candidate_data_dir.exists():
        dataparser.data = candidate_data_dir
        config.pipeline.datamanager.data = candidate_data_dir
        print(f"Using local dataset path: {candidate_data_dir}", flush=True)
    else:
        print(f"Local dataset path not found, keeping config path: {getattr(dataparser, 'data', None)}", flush=True)
    return config


def maybe_autocast(device: torch.device):
    """仅在 CUDA 上启用 autocast。"""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=True)
    return nullcontext()


def main() -> None:
    configure_utf8_console_io()
    patch_posixpath_for_windows()
    args = parse_args()

    config_path = Path(args.config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if args.output_dir:
        output_base = Path(args.output_dir).resolve()
    else:
        output_base = config_path.parent / "rendered_outputs_material_analysis"

    dirs = {
        "entropy_png": output_base / "material_entropy",
        "gradient_png": output_base / "material_gradient",
        "features_npy": output_base / "material_features_npy",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    print(f"Loading config from: {config_path}", flush=True)
    print(f"Output directory: {output_base}", flush=True)

    from nerfstudio.utils.eval_utils import eval_setup

    config, pipeline, checkpoint_path, step = eval_setup(
        config_path,
        update_config_callback=lambda cfg: update_config_paths_for_local_runtime(cfg, config_path),
    )
    print(f"Loaded checkpoint: {checkpoint_path} (step {step})", flush=True)

    pipeline.eval()
    model = pipeline.model
    device = model.device
    datamanager = pipeline.datamanager

    if args.split == "eval":
        dataset = datamanager.eval_dataset
    else:
        dataset = datamanager.train_dataset

    num_images = len(dataset)
    if args.max_images > 0:
        num_images = min(num_images, args.max_images)

    print(f"Rendering material analysis for {num_images} images from '{args.split}' split...", flush=True)
    for idx in range(num_images):
        print(f"\n--- Processing image {idx + 1}/{num_images} ---", flush=True)
        camera = dataset.cameras[idx : idx + 1].to(device)

        with torch.no_grad(), maybe_autocast(device):
            outputs = model.get_outputs_for_camera(camera)

        if "abundances" not in outputs:
            raise KeyError("Model outputs do not contain 'abundances'.")

        abundances_torch = outputs["abundances"].cpu().to(torch.float32)
        normalized_abundances_torch = normalize_abundances_per_pixel(abundances_torch, eps=args.eps)
        n_classes = normalized_abundances_torch.shape[-1]

        entropy_map = compute_material_mixing_entropy(normalized_abundances_torch, eps=args.eps).numpy()
        entropy_map_norm = normalize_entropy_map(entropy_map, num_materials=n_classes)
        np.save(dirs["features_npy"] / f"{idx:04d}_entropy_raw.npy", entropy_map.astype(np.float32))
        np.save(dirs["features_npy"] / f"{idx:04d}_entropy_norm.npy", entropy_map_norm.astype(np.float32))
        save_feature_map_png(
            entropy_map_norm,
            dirs["entropy_png"] / f"{idx:04d}_entropy.png",
            title=f"Material Mixing Entropy (Image {idx})",
            cmap="plasma",
        )

        gradient_map = compute_abundance_gradient_map(
            normalized_abundances_torch, aggregation=args.gradient_aggregation
        ).numpy()
        gradient_map_norm = normalize_minmax(gradient_map)
        np.save(dirs["features_npy"] / f"{idx:04d}_gradient_raw.npy", gradient_map.astype(np.float32))
        np.save(dirs["features_npy"] / f"{idx:04d}_gradient_norm.npy", gradient_map_norm.astype(np.float32))
        save_feature_map_png(
            gradient_map_norm,
            dirs["gradient_png"] / f"{idx:04d}_gradient.png",
            title=f"Abundance Spatial Gradient (Image {idx})",
            cmap="viridis",
        )

    print("\nMaterial analysis rendering completed.", flush=True)


if __name__ == "__main__":
    main()
