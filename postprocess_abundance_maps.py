"""
对 UnMix-NeRF 训练结果中的 abundance 进行后处理，生成材料学分析用的二维特征图。

主要输出：
1. 材料混合熵图（Material Mixing Entropy Map）
2. 丰度空间梯度图（Abundance Gradient Map）

脚本会从训练结果目录中读取 `config.yml`，重新加载模型并在指定 split 上渲染，
拿到原始的 `outputs["abundances"]` 后再进行分析。

示例：
    python postprocess_abundance_maps.py ^
        --result-dir "G:\\vscode_git\\UnMix-NeRF-1\\output_remote\\cbox_dragon-t0.4-k6-specular\\unmixnerf\\2026-03-10_120758"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt


"""==================== 用户可直接编辑的默认配置 ===================="""
# 直接修改下面这些变量即可处理不同训练结果，不传命令行参数时会使用这里的默认值。
DEFAULT_RESULT_DIR = r"G:\vscode_git\UnMix-NeRF-1\output_remote\cbox_dragon-t0.4-k6-specular\unmixnerf\2026-03-10_120758"
DEFAULT_SPLIT = "eval"
DEFAULT_MAX_IMAGES = 1
DEFAULT_EPS = 1e-6
DEFAULT_GRADIENT_AGGREGATION = "l2"
DEFAULT_OUTPUT_SUBDIR = "material_analysis"
DEFAULT_LOCAL_DATA_ROOT = Path(__file__).resolve().parent / "data" / "processed"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Post-process UnMix-NeRF abundances into material-analysis maps."
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="训练结果目录，内部应包含 config.yml 和 rendered_outputs；不传时使用脚本内默认值。",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["train", "eval"],
        help="使用哪个数据划分重新渲染 abundance；不传时使用脚本内默认值。",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="最多处理多少张图；-1 表示全部处理；不传时使用脚本内默认值。",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=None,
        help="计算熵时用于避免 log(0) 的极小值；不传时使用脚本内默认值。",
    )
    parser.add_argument(
        "--gradient-aggregation",
        type=str,
        default=None,
        choices=["l2", "sum"],
        help="多材质通道梯度的聚合方式：l2 或 sum；不传时使用脚本内默认值。",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default=None,
        help="输出到 rendered_outputs 下的子目录名；不传时使用脚本内默认值。",
    )
    return parser.parse_args()


def resolve_runtime_args(args: argparse.Namespace) -> argparse.Namespace:
    """将命令行参数和脚本内默认配置合并。"""
    args.result_dir = args.result_dir or DEFAULT_RESULT_DIR
    args.split = args.split or DEFAULT_SPLIT
    args.max_images = DEFAULT_MAX_IMAGES if args.max_images is None else args.max_images
    args.eps = DEFAULT_EPS if args.eps is None else args.eps
    args.gradient_aggregation = args.gradient_aggregation or DEFAULT_GRADIENT_AGGREGATION
    args.output_subdir = args.output_subdir or DEFAULT_OUTPUT_SUBDIR

    if not args.result_dir:
        raise ValueError("未提供结果目录。请修改脚本顶部 DEFAULT_RESULT_DIR，或通过 --result-dir 传入。")
    return args


def validate_result_dir(result_dir: Path) -> Path:
    """检查结果目录是否合法，并返回 config.yml 路径。"""
    if not result_dir.exists():
        raise FileNotFoundError(f"结果目录不存在: {result_dir}")
    if not result_dir.is_dir():
        raise NotADirectoryError(f"输入路径不是目录: {result_dir}")

    config_path = result_dir / "config.yml"
    if not config_path.exists():
        raise FileNotFoundError(f"未找到 config.yml: {config_path}")
    return config_path


def build_output_dirs(result_dir: Path, output_subdir: str) -> Dict[str, Path]:
    """创建本脚本需要的输出目录。"""
    base_dir = result_dir / "rendered_outputs" / output_subdir
    dirs = {
        "base": base_dir,
        "entropy_png": base_dir / "entropy_png",
        "gradient_png": base_dir / "gradient_png",
        "entropy_npy": base_dir / "entropy_npy",
        "gradient_npy": base_dir / "gradient_npy",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def patch_posixpath_for_windows() -> None:
    """兼容在 Windows 上读取由 Linux 训练环境保存的 nerfstudio config.yml。"""
    if os.name == "nt":
        pathlib.PosixPath = pathlib.WindowsPath


def configure_utf8_console_io() -> None:
    """尽量避免 Windows 下 rich/wandb 输出 Unicode 字符时的编码报错。"""
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def configure_local_cuda_environment() -> None:
    """为当前 conda 环境补齐 CUDA/NVCC 路径，方便 nerfacc 在 Windows 上编译扩展。"""
    env_root = Path(sys.executable).resolve().parent
    env_bin = env_root / "bin"
    env_library_bin = env_root / "Library" / "bin"
    torch_extensions_dir = Path(__file__).resolve().parent / ".torch_extensions"
    torch_extensions_dir.mkdir(parents=True, exist_ok=True)

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    prepend_entries = [str(env_bin), str(env_library_bin)]
    merged_path = prepend_entries + [entry for entry in path_entries if entry]
    os.environ["PATH"] = os.pathsep.join(merged_path)
    os.environ["CUDA_HOME"] = str(env_root)
    os.environ["CUDA_PATH"] = str(env_root)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(torch_extensions_dir)

    print(f"[Info] CUDA_HOME 已设置为: {env_root}", flush=True)
    print(f"[Info] TORCH_EXTENSIONS_DIR 已设置为: {torch_extensions_dir}", flush=True)


def configure_msvc_build_environment() -> None:
    """在 Windows 下自动加载 Visual Studio C++ 编译环境，供 nerfacc JIT 编译使用。"""
    if os.name != "nt":
        return

    if shutil.which("cl") is not None:
        print("[Info] 已检测到 cl.exe，无需额外配置 MSVC 环境。", flush=True)
        return

    candidate_paths = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat",
    ]
    vsdevcmd_path = next((Path(p) for p in candidate_paths if Path(p).exists()), None)
    if vsdevcmd_path is None:
        print("[Warn] 未找到 VsDevCmd.bat，后续若需 JIT 编译 CUDA 扩展可能失败。", flush=True)
        return

    cmd = f'cmd /d /c ""{vsdevcmd_path}" -arch=x64 -host_arch=x64 >nul && set"'
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key] = value

    print(f"[Info] 已加载 MSVC 编译环境: {vsdevcmd_path}", flush=True)


def update_config_paths_for_local_runtime(config, result_dir: Path):
    """将 config 中的训练环境路径修正为当前本地环境路径。"""
    repo_root = Path(__file__).resolve().parent
    result_dir = result_dir.resolve()

    # 让 checkpoint 从当前结果目录读取，而不是原始 Linux 输出目录。
    config.output_dir = result_dir.parents[2]
    config.relative_model_dir = Path("nerfstudio_models")

    dataparser = config.pipeline.datamanager.dataparser
    scene_name = Path(dataparser.data).name if getattr(dataparser, "data", None) else result_dir.parent.parent.name
    candidate_data_dir = DEFAULT_LOCAL_DATA_ROOT / scene_name

    if candidate_data_dir.exists():
        print(f"[Info] 数据目录已重定向到: {candidate_data_dir}", flush=True)
        dataparser.data = candidate_data_dir
        if getattr(config.pipeline.datamanager, "data", None) is not None:
            config.pipeline.datamanager.data = candidate_data_dir
    else:
        print(
            f"[Warn] 未找到本地数据目录: {candidate_data_dir}，将继续使用 config 中原始路径: {dataparser.data}",
            flush=True,
        )

    print(f"[Info] checkpoint 根目录已重定向到: {config.output_dir}", flush=True)
    return config


def load_pipeline_from_config(config_path: Path, result_dir: Path):
    """通过 nerfstudio 的 eval_setup 加载训练好的 pipeline。"""
    print("[Info] 正在导入 nerfstudio.eval_utils ...", flush=True)
    patch_posixpath_for_windows()
    from nerfstudio.utils.eval_utils import eval_setup

    print("[Info] nerfstudio.eval_utils 导入完成。", flush=True)
    print(f"[Info] 正在加载配置: {config_path}", flush=True)
    config, pipeline, checkpoint_path, step = eval_setup(
        config_path,
        update_config_callback=lambda cfg: update_config_paths_for_local_runtime(cfg, result_dir),
    )
    pipeline.eval()
    print(f"[Info] 已加载 checkpoint: {checkpoint_path} (step={step})", flush=True)
    return config, pipeline


def get_dataset_for_split(pipeline, split: str):
    """根据 split 选择数据集。"""
    datamanager = pipeline.datamanager
    if split == "eval":
        dataset = datamanager.eval_dataset
    else:
        dataset = datamanager.train_dataset

    if dataset is None:
        raise RuntimeError(f"split='{split}' 对应的数据集为空，无法继续。")
    return dataset


def compute_material_mixing_entropy(
    abundances: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """计算每个像素的材料混合熵。

    输入:
        abundances: 形状为 (H, W, K) 的丰度张量
    输出:
        entropy_map: 形状为 (H, W) 的单通道熵图
    """
    if abundances.ndim != 3:
        raise ValueError(f"abundances 维度应为 (H, W, K)，当前为 {tuple(abundances.shape)}")

    # 先裁剪到非负，避免极端数值导致 log 出现问题。
    abundances = torch.clamp(abundances, min=0.0)
    entropy_map = -(abundances * torch.log(abundances + eps)).sum(dim=-1)
    return entropy_map


def normalize_abundances_per_pixel(
    abundances: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """将每个像素位置的 abundance 向量归一化到通道和为 1。

    说明：
    UnMix-NeRF 渲染出的 abundance 是沿光线积分后的结果，其通道和可能小于 1。
    为了让香农熵的定义更严格成立，这里先做逐像素归一化。
    """
    if abundances.ndim != 3:
        raise ValueError(f"abundances 维度应为 (H, W, K)，当前为 {tuple(abundances.shape)}")

    abundances = torch.clamp(abundances, min=0.0)
    abundance_sum = abundances.sum(dim=-1, keepdim=True)

    # 对有效像素做归一化；对全零像素保持为 0，避免制造虚假的材料分布。
    normalized = abundances / (abundance_sum + eps)
    valid_mask = (abundance_sum > eps).to(abundances.dtype)
    normalized = normalized * valid_mask
    return normalized


def compute_abundance_gradient_map(
    abundances: torch.Tensor,
    aggregation: str = "l2",
) -> torch.Tensor:
    """计算 abundance 在空间上的整体梯度幅值图。

    使用 Sobel 核分别计算每个材质通道的 x/y 方向梯度，再聚合成单通道结果。

    输入:
        abundances: 形状为 (H, W, K)
        aggregation: "l2" 或 "sum"
    输出:
        gradient_map: 形状为 (H, W)
    """
    if abundances.ndim != 3:
        raise ValueError(f"abundances 维度应为 (H, W, K)，当前为 {tuple(abundances.shape)}")

    h, w, num_materials = abundances.shape
    if h < 2 or w < 2:
        raise ValueError(f"图像尺寸过小，无法计算空间梯度: {(h, w)}")

    # conv2d 需要输入为 (N, C, H, W)，这里把材质通道 K 视作通道维。
    abundance_nchw = abundances.permute(2, 0, 1).unsqueeze(0).to(torch.float32)

    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    )

    # 对每个通道使用相同卷积核，groups=num_materials 表示逐通道卷积。
    kernel_x = sobel_x.view(1, 1, 3, 3).repeat(num_materials, 1, 1, 1)
    kernel_y = sobel_y.view(1, 1, 3, 3).repeat(num_materials, 1, 1, 1)

    # 使用 replicate padding，避免边界被过多引入 0。
    abundance_padded = F.pad(abundance_nchw, (1, 1, 1, 1), mode="replicate")
    grad_x = F.conv2d(abundance_padded, kernel_x, groups=num_materials)
    grad_y = F.conv2d(abundance_padded, kernel_y, groups=num_materials)

    # 每个材质通道自身的梯度幅值。
    grad_mag_per_channel = torch.sqrt(grad_x.square() + grad_y.square() + 1e-12).squeeze(0)

    if aggregation == "sum":
        gradient_map = grad_mag_per_channel.sum(dim=0)
    elif aggregation == "l2":
        gradient_map = torch.sqrt(grad_mag_per_channel.square().sum(dim=0) + 1e-12)
    else:
        raise ValueError(f"不支持的梯度聚合方式: {aggregation}")

    return gradient_map


def normalize_entropy_map(entropy_map: np.ndarray, num_materials: int) -> np.ndarray:
    """将熵图归一化到 [0, 1]。

    对于概率分布熵，理论最大值为 log(K)，因此使用该值做归一化更具可解释性。
    """
    if num_materials <= 1:
        return np.zeros_like(entropy_map, dtype=np.float32)

    max_entropy = math.log(num_materials)
    normalized = entropy_map.astype(np.float32) / max(max_entropy, 1e-12)
    return np.clip(normalized, 0.0, 1.0)


def normalize_minmax(feature_map: np.ndarray) -> np.ndarray:
    """对任意二维特征图做 min-max 归一化到 [0, 1]。"""
    feature_map = feature_map.astype(np.float32)
    min_value = float(np.min(feature_map))
    max_value = float(np.max(feature_map))
    if max_value - min_value < 1e-12:
        return np.zeros_like(feature_map, dtype=np.float32)
    normalized = (feature_map - min_value) / (max_value - min_value)
    return np.clip(normalized, 0.0, 1.0)


def save_colormapped_png(
    normalized_map: np.ndarray,
    save_path: Path,
    title: str,
    cmap: str,
) -> None:
    """保存带 colorbar 的伪彩色图像。"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    im = ax.imshow(normalized_map, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.axis("off")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized value", rotation=270, labelpad=18)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_numpy_outputs(
    raw_map: np.ndarray,
    normalized_map: np.ndarray,
    save_dir: Path,
    stem: str,
) -> None:
    """同时保存原始值和归一化值，便于后续数值分析。"""
    np.save(save_dir / f"{stem}_raw.npy", raw_map.astype(np.float32))
    np.save(save_dir / f"{stem}_norm.npy", normalized_map.astype(np.float32))


def analyze_abundance_map(
    abundances: torch.Tensor,
    eps: float,
    gradient_aggregation: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """对单张 abundance 图做完整后处理。"""
    normalized_abundances = normalize_abundances_per_pixel(abundances, eps=eps)
    num_materials = normalized_abundances.shape[-1]

    entropy_map = compute_material_mixing_entropy(normalized_abundances, eps=eps).cpu().numpy()
    gradient_map = compute_abundance_gradient_map(
        normalized_abundances,
        aggregation=gradient_aggregation,
    ).cpu().numpy()

    entropy_norm = normalize_entropy_map(entropy_map, num_materials=num_materials)
    gradient_norm = normalize_minmax(gradient_map)
    return entropy_map, entropy_norm, gradient_map, gradient_norm


def maybe_autocast(device: torch.device):
    """仅在 CUDA 上启用 autocast。"""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=True)
    return nullcontext()


def render_and_analyze(
    pipeline,
    dataset,
    output_dirs: Dict[str, Path],
    split: str,
    max_images: int,
    eps: float,
    gradient_aggregation: str,
) -> None:
    """重新渲染 abundance，并生成分析结果。"""
    model = pipeline.model
    device = model.device
    num_images = len(dataset) if max_images < 0 else min(len(dataset), max_images)

    summary = {
        "split": split,
        "num_images": num_images,
        "gradient_aggregation": gradient_aggregation,
        "eps": eps,
        "abundance_normalization": "per_pixel_sum_to_one",
        "files": [],
    }

    print(f"[Info] 开始处理 {num_images} 张图像，split={split}", flush=True)
    for idx in range(num_images):
        print(f"[Info] 正在处理图像 {idx + 1}/{num_images}", flush=True)

        camera = dataset.cameras[idx : idx + 1].to(device)
        with torch.no_grad(), maybe_autocast(device):
            outputs = model.get_outputs_for_camera(camera)

        if "abundances" not in outputs:
            raise KeyError("模型输出中未找到 'abundances'，无法进行后处理。")

        abundances = outputs["abundances"].to(torch.float32)
        entropy_map, entropy_norm, gradient_map, gradient_norm = analyze_abundance_map(
            abundances=abundances,
            eps=eps,
            gradient_aggregation=gradient_aggregation,
        )

        save_numpy_outputs(
            raw_map=entropy_map,
            normalized_map=entropy_norm,
            save_dir=output_dirs["entropy_npy"],
            stem=f"{idx:04d}_entropy",
        )
        save_numpy_outputs(
            raw_map=gradient_map,
            normalized_map=gradient_norm,
            save_dir=output_dirs["gradient_npy"],
            stem=f"{idx:04d}_gradient",
        )

        entropy_png_path = output_dirs["entropy_png"] / f"{idx:04d}_entropy_plasma.png"
        gradient_png_path = output_dirs["gradient_png"] / f"{idx:04d}_gradient_viridis.png"

        save_colormapped_png(
            normalized_map=entropy_norm,
            save_path=entropy_png_path,
            title=f"Material Mixing Entropy (Image {idx})",
            cmap="plasma",
        )
        save_colormapped_png(
            normalized_map=gradient_norm,
            save_path=gradient_png_path,
            title=f"Abundance Spatial Gradient (Image {idx})",
            cmap="viridis",
        )

        summary["files"].append(
            {
                "index": idx,
                "entropy_png": str(entropy_png_path),
                "gradient_png": str(gradient_png_path),
                "entropy_raw_npy": str(output_dirs["entropy_npy"] / f"{idx:04d}_entropy_raw.npy"),
                "entropy_norm_npy": str(output_dirs["entropy_npy"] / f"{idx:04d}_entropy_norm.npy"),
                "gradient_raw_npy": str(output_dirs["gradient_npy"] / f"{idx:04d}_gradient_raw.npy"),
                "gradient_norm_npy": str(output_dirs["gradient_npy"] / f"{idx:04d}_gradient_norm.npy"),
            }
        )

    summary_path = output_dirs["base"] / "material_analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Info] 分析完成，汇总信息已保存到: {summary_path}", flush=True)


def main() -> None:
    configure_utf8_console_io()
    configure_local_cuda_environment()
    configure_msvc_build_environment()
    args = resolve_runtime_args(parse_args())
    print(f"[Info] 使用结果目录: {args.result_dir}", flush=True)
    print(
        f"[Info] 运行参数: split={args.split}, max_images={args.max_images}, "
        f"eps={args.eps}, gradient_aggregation={args.gradient_aggregation}",
        flush=True,
    )
    result_dir = Path(args.result_dir).expanduser().resolve()
    config_path = validate_result_dir(result_dir)
    output_dirs = build_output_dirs(result_dir, args.output_subdir)

    _, pipeline = load_pipeline_from_config(config_path, result_dir)
    dataset = get_dataset_for_split(pipeline, args.split)

    render_and_analyze(
        pipeline=pipeline,
        dataset=dataset,
        output_dirs=output_dirs,
        split=args.split,
        max_images=args.max_images,
        eps=args.eps,
        gradient_aggregation=args.gradient_aggregation,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback

        print(f"[Error] 脚本执行失败: {exc}", flush=True)
        traceback.print_exc()
        raise
