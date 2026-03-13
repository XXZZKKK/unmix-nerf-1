"""
渲染训练好的 UnMix-NeRF 模型，输出 RGB、光谱、材质分割、深度等图片。
用法:
    python scripts/render_outputs.py --config-path <config.yml路径> [--split eval] [--max-images -1]
"""

import sys
import os
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import yaml


def main():
    parser = argparse.ArgumentParser(description="Render outputs from trained UnMix-NeRF model")
    parser.add_argument(
        "--config-path",
        type=str,
        required=True,
        help="Path to the config.yml file of the trained model",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="eval",
        choices=["train", "eval"],
        help="Which data split to render (default: eval)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=-1,
        help="Maximum number of images to render (-1 for all)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: <config_dir>/rendered_outputs)",
    )
    args = parser.parse_args()

    config_path = Path(args.config_path)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    # Determine output directory
    if args.output_dir:
        output_base = Path(args.output_dir)
    else:
        output_base = config_path.parent / "rendered_outputs"

    # Create output subdirectories
    dirs = {
        "rgb": output_base / "rgb",
        "rgb_gt": output_base / "rgb_gt",
        "rgb_compare": output_base / "rgb_compare",
        "depth": output_base / "depth",
        "accumulation": output_base / "accumulation",
        "segmentation": output_base / "segmentation",
        "segmentation_raw": output_base / "segmentation_raw",
        "spectral": output_base / "spectral",
        "spectral_bands": output_base / "spectral_bands",
        "abundances": output_base / "abundances",
        "specular": output_base / "specular",
        "error_map": output_base / "error_map",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Save metrics to file
    metrics_path = output_base / "metrics.txt"

    print(f"Loading config from: {config_path}")
    print(f"Output directory: {output_base}")

    # Load the config and build the pipeline
    from nerfstudio.utils.eval_utils import eval_setup
    config, pipeline, checkpoint_path, step = eval_setup(config_path)

    print(f"Loaded checkpoint: {checkpoint_path} (step {step})")

    pipeline.eval()
    model = pipeline.model
    device = model.device

    # Get the datamanager
    datamanager = pipeline.datamanager

    if args.split == "eval":
        dataset = datamanager.eval_dataset
        dataparser_outputs = datamanager.dataparser.get_dataparser_outputs(split="val")
    else:
        dataset = datamanager.train_dataset
        dataparser_outputs = datamanager.dataparser.get_dataparser_outputs(split="train")

    num_images = len(dataset)
    if args.max_images > 0:
        num_images = min(num_images, args.max_images)

    print(f"Rendering {num_images} images from '{args.split}' split...")

    all_metrics = []

    for idx in range(num_images):
        print(f"\n--- Rendering image {idx + 1}/{num_images} ---")

        # Get camera and batch data
        camera = dataset.cameras[idx:idx+1].to(device)
        batch = dataset[idx]

        # Render outputs
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=True):
            outputs = model.get_outputs_for_camera(camera)

        # ==================== RGB ====================
        if "rgb" in outputs:
            rgb_np = outputs["rgb"].cpu().numpy()
            rgb_np = np.clip(rgb_np, 0, 1)
            rgb_img = Image.fromarray((rgb_np * 255).astype(np.uint8))
            rgb_img.save(dirs["rgb"] / f"{idx:04d}_rgb.png")

        # ==================== GT RGB ====================
        if "image" in batch:
            gt_rgb_np = batch["image"].cpu().numpy()
            gt_rgb_np = np.clip(gt_rgb_np, 0, 1)
            gt_img = Image.fromarray((gt_rgb_np * 255).astype(np.uint8))
            gt_img.save(dirs["rgb_gt"] / f"{idx:04d}_gt_rgb.png")

            # RGB comparison side-by-side
            if "rgb" in outputs:
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                axes[0].imshow(gt_rgb_np)
                axes[0].set_title("Ground Truth")
                axes[0].axis("off")
                axes[1].imshow(rgb_np)
                axes[1].set_title("Predicted")
                axes[1].axis("off")
                plt.tight_layout()
                plt.savefig(dirs["rgb_compare"] / f"{idx:04d}_compare.png", dpi=150, bbox_inches="tight")
                plt.close()

        # ==================== Depth ====================
        if "depth" in outputs:
            from nerfstudio.utils import colormaps
            depth = outputs["depth"].cpu()
            acc = outputs.get("accumulation", torch.ones_like(depth)).cpu()
            depth_colored = colormaps.apply_depth_colormap(depth, accumulation=acc)
            depth_np = depth_colored.numpy()
            depth_np = np.clip(depth_np, 0, 1)
            depth_img = Image.fromarray((depth_np * 255).astype(np.uint8))
            depth_img.save(dirs["depth"] / f"{idx:04d}_depth.png")

        # ==================== Accumulation ====================
        if "accumulation" in outputs:
            from nerfstudio.utils import colormaps
            acc_colored = colormaps.apply_colormap(outputs["accumulation"].cpu())
            acc_np = acc_colored.numpy()
            acc_np = np.clip(acc_np, 0, 1)
            acc_img = Image.fromarray((acc_np * 255).astype(np.uint8))
            acc_img.save(dirs["accumulation"] / f"{idx:04d}_acc.png")

        # ==================== Segmentation (材质分割) ====================
        if "seg_pred" in outputs:
            seg_np = outputs["seg_pred"].cpu().numpy()
            seg_np = np.clip(seg_np, 0, 1)
            seg_img = Image.fromarray((seg_np * 255).astype(np.uint8))
            seg_img.save(dirs["segmentation"] / f"{idx:04d}_seg.png")

        if "seg_raw" in outputs:
            seg_raw = outputs["seg_raw"].cpu().numpy()
            fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            im = ax.imshow(seg_raw.squeeze(), cmap="tab10", interpolation="nearest")
            ax.set_title("Material Segmentation (class ID)")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.savefig(dirs["segmentation_raw"] / f"{idx:04d}_seg_raw.png", dpi=150, bbox_inches="tight")
            plt.close()

        # ==================== Abundances (丰度图) ====================
        if "abundances" in outputs:
            abundances = outputs["abundances"].cpu().numpy()
            n_classes = abundances.shape[-1]
            # Save each abundance map
            for c in range(n_classes):
                fig, ax = plt.subplots(1, 1, figsize=(5, 5))
                im = ax.imshow(abundances[..., c], cmap="hot", vmin=0, vmax=1)
                ax.set_title(f"Abundance class {c}")
                ax.axis("off")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                plt.savefig(dirs["abundances"] / f"{idx:04d}_abundance_{c}.png", dpi=150, bbox_inches="tight")
                plt.close()

            # Combined abundance overview
            cols = min(n_classes, 3)
            rows = (n_classes + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
            if rows == 1 and cols == 1:
                axes = np.array([axes])
            axes = np.atleast_2d(axes)
            for c in range(n_classes):
                r, cc = divmod(c, cols)
                im = axes[r, cc].imshow(abundances[..., c], cmap="hot", vmin=0, vmax=1)
                axes[r, cc].set_title(f"Class {c}")
                axes[r, cc].axis("off")
                plt.colorbar(im, ax=axes[r, cc], fraction=0.046, pad=0.04)
            # Hide unused axes
            for c in range(n_classes, rows * cols):
                r, cc = divmod(c, cols)
                axes[r, cc].axis("off")
            plt.suptitle(f"Abundance Maps (Image {idx})", fontsize=14)
            plt.tight_layout()
            plt.savefig(dirs["abundances"] / f"{idx:04d}_abundances_all.png", dpi=150, bbox_inches="tight")
            plt.close()

        # ==================== Spectral (光谱图) ====================
        if "spectral" in outputs:
            spectral = outputs["spectral"].cpu().numpy()
            n_bands = spectral.shape[-1]

            # Save pseudo-color spectral visualization (mean across bands)
            spectral_mean = spectral.mean(axis=-1)
            fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            im = ax.imshow(spectral_mean, cmap="viridis")
            ax.set_title("Spectral (mean across bands)")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.savefig(dirs["spectral"] / f"{idx:04d}_spectral_mean.png", dpi=150, bbox_inches="tight")
            plt.close()

            # Save individual spectral band images
            band_cols = min(n_bands, 5)
            band_rows = (n_bands + band_cols - 1) // band_cols
            fig, axes = plt.subplots(band_rows, band_cols, figsize=(4 * band_cols, 3.5 * band_rows))
            if band_rows == 1 and band_cols == 1:
                axes = np.array([axes])
            axes = np.atleast_2d(axes)
            for b in range(n_bands):
                r, cc = divmod(b, band_cols)
                im = axes[r, cc].imshow(spectral[..., b], cmap="inferno", vmin=0, vmax=1)
                axes[r, cc].set_title(f"Band {b}")
                axes[r, cc].axis("off")
            for b in range(n_bands, band_rows * band_cols):
                r, cc = divmod(b, band_cols)
                axes[r, cc].axis("off")
            plt.suptitle(f"Spectral Bands (Image {idx})", fontsize=14)
            plt.tight_layout()
            plt.savefig(dirs["spectral_bands"] / f"{idx:04d}_bands.png", dpi=150, bbox_inches="tight")
            plt.close()

        # ==================== Specular (镜面反射) ====================
        if "specular" in outputs:
            specular = outputs["specular"].cpu().numpy()
            specular_mean = specular.mean(axis=-1)
            fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            im = ax.imshow(specular_mean, cmap="magma")
            ax.set_title("Specular (mean)")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.savefig(dirs["specular"] / f"{idx:04d}_specular.png", dpi=150, bbox_inches="tight")
            plt.close()

        # ==================== Error Map (误差图) ====================
        if "rgb" in outputs and "image" in batch:
            pred_rgb = outputs["rgb"].cpu()
            gt_rgb = batch["image"].cpu()
            error = ((pred_rgb - gt_rgb) ** 2).mean(dim=-1).numpy()
            fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            im = ax.imshow(error, cmap="jet", vmin=0)
            ax.set_title("RGB MSE Error Map")
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.savefig(dirs["error_map"] / f"{idx:04d}_error.png", dpi=150, bbox_inches="tight")
            plt.close()

        # ==================== Compute Metrics ====================
        if "image" in batch and "rgb" in outputs:
            from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

            gt = batch["image"].to(device)
            pred = outputs["rgb"].to(device)

            gt_t = gt.permute(2, 0, 1).unsqueeze(0)
            pred_t = pred.permute(2, 0, 1).unsqueeze(0)

            psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
            ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
            lpips_fn = LearnedPerceptualImagePatchSimilarity(normalize=True).to(device)

            psnr_val = psnr_fn(pred_t, gt_t).item()
            ssim_val = ssim_fn(pred_t, gt_t).item()
            lpips_val = lpips_fn(pred_t, gt_t).item()

            metrics = {"image_idx": idx, "psnr": psnr_val, "ssim": ssim_val, "lpips": lpips_val}

            # Spectral metrics
            if "hs_image" in batch and "spectral" in outputs:
                from torchmetrics.image import SpectralAngleMapper
                gt_spec = batch["hs_image"].to(device)
                pred_spec = outputs["spectral"].to(device)
                gt_spec_t = gt_spec.permute(2, 0, 1).unsqueeze(0)
                pred_spec_t = pred_spec.permute(2, 0, 1).unsqueeze(0)
                psnr_spec = psnr_fn(pred_spec_t, gt_spec_t).item()
                ssim_spec = ssim_fn(pred_spec_t, gt_spec_t).item()
                rmse_spec = torch.sqrt(torch.nn.functional.mse_loss(pred_spec, gt_spec)).item()
                sam_fn = SpectralAngleMapper(reduction="none").to(device)
                sam_val = torch.nanmean(sam_fn(pred_spec_t, gt_spec_t)).item()
                metrics["psnr_spectral"] = psnr_spec
                metrics["ssim_spectral"] = ssim_spec
                metrics["rmse_spectral"] = rmse_spec
                metrics["sam_spectral"] = sam_val

            all_metrics.append(metrics)
            print(f"  Image {idx}: PSNR={psnr_val:.2f}, SSIM={ssim_val:.4f}, LPIPS={lpips_val:.4f}", end="")
            if "psnr_spectral" in metrics:
                print(f", PSNR_spec={metrics['psnr_spectral']:.2f}, SAM={metrics['sam_spectral']:.4f}", end="")
            print()

    # ==================== Save Metrics Summary ====================
    if all_metrics:
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write(f"UnMix-NeRF Rendering Metrics Summary\n")
            f.write(f"Config: {config_path}\n")
            f.write(f"Checkpoint step: {step}\n")
            f.write(f"Split: {args.split}\n")
            f.write(f"Number of images: {len(all_metrics)}\n")
            f.write("=" * 60 + "\n\n")

            # Per-image metrics
            f.write("Per-image metrics:\n")
            f.write("-" * 60 + "\n")
            for m in all_metrics:
                line = f"Image {m['image_idx']:04d}: PSNR={m['psnr']:.2f}, SSIM={m['ssim']:.4f}, LPIPS={m['lpips']:.4f}"
                if "psnr_spectral" in m:
                    line += f", PSNR_spec={m['psnr_spectral']:.2f}, SSIM_spec={m['ssim_spectral']:.4f}, RMSE_spec={m['rmse_spectral']:.4f}, SAM={m['sam_spectral']:.4f}"
                f.write(line + "\n")

            # Average metrics
            f.write("\n" + "=" * 60 + "\n")
            f.write("Average metrics:\n")
            avg_psnr = np.mean([m["psnr"] for m in all_metrics])
            avg_ssim = np.mean([m["ssim"] for m in all_metrics])
            avg_lpips = np.mean([m["lpips"] for m in all_metrics])
            f.write(f"  PSNR:  {avg_psnr:.2f}\n")
            f.write(f"  SSIM:  {avg_ssim:.4f}\n")
            f.write(f"  LPIPS: {avg_lpips:.4f}\n")
            if "psnr_spectral" in all_metrics[0]:
                avg_psnr_spec = np.mean([m["psnr_spectral"] for m in all_metrics])
                avg_ssim_spec = np.mean([m["ssim_spectral"] for m in all_metrics])
                avg_rmse_spec = np.mean([m["rmse_spectral"] for m in all_metrics])
                avg_sam = np.mean([m["sam_spectral"] for m in all_metrics])
                f.write(f"  PSNR_spectral:  {avg_psnr_spec:.2f}\n")
                f.write(f"  SSIM_spectral:  {avg_ssim_spec:.4f}\n")
                f.write(f"  RMSE_spectral:  {avg_rmse_spec:.4f}\n")
                f.write(f"  SAM:            {avg_sam:.4f}\n")

        print(f"\nMetrics saved to: {metrics_path}")

    # ==================== Save Endmembers Visualization ====================
    try:
        endmembers = model.field.endmembers.detach().cpu().numpy()
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        for i in range(endmembers.shape[0]):
            ax.plot(endmembers[i], label=f"Endmember {i}")
        ax.set_xlabel("Spectral Band Index")
        ax.set_ylabel("Reflectance")
        ax.set_title("Learned Endmembers")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_base / "endmembers.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Endmembers plot saved to: {output_base / 'endmembers.png'}")

        # Also save endmembers as npy
        np.save(output_base / "endmembers.npy", endmembers)
    except Exception as e:
        print(f"Could not save endmembers: {e}")

    print(f"\n✓ All outputs saved to: {output_base}")
    print(f"  Subdirectories:")
    for name, d in dirs.items():
        n_files = len(list(d.glob("*")))
        if n_files > 0:
            print(f"    {name}/  ({n_files} files)")


if __name__ == "__main__":
    main()
