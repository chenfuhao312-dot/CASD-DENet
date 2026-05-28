"""Evaluation script for CASD-DENet x2.

The script loads a CASD-DENet checkpoint, evaluates average PSNR/SSIM on a
chosen light-field split, and saves LR/SR/GT images for the center view of each
scene.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
from typing import Any, Dict, Iterable, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_module_from_path(module_name: str, py_path: str) -> Any:
    """Import a Python module from an explicit file path."""

    if not os.path.isfile(py_path):
        raise FileNotFoundError(f"File not found: {py_path}")
    spec = importlib.util.spec_from_file_location(module_name, py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {py_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_image_tensor(img_tensor: Tensor, path: str) -> None:
    """Save a [1,C,H,W] or [C,H,W] image tensor to PNG."""

    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = img_tensor.detach().clamp(0, 1).cpu()
    if img.ndim == 4:
        img = img[0]
    if img.size(0) == 1:
        arr = (img[0].numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(path)
    else:
        arr = (img.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)


def strip_module_prefix(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """Remove a DataParallel/DistributedDataParallel 'module.' prefix."""

    return {key[7:] if key.startswith("module.") else key: value for key, value in state_dict.items()}


def extract_state_dict(checkpoint: Any, prefer_ema: bool = True) -> Tuple[Dict[str, Tensor], str]:
    """Extract a model state dict from common checkpoint formats."""

    if isinstance(checkpoint, dict):
        if prefer_ema and "ema_state" in checkpoint:
            return checkpoint["ema_state"], "ema_state"
        if "model_state" in checkpoint:
            return checkpoint["model_state"], "model_state"
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"], "state_dict"
        return checkpoint, "raw_dict"
    return checkpoint, "raw_state_dict"


def load_model_checkpoint(model: torch.nn.Module, ckpt_path: str, net_module: Any, prefer_ema: bool = True) -> str:
    """Load model weights, including optional legacy key remapping."""

    print(f"===> Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    state_dict, used_key = extract_state_dict(checkpoint, prefer_ema=prefer_ema)
    state_dict = strip_module_prefix(state_dict)

    try:
        model.load_state_dict(state_dict, strict=True)
        print(f"===> Loaded checkpoint with key: {used_key}")
        return used_key
    except RuntimeError as err:
        print("===> strict=True load failed. Trying legacy key remapping / strict=False fallback.")
        print(err)

    if hasattr(net_module, "remap_legacy_state_dict"):
        state_dict = net_module.remap_legacy_state_dict(state_dict)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"===> Loaded with key: {used_key}")
    print(f"missing keys: {len(missing)}")
    print(f"unexpected keys: {len(unexpected)}")
    if missing:
        print("first missing keys:", missing[:10])
    if unexpected:
        print("first unexpected keys:", unexpected[:10])
    return used_key


@torch.no_grad()
def save_center_view_triplet(
    lr_stack: Tensor,
    sr_stack: Tensor,
    gt_rgb_stack: Tensor,
    save_dir: str,
    scene_name: str,
    prefix: str = "casd_denet",
    view_idx: int = 4,
) -> None:
    """Save LR/SR/GT images of one selected view for a scene."""

    scene_dir = os.path.join(save_dir, scene_name)
    os.makedirs(scene_dir, exist_ok=True)

    lr_img = lr_stack[:, view_idx]
    sr_img = sr_stack[:, view_idx]
    gt_img = gt_rgb_stack[:, view_idx]
    if lr_img.shape[-2:] != sr_img.shape[-2:]:
        lr_img = F.interpolate(lr_img, size=sr_img.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)

    save_image_tensor(lr_img, os.path.join(scene_dir, f"{prefix}_lr_view{view_idx + 1}.png"))
    save_image_tensor(sr_img, os.path.join(scene_dir, f"{prefix}_sr_view{view_idx + 1}.png"))
    save_image_tensor(gt_img, os.path.join(scene_dir, f"{prefix}_gt_view{view_idx + 1}.png"))

    lines = [
        f"scene_name: {scene_name}",
        f"view_index: {view_idx}",
        f"view_number: {view_idx + 1}",
        f"lr_shape: {tuple(lr_img.shape)}",
        f"sr_shape: {tuple(sr_img.shape)}",
        f"gt_shape: {tuple(gt_img.shape)}",
    ]
    with open(os.path.join(scene_dir, "params.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CASD-DENet on a light field SR dataset split.")
    parser.add_argument("--checkpoint", default="./checkpoints/CASD-DENet_x2/best_raw_psnr.pth")
    parser.add_argument("--network", default="./casd_denet_x2.py", help="Path to casd_denet_x2.py.")
    parser.add_argument("--train-file", default="./train_casd_denet_x2.py", help="Path to train_casd_denet_x2.py for dataset/metrics.")
    parser.add_argument("--data-root", default="./MVSR_Dataset")
    parser.add_argument("--save-dir", default="./test_results/CASD-DENet_x2")
    parser.add_argument("--split", default="test_x2_STF", help="Dataset split name, e.g. test_x2_EPFL/test_x2_HCInew/test_x2_STF.")
    parser.add_argument("--scale", type=int, default=2, choices=(2, 4))
    parser.add_argument("--num-views", type=int, default=9)
    parser.add_argument("--feat-ch", type=int, default=72)
    parser.add_argument("--encoder-blocks", type=int, default=4)
    parser.add_argument("--apr-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-expansion", type=int, default=2)
    parser.add_argument("--hr-patch", type=int, default=128)
    parser.add_argument("--shave", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--view-idx", type=int, default=4, help="0-based view index to save.")
    parser.add_argument("--no-center-crop", action="store_true", help="Use top-left crop instead of center crop for evaluation.")
    parser.add_argument("--no-ema", action="store_true", help="Prefer model_state instead of ema_state when both are available.")
    return parser.parse_args()


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    net_module = load_module_from_path("casd_denet_release", args.network)
    train_module = load_module_from_path("casd_denet_train_release", args.train_file)

    required = ["build_lfsr_net"]
    for name in required:
        if not hasattr(net_module, name):
            raise AttributeError(f"{name} not found in {args.network}")

    dataset_cls = getattr(train_module, "LightFieldSRDataset", getattr(train_module, "LFSRDataset", None))
    if dataset_cls is None:
        raise AttributeError(f"LightFieldSRDataset/LFSRDataset not found in {args.train_file}")
    for name in ["calc_psnr_y", "calc_ssim_y"]:
        if not hasattr(train_module, name):
            raise AttributeError(f"{name} not found in {args.train_file}")

    model = net_module.build_lfsr_net(
        num_views=args.num_views,
        feat_ch=args.feat_ch,
        scale_factor=args.scale,
        an=3,
        encoder_blocks=args.encoder_blocks,
        epi_layers=args.apr_layers,
        num_heads=args.num_heads,
        ffn_expansion=args.ffn_expansion,
    ).to(DEVICE)
    used_key = load_model_checkpoint(model, args.checkpoint, net_module, prefer_ema=not args.no_ema)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Using device: {DEVICE}")
    print(f"Trainable parameters: {total_params:,}")

    test_set = dataset_cls(
        args.data_root,
        split=args.split,
        num_views=args.num_views,
        scale=args.scale,
        hr_patch=args.hr_patch,
        repeat=1,
        use_center_crop_for_eval=not args.no_center_crop,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    os.makedirs(args.save_dir, exist_ok=True)

    total_psnr = 0.0
    total_ssim = 0.0
    num_samples = 0
    scene_rows = []

    print(f"===> Start testing on {len(test_loader)} batches from split: {args.split}")
    autocast_ctx = torch.cuda.amp.autocast if torch.cuda.is_available() else torch.cpu.amp.autocast

    for batch_idx, (lr_stack, gt_y_stack, gt_rgb_stack) in enumerate(tqdm(test_loader, ncols=120)):
        lr_stack = lr_stack.to(DEVICE, non_blocking=True)
        gt_y_stack = gt_y_stack.to(DEVICE, non_blocking=True)
        gt_rgb_stack = gt_rgb_stack.to(DEVICE, non_blocking=True)

        with autocast_ctx(enabled=torch.cuda.is_available()):
            output = model(lr_stack)

        sr_stack = output["sr"].float().clamp(0, 1)
        sr_y_stack = output["sr_y"].float().clamp(0, 1)
        _, num_views, _, _, _ = sr_stack.shape

        batch_psnr = 0.0
        batch_ssim = 0.0
        for view_idx in range(num_views):
            psnr_v = train_module.calc_psnr_y(sr_y_stack[:, view_idx], gt_y_stack[:, view_idx], shave=args.shave).item()
            ssim_v = train_module.calc_ssim_y(
                sr_y_stack[:, view_idx],
                gt_y_stack[:, view_idx],
                shave=args.shave,
                scale=args.scale,
            ).item()
            batch_psnr += psnr_v
            batch_ssim += ssim_v

        avg_psnr = batch_psnr / num_views
        avg_ssim = batch_ssim / num_views
        total_psnr += avg_psnr
        total_ssim += avg_ssim
        num_samples += 1

        if hasattr(test_set, "scans") and batch_idx < len(test_set.scans):
            scene_name = str(test_set.scans[batch_idx])
        else:
            scene_name = f"scene_{batch_idx:03d}"

        save_center_view_triplet(
            lr_stack=lr_stack,
            sr_stack=sr_stack,
            gt_rgb_stack=gt_rgb_stack,
            save_dir=args.save_dir,
            scene_name=scene_name,
            prefix="casd_denet",
            view_idx=args.view_idx,
        )
        scene_rows.append(
            {
                "index": batch_idx,
                "scene_name": scene_name,
                "psnr": f"{avg_psnr:.4f}",
                "ssim": f"{avg_ssim:.6f}",
                "save_path": os.path.join(args.save_dir, scene_name),
            }
        )

    final_psnr = total_psnr / max(num_samples, 1)
    final_ssim = total_ssim / max(num_samples, 1)
    print("\n" + "=" * 60)
    print("Final Test Results")
    print(f"Average PSNR: {final_psnr:.4f}")
    print(f"Average SSIM: {final_ssim:.6f}")
    print("=" * 60)

    summary_path = os.path.join(args.save_dir, "test_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Device: {DEVICE}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Checkpoint key used: {used_key}\n")
        f.write(f"Network file: {args.network}\n")
        f.write(f"Train file: {args.train_file}\n")
        f.write(f"Split: {args.split}\n")
        f.write(f"PSNR: {final_psnr:.4f}\n")
        f.write(f"SSIM: {final_ssim:.6f}\n")

    csv_path = os.path.join(args.save_dir, "test_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "scene_name", "psnr", "ssim", "save_path"])
        writer.writeheader()
        writer.writerows(scene_rows)

    print(f"===> Summary saved to: {summary_path}")
    print(f"===> CSV saved to: {csv_path}")
    print(f"===> Center-view images saved to: {args.save_dir}")


def main() -> None:
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
