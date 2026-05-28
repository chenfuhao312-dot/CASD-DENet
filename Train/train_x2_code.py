"""Training script for CASD-DENet x2.

This file is organized for release: paths are configurable, module names follow
the paper, and older local names are kept only as compatibility aliases.
"""

import os
import glob
import math
import copy
import random
import argparse
import importlib.util
from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

try:
    from torch.cuda.amp import autocast, GradScaler
except Exception:
    from torch.amp import autocast, GradScaler  # type: ignore


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# =========================================================
# Configuration
# =========================================================
@dataclass
class TrainConfig:
    NETWORK_PY: str = "./casd_denet_x2.py"
    DATA_ROOT: str = "./MVSR_Dataset"

    SEED: int = 3407
    NUM_VIEWS: int = 9
    SCALE: int = 2
    FEAT_CH: int = 72
    EPOCHS: int = 180

    HR_PATCH: int = 96
    VAL_HR_PATCH: int = 128
    PATCH_SCHEDULE: tuple = ((1, 96), (25, 128), (90, 160))

    BATCH_SIZE: int = 2
    GRAD_ACCUM: int = 4
    TRAIN_REPEAT: int = 16
    USE_AMP: bool = True
    USE_EMA: bool = True
    EMA_DECAY: float = 0.9995
    EMA_START: int = 2
    CLIP_NORM: float = 0.8

    BASE_LR: float = 1.8e-4
    FUSION_LR_RATIO: float = 1.20
    HEAD_LR_RATIO: float = 1.55
    WEIGHT_DECAY: float = 5.0e-5
    BETAS: tuple = (0.9, 0.99)
    WARMUP_EPOCHS: int = 8
    HOLD_EPOCHS: int = 10
    MIN_LR_RATIO: float = 0.08

    NUM_WORKERS_TRAIN: int = 4
    NUM_WORKERS_VAL: int = 2

    ENCODER_BLOCKS: int = 4
    APR_LAYERS: int = 2
    NUM_HEADS: int = 4
    FFN_EXPANSION: int = 2

    VAL_SHAVE: int = 4
    SAVE_EVERY: int = 10
    VIS_EVERY: int = 5
    VIS_RANDOM: bool = True
    VIS_USE_EMA: bool = True
    VIS_SAMPLE_INDEX: int = 0

    TRAIN_SPLIT: str = "train_x2"
    VAL_SPLIT: str = "val_x2"

    RUN_NAME: str = "CASD-DENet_x2"
    SAVE_DIR: str = "./checkpoints/CASD-DENet_x2"
    LOG_DIR: str = "./logs/CASD-DENet_x2"
    VIS_DIR: str = "./visuals/CASD-DENet_x2"
    RESUME_FROM: str = ""
    RESUME_MODEL_ONLY: bool = True


CFG = TrainConfig()


# =========================================================
# Utilities
# =========================================================
def load_network_builder(network_py_path: str):
    if not os.path.isfile(network_py_path):
        raise FileNotFoundError(f"Network file not found: {network_py_path}")
    spec = importlib.util.spec_from_file_location("lfsr_user_net", network_py_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    if not hasattr(module, "build_lfsr_net"):
        raise AttributeError(f"build_lfsr_net not found in {network_py_path}")
    return module.build_lfsr_net, module.rgb_to_ycbcr


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def write_text(path, text):
    folder = os.path.dirname(path)
    if folder:
        ensure_dir(folder)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def append_log(path, line):
    folder = os.path.dirname(path)
    if folder:
        ensure_dir(folder)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_random_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def save_image_tensor(img_tensor, path):
    img = img_tensor.detach().clamp(0, 1).cpu()
    if img.dim() == 4:
        img = img[0]
    if img.shape[0] == 1:
        arr = (img[0].numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(path)
    else:
        arr = (img.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)


def grads_are_finite(model):
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def safe_amp_autocast(enabled=True):
    if DEVICE == "cuda":
        return autocast(enabled=enabled)
    return autocast(enabled=False)


def save_config_txt(cfg: TrainConfig, total_params: int):
    lines = ["Run configuration", "=" * 60]
    for k, v in asdict(cfg).items():
        lines.append(f"{k}: {v}")
    lines.append(f"Trainable_parameters: {total_params:,}")
    write_text(os.path.join(cfg.LOG_DIR, "run_config.txt"), "\n".join(lines))


def get_patch_for_epoch(cfg: TrainConfig, epoch: int) -> int:
    patch = cfg.HR_PATCH
    for start_epoch, size in cfg.PATCH_SCHEDULE:
        if epoch >= int(start_epoch):
            patch = int(size)
    return patch


# =========================================================
# Dataset
# =========================================================
class LightFieldSRDataset(Dataset):
    """Light field SR dataset returning LR RGB, HR Y, and HR RGB stacks."""

    def __init__(self, root, split="train_x2", num_views=9, scale=2,
                 hr_patch=144, repeat=1, use_center_crop_for_eval=True):
        self.split = split
        self.num_views = num_views
        self.scale = scale
        self.hr_patch = hr_patch
        self.lr_patch = hr_patch // scale
        self.repeat = repeat
        self.use_center_crop_for_eval = use_center_crop_for_eval
        assert num_views == 9 and hr_patch % scale == 0

        self.data_root = os.path.join(root, "dataset_3", "LF3x3_rgb", split)
        if not os.path.isdir(self.data_root):
            raise FileNotFoundError(f"Data directory not found: {self.data_root}")
        self.scans = sorted([
            d for d in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, d))
        ])
        if not self.scans:
            raise RuntimeError(f"No scene dirs found: {self.data_root}")

    def set_patch_size(self, hr_patch: int):
        hr_patch = int(hr_patch)
        if hr_patch <= 0 or hr_patch % self.scale != 0:
            raise ValueError(f"Invalid hr_patch={hr_patch} for scale={self.scale}")
        self.hr_patch = hr_patch
        self.lr_patch = hr_patch // self.scale

    def __len__(self):
        return len(self.scans) * self.repeat if self.split.startswith("train") else len(self.scans)

    @staticmethod
    def load_rgb_tensor(path):
        with Image.open(path) as img:
            img = img.convert("RGB")
            arr = np.asarray(img, dtype=np.float32).copy() / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous().float()

    @staticmethod
    def load_y_tensor(path):
        with Image.open(path) as img:
            y = img.convert("YCbCr").split()[0]
            arr = np.asarray(y, dtype=np.float32).copy() / 255.0
        return torch.from_numpy(arr).unsqueeze(0).contiguous().float()

    @staticmethod
    def _crop_patch(x, top, left, ph, pw):
        return x[:, top:top + ph, left:left + pw].contiguous()

    @staticmethod
    def _reshape_views(x):
        return x.reshape(3, 3, x.shape[1], x.shape[-2], x.shape[-1])

    @staticmethod
    def _flatten_views(x):
        return x.reshape(9, x.shape[2], x.shape[-2], x.shape[-1]).contiguous()

    def _apply_rotation(self, lr_stack, gt_y_stack, gt_rgb_stack, k):
        if k == 0:
            return lr_stack, gt_y_stack, gt_rgb_stack

        lr_grid = self._reshape_views(lr_stack)
        lr_grid = torch.rot90(lr_grid, k=k, dims=(-2, -1))
        lr_grid = torch.rot90(lr_grid, k=k, dims=(0, 1))
        lr_stack = self._flatten_views(lr_grid)

        gt_y_grid = self._reshape_views(gt_y_stack)
        gt_y_grid = torch.rot90(gt_y_grid, k=k, dims=(-2, -1))
        gt_y_grid = torch.rot90(gt_y_grid, k=k, dims=(0, 1))
        gt_y_stack = self._flatten_views(gt_y_grid)

        gt_rgb_grid = self._reshape_views(gt_rgb_stack)
        gt_rgb_grid = torch.rot90(gt_rgb_grid, k=k, dims=(-2, -1))
        gt_rgb_grid = torch.rot90(gt_rgb_grid, k=k, dims=(0, 1))
        gt_rgb_stack = self._flatten_views(gt_rgb_grid)
        return lr_stack, gt_y_stack, gt_rgb_stack

    def _get_paths(self, idx):
        if self.split.startswith("train"):
            idx = idx % len(self.scans)
        scene = self.scans[idx]
        scene_dir = os.path.join(self.data_root, scene)
        lr_dir = os.path.join(scene_dir, f"LR_x{self.scale}")
        hr_dir = os.path.join(scene_dir, "HR")
        lr_paths = sorted(glob.glob(os.path.join(lr_dir, "*.png")))
        hr_paths = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
        if len(lr_paths) != self.num_views or len(hr_paths) != self.num_views:
            raise RuntimeError(
                f"[{scene}] expect {self.num_views} imgs but got LR={len(lr_paths)} HR={len(hr_paths)}"
            )
        return lr_paths, hr_paths

    def _get_effective_patch(self, h_hr: int, w_hr: int):
        effective_hr_patch = min(self.hr_patch, h_hr, w_hr)
        effective_hr_patch = (effective_hr_patch // self.scale) * self.scale
        if effective_hr_patch < self.scale:
            raise RuntimeError(
                f"Patch too small after adjustment: requested={self.hr_patch}, image=({h_hr},{w_hr}), scale={self.scale}"
            )
        effective_lr_patch = effective_hr_patch // self.scale
        return effective_hr_patch, effective_lr_patch

    def _sample_coords(self, h_hr, w_hr, hr_patch):
        if self.split.startswith("train"):
            top_hr = random.randint(0, h_hr - hr_patch)
            left_hr = random.randint(0, w_hr - hr_patch)
            top_hr = (top_hr // self.scale) * self.scale
            left_hr = (left_hr // self.scale) * self.scale
        else:
            if self.use_center_crop_for_eval:
                top_hr = (h_hr - hr_patch) // 2
                left_hr = (w_hr - hr_patch) // 2
                top_hr = (top_hr // self.scale) * self.scale
                left_hr = (left_hr // self.scale) * self.scale
            else:
                top_hr, left_hr = 0, 0
        top_lr = top_hr // self.scale
        left_lr = left_hr // self.scale
        return top_hr, left_hr, top_lr, left_lr

    def __getitem__(self, idx):
        lr_paths, hr_paths = self._get_paths(idx)

        lr_rgb_views = [self.load_rgb_tensor(p) for p in lr_paths]
        hr_y_views = [self.load_y_tensor(p) for p in hr_paths]
        hr_rgb_views = [self.load_rgb_tensor(p) for p in hr_paths]

        min_h_lr = min(v.shape[1] for v in lr_rgb_views)
        min_w_lr = min(v.shape[2] for v in lr_rgb_views)
        min_h_hr = min(v.shape[1] for v in hr_y_views)
        min_w_hr = min(v.shape[2] for v in hr_y_views)

        lr_rgb_views = [v[:, :min_h_lr, :min_w_lr] for v in lr_rgb_views]
        hr_y_views = [v[:, :min_h_hr, :min_w_hr] for v in hr_y_views]
        hr_rgb_views = [v[:, :min_h_hr, :min_w_hr] for v in hr_rgb_views]

        effective_hr_patch, effective_lr_patch = self._get_effective_patch(min_h_hr, min_w_hr)
        top_hr, left_hr, top_lr, left_lr = self._sample_coords(min_h_hr, min_w_hr, effective_hr_patch)

        lr_rgb_stack = torch.stack([
            self._crop_patch(v, top_lr, left_lr, effective_lr_patch, effective_lr_patch)
            for v in lr_rgb_views
        ], dim=0)
        gt_y_stack = torch.stack([
            self._crop_patch(v, top_hr, left_hr, effective_hr_patch, effective_hr_patch)
            for v in hr_y_views
        ], dim=0)
        gt_rgb_stack = torch.stack([
            self._crop_patch(v, top_hr, left_hr, effective_hr_patch, effective_hr_patch)
            for v in hr_rgb_views
        ], dim=0)

        if self.split.startswith("train"):
            if random.random() < 0.5:
                lr_rgb_stack = torch.flip(lr_rgb_stack, dims=[-1]).contiguous()
                gt_y_stack = torch.flip(gt_y_stack, dims=[-1]).contiguous()
                gt_rgb_stack = torch.flip(gt_rgb_stack, dims=[-1]).contiguous()
                lr_rgb_stack = self._flatten_views(self._reshape_views(lr_rgb_stack).flip(1))
                gt_y_stack = self._flatten_views(self._reshape_views(gt_y_stack).flip(1))
                gt_rgb_stack = self._flatten_views(self._reshape_views(gt_rgb_stack).flip(1))

            if random.random() < 0.5:
                lr_rgb_stack = torch.flip(lr_rgb_stack, dims=[-2]).contiguous()
                gt_y_stack = torch.flip(gt_y_stack, dims=[-2]).contiguous()
                gt_rgb_stack = torch.flip(gt_rgb_stack, dims=[-2]).contiguous()
                lr_rgb_stack = self._flatten_views(self._reshape_views(lr_rgb_stack).flip(0))
                gt_y_stack = self._flatten_views(self._reshape_views(gt_y_stack).flip(0))
                gt_rgb_stack = self._flatten_views(self._reshape_views(gt_rgb_stack).flip(0))

            lr_rgb_stack, gt_y_stack, gt_rgb_stack = self._apply_rotation(
                lr_rgb_stack, gt_y_stack, gt_rgb_stack, random.randint(0, 3)
            )

        return lr_rgb_stack, gt_y_stack, gt_rgb_stack


# Backward-compatible alias used by older test scripts.
LFSRDataset = LightFieldSRDataset


# =========================================================
# Losses and metrics
# =========================================================
def _gaussian_kernel(window_size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)


def ssim_gaussian(x, y, window_size=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    _, c, _, _ = x.shape
    kernel = _gaussian_kernel(window_size, sigma, device=x.device, dtype=x.dtype).repeat(c, 1, 1, 1)
    mu_x = F.conv2d(x, kernel, padding=window_size // 2, groups=c)
    mu_y = F.conv2d(y, kernel, padding=window_size // 2, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, kernel, padding=window_size // 2, groups=c) - mu_x2
    sig_y2 = F.conv2d(y * y, kernel, padding=window_size // 2, groups=c) - mu_y2
    sig_xy = F.conv2d(x * y, kernel, padding=window_size // 2, groups=c) - mu_xy
    sig_x2 = torch.clamp(sig_x2, min=0.0)
    sig_y2 = torch.clamp(sig_y2, min=0.0)
    denom = (mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2) + 1e-12
    ssim_map = ((2 * mu_xy + C1) * (2 * sig_xy + C2)) / denom
    return ssim_map.mean()


class ProgressiveCompositeReconstructionLoss(nn.Module):
    def __init__(self, total_epochs=180, eps=1e-6):
        super().__init__()
        self.total_epochs = total_epochs
        self.eps = eps
        self.current_epoch = 1

        lap = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", lap)
        blur = _gaussian_kernel(window_size=5, sigma=1.0)
        self.register_buffer("blur_kernel", blur)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def smooth_ramp(self, start, end):
        if self.current_epoch <= start:
            return 0.0
        if self.current_epoch >= end:
            return 1.0
        t = float(self.current_epoch - start) / float(end - start)
        return 0.5 - 0.5 * math.cos(math.pi * t)

    def charbonnier(self, x, y):
        return torch.mean(torch.sqrt((x - y) ** 2 + self.eps))

    def gradient_loss(self, sr, gt):
        sr_dx = sr[:, :, :, 1:] - sr[:, :, :, :-1]
        sr_dy = sr[:, :, 1:, :] - sr[:, :, :-1, :]
        gt_dx = gt[:, :, :, 1:] - gt[:, :, :, :-1]
        gt_dy = gt[:, :, 1:, :] - gt[:, :, :-1, :]
        return self.charbonnier(sr_dx, gt_dx) + self.charbonnier(sr_dy, gt_dy)

    def laplacian_loss(self, sr, gt):
        sr_lap = F.conv2d(sr, self.lap_kernel, padding=1)
        gt_lap = F.conv2d(gt, self.lap_kernel, padding=1)
        return self.charbonnier(sr_lap, gt_lap)

    def detail_loss(self, sr, gt):
        blur_sr = F.conv2d(sr, self.blur_kernel, padding=2)
        blur_gt = F.conv2d(gt, self.blur_kernel, padding=2)
        hp_sr = sr - blur_sr
        hp_gt = gt - blur_gt
        return self.charbonnier(hp_sr, hp_gt)

    def local_contrast_map(self, x):
        mean = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        var = F.avg_pool2d((x - mean) ** 2, kernel_size=5, stride=1, padding=2)
        return torch.sqrt(var + 1e-6)

    def local_contrast_loss(self, sr, gt):
        return self.charbonnier(self.local_contrast_map(sr), self.local_contrast_map(gt))

    def ms_ssim_loss(self, sr, gt):
        weights = (0.50, 0.30, 0.20)
        cur_sr = sr
        cur_gt = gt
        total = sr.new_zeros(())
        for i, w in enumerate(weights):
            total = total + float(w) * (
                1.0 - ssim_gaussian(
                    cur_sr,
                    cur_gt,
                    window_size=11 if i == 0 else 7,
                    sigma=1.5 if i == 0 else 1.0,
                )
            )
            if i != len(weights) - 1:
                cur_sr = F.avg_pool2d(cur_sr, kernel_size=2, stride=2)
                cur_gt = F.avg_pool2d(cur_gt, kernel_size=2, stride=2)
        return total

    def sobel_magnitude(self, x):
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def edge_weighted_loss(self, pred, target):
        edge_mag = self.sobel_magnitude(target)
        weight = 1.0 + 2.5 * (edge_mag / (edge_mag.mean().detach() + 1e-6))
        return torch.mean(weight * torch.sqrt((pred - target) ** 2 + self.eps))

    def ssim_loss(self, sr, gt):
        return 1.0 - ssim_gaussian(sr, gt)

    def angular_consistency_loss(self, pred_res, gt_res):
        b, v, c, h, w = pred_res.shape
        assert v == 9, "This angular loss assumes 3x3 views."
        pr = pred_res.reshape(b, 3, 3, c, h, w)
        gr = gt_res.reshape(b, 3, 3, c, h, w)

        du_pr = pr[:, 1:, :, :, :, :] - pr[:, :-1, :, :, :, :]
        du_gr = gr[:, 1:, :, :, :, :] - gr[:, :-1, :, :, :, :]
        dv_pr = pr[:, :, 1:, :, :, :] - pr[:, :, :-1, :, :, :]
        dv_gr = gr[:, :, 1:, :, :, :] - gr[:, :, :-1, :, :, :]
        loss_first = self.charbonnier(du_pr, du_gr) + self.charbonnier(dv_pr, dv_gr)

        d2u_pr = pr[:, 2:, :, :, :, :] - 2.0 * pr[:, 1:-1, :, :, :, :] + pr[:, :-2, :, :, :, :]
        d2u_gr = gr[:, 2:, :, :, :, :] - 2.0 * gr[:, 1:-1, :, :, :, :] + gr[:, :-2, :, :, :, :]
        d2v_pr = pr[:, :, 2:, :, :, :] - 2.0 * pr[:, :, 1:-1, :, :, :] + pr[:, :, :-2, :, :, :]
        d2v_gr = gr[:, :, 2:, :, :, :] - 2.0 * gr[:, :, 1:-1, :, :, :] + gr[:, :, :-2, :, :, :]
        loss_second = self.charbonnier(d2u_pr, d2u_gr) + self.charbonnier(d2v_pr, d2v_gr)
        return loss_first + 0.5 * loss_second

    def center_view_loss(self, sr_y, gt_y, sr_rgb, gt_rgb):
        center = sr_y.shape[1] // 2
        cy_sr = sr_y[:, center]
        cy_gt = gt_y[:, center]
        crgb_sr = sr_rgb[:, center]
        crgb_gt = gt_rgb[:, center]
        y_term = self.charbonnier(cy_sr, cy_gt) + 0.50 * self.gradient_loss(cy_sr, cy_gt)
        rgb_term = self.charbonnier(crgb_sr, crgb_gt)
        return y_term + 0.20 * rgb_term

    def forward(self, out, gt_y_stack, gt_rgb_stack):
        sr = out["sr_y"].float().reshape(-1, 1, out["sr_y"].shape[-2], out["sr_y"].shape[-1])
        gt = gt_y_stack.float().reshape(-1, 1, gt_y_stack.shape[-2], gt_y_stack.shape[-1])
        base = out["y_base"].float().reshape_as(gt)
        pred_res = out["y_residual"].float().reshape_as(gt)
        gt_res = gt - base

        pix = self.charbonnier(sr, gt)
        pix_mse = F.mse_loss(sr, gt)
        res = self.charbonnier(pred_res, gt_res)
        res_mse = F.mse_loss(pred_res, gt_res)
        grad = self.gradient_loss(sr, gt)

        lap_w = self.smooth_ramp(4, 20)
        detail_w = self.smooth_ramp(3, 16)
        psnr_w = self.smooth_ramp(8, 80)
        ssim_w = self.smooth_ramp(18, 110)
        ang_w = self.smooth_ramp(6, 28)
        edge_w = self.smooth_ramp(10, 72)
        center_w = self.smooth_ramp(8, 55)
        rgb_w = self.smooth_ramp(24, 120)

        zero = sr.new_zeros(())
        lap = zero
        detail = zero
        ssim = zero
        ang = zero
        edge = zero
        center = zero
        rgb = zero

        if lap_w > 0:
            lap = self.laplacian_loss(sr, gt)
        if detail_w > 0:
            detail = self.detail_loss(sr, gt) + 0.35 * self.local_contrast_loss(sr, gt)
        if ssim_w > 0:
            ssim = 0.40 * self.ssim_loss(sr, gt) + 0.60 * self.ms_ssim_loss(sr, gt)
        if ang_w > 0:
            ang = self.angular_consistency_loss(out["y_residual"].float(), gt_y_stack.float() - out["y_base"].float())
        if edge_w > 0:
            edge = self.edge_weighted_loss(sr, gt) + 0.45 * self.edge_weighted_loss(pred_res, gt_res)
        if center_w > 0:
            center = self.center_view_loss(out["sr_y"].float(), gt_y_stack.float(), out["sr"].float(), gt_rgb_stack.float())
        if rgb_w > 0:
            rgb = self.charbonnier(out["sr"].float(), gt_rgb_stack.float())

        main_loss = (
            0.42 * pix
            + (0.06 + 0.14 * psnr_w) * pix_mse
            + 0.18 * res
            + (0.04 + 0.10 * psnr_w) * res_mse
            + 0.09 * grad
        )

        aux_loss = sr.new_zeros(())
        aux_loss = aux_loss + 0.020 * lap_w * lap
        aux_loss = aux_loss + 0.060 * detail_w * detail
        aux_loss = aux_loss + 0.055 * ssim_w * ssim
        aux_loss = aux_loss + 0.030 * ang_w * ang
        aux_loss = aux_loss + 0.038 * edge_w * edge
        aux_loss = aux_loss + 0.020 * center_w * center
        aux_loss = aux_loss + 0.0035 * rgb_w * rgb

        total = torch.nan_to_num(main_loss + aux_loss, nan=1e3, posinf=1e3, neginf=1e3)

        return {
            "total": total,
            "main": main_loss.detach(),
            "aux": aux_loss.detach(),
            "pix": pix.detach(),
            "pix_mse": pix_mse.detach(),
            "res": res.detach(),
            "res_mse": res_mse.detach(),
            "grad": grad.detach(),
            "lap": lap.detach(),
            "detail": detail.detach(),
            "ssim": ssim.detach(),
            "ang": ang.detach(),
            "edge": edge.detach(),
            "center": center.detach(),
            "rgb": rgb.detach(),
        }


def shave_border(x, shave):
    if shave <= 0:
        return x
    return x[..., shave:-shave, shave:-shave]


def calc_psnr_y(sr_y, hr_y, shave=None, eps=1e-8):
    if shave and shave > 0:
        sr_y = shave_border(sr_y, shave)
        hr_y = shave_border(hr_y, shave)
    mse = torch.mean((sr_y - hr_y) ** 2)
    if not torch.isfinite(mse):
        return torch.tensor(float("nan"), device=sr_y.device)
    return 20 * torch.log10(1.0 / torch.sqrt(mse + eps))


def calc_ssim_y(sr_y, gt_y, shave=None, scale=4):
    if shave is None:
        shave = scale
    sr_y = shave_border(sr_y, shave).float()
    gt_y = shave_border(gt_y, shave).float()
    return ssim_gaussian(sr_y, gt_y)


# =========================================================
# EMA, validation, and visualization
# =========================================================
class EMA:
    def __init__(self, model, decay=0.9995):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(self.decay).add_(m_param.data, alpha=1 - self.decay)

    def get_model(self):
        return self.shadow


@torch.no_grad()
def validate(model, loader, epoch, scale=4, shave=8, tag="Val"):
    model.eval()
    psnr_sum, ssim_sum, n = 0.0, 0.0, 0
    pbar = tqdm(loader, desc=f"{tag} {epoch}", ncols=130)
    for lr_rgb, gt_y, _ in pbar:
        lr_rgb = lr_rgb.to(DEVICE, non_blocking=True)
        gt_y = gt_y.to(DEVICE, non_blocking=True)

        with safe_amp_autocast(enabled=torch.cuda.is_available()):
            out = model(lr_rgb)

        sr_y = out["sr_y"].float().clamp(0, 1)
        if not torch.isfinite(sr_y).all():
            continue

        v = sr_y.shape[1]
        cur_psnr, cur_ssim = 0.0, 0.0
        valid_scene = True
        for i in range(v):
            p = calc_psnr_y(sr_y[:, i], gt_y[:, i], shave=shave)
            s = calc_ssim_y(sr_y[:, i], gt_y[:, i], scale=scale, shave=shave)
            if not torch.isfinite(p) or not torch.isfinite(s):
                valid_scene = False
                break
            cur_psnr += p.item()
            cur_ssim += s.item()

        if not valid_scene:
            continue

        cur_psnr /= v
        cur_ssim /= v
        psnr_sum += cur_psnr
        ssim_sum += cur_ssim
        n += 1
        pbar.set_postfix(PSNR=f"{cur_psnr:.3f}", SSIM=f"{cur_ssim:.4f}")

    avg_psnr = psnr_sum / max(n, 1)
    avg_ssim = ssim_sum / max(n, 1)
    print(f"[{tag} {epoch}] PSNR={avg_psnr:.4f} SSIM={avg_ssim:.6f}")
    return avg_psnr, avg_ssim


@torch.no_grad()
def save_center_visuals(
    model,
    dataset,
    epoch,
    save_dir,
    prefix="raw",
    sample_index=None,
    random_sample=False,
    fixed_seed=None,
    metrics=None,
):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    if random_sample:
        if fixed_seed is not None:
            rng = random.Random(fixed_seed + epoch)
            idx = rng.randint(0, len(dataset) - 1)
        else:
            idx = random.randint(0, len(dataset) - 1)
    else:
        idx = 0 if sample_index is None else int(sample_index) % len(dataset)

    lr_rgb_stack, _, gt_rgb_stack = dataset[idx]
    lr_rgb_stack = lr_rgb_stack.unsqueeze(0).to(DEVICE)
    gt_rgb_stack = gt_rgb_stack.unsqueeze(0).to(DEVICE)

    with safe_amp_autocast(enabled=torch.cuda.is_available()):
        out = model(lr_rgb_stack)

    sr_rgb_stack = out["sr"].float().clamp(0, 1)
    if not torch.isfinite(sr_rgb_stack).all():
        print(f"[Visualize] epoch {epoch}: SR contains non-finite values, skip.")
        return

    center_idx = lr_rgb_stack.shape[1] // 2

    lr_center = lr_rgb_stack[:, center_idx]
    sr_center = sr_rgb_stack[:, center_idx]
    gt_center = gt_rgb_stack[:, center_idx]

    if lr_center.shape[-2:] != sr_center.shape[-2:]:
        lr_center = F.interpolate(
            lr_center,
            size=sr_center.shape[-2:],
            mode="bicubic",
            align_corners=False,
        ).clamp(0, 1)

    epoch_dir = os.path.join(save_dir, f"epoch_{epoch:03d}")
    os.makedirs(epoch_dir, exist_ok=True)

    save_image_tensor(lr_center, os.path.join(epoch_dir, f"{prefix}_lr_center.png"))
    save_image_tensor(sr_center, os.path.join(epoch_dir, f"{prefix}_sr_center.png"))
    save_image_tensor(gt_center, os.path.join(epoch_dir, f"{prefix}_gt_center.png"))

    lines = [
        f"epoch: {epoch}",
        f"prefix: {prefix}",
        f"sample_index: {idx}",
        f"random_sample: {random_sample}",
        f"center_view_index: {center_idx}",
        f"lr_shape: {tuple(lr_center.shape)}",
        f"sr_shape: {tuple(sr_center.shape)}",
        f"gt_shape: {tuple(gt_center.shape)}",
    ]

    if metrics is not None and isinstance(metrics, dict):
        lines.append("")
        lines.append("[metrics]")
        for k, v in metrics.items():
            lines.append(f"{k}: {v}")

    with open(os.path.join(epoch_dir, "params.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# =========================================================
# Training helpers
# =========================================================
def create_train_loader(cfg: TrainConfig, hr_patch: int):
    train_set = LightFieldSRDataset(
        cfg.DATA_ROOT,
        cfg.TRAIN_SPLIT,
        num_views=cfg.NUM_VIEWS,
        scale=cfg.SCALE,
        hr_patch=hr_patch,
        repeat=cfg.TRAIN_REPEAT,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS_TRAIN,
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg.NUM_WORKERS_TRAIN > 0,
    )
    return train_set, train_loader


def _is_no_weight_decay(name: str, param: torch.nn.Parameter) -> bool:
    lname = name.lower()
    if param.ndim <= 1:
        return True
    if name.endswith(".bias"):
        return True
    if "pos_embed" in lname:
        return True
    if "norm" in lname or "bn" in lname:
        return True
    return False


def build_optimizer(model: nn.Module, cfg: TrainConfig):
    buckets = {
        "base": {"decay": [], "no_decay": []},
        "fusion": {"decay": [], "no_decay": []},
        "head": {"decay": [], "no_decay": []},
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith(("reconstruction_head.", "upsample_head.")):
            bucket = "head"
        elif (
            name.startswith(("dbde_module.", "dual_branch."))
            or name.startswith(("high_frequency_fusion.", "concat_fusion."))
            or name.startswith(("casd_encoder.high_frequency_taps.", "encoder.selected_high_extractors."))
            or name.startswith(("casd_encoder.high_frequency_gates.", "encoder.selected_high_gates."))
        ):
            bucket = "fusion"
        else:
            bucket = "base"

        decay_type = "no_decay" if _is_no_weight_decay(name, param) else "decay"
        buckets[bucket][decay_type].append(param)

    lr_map = {
        "base": cfg.BASE_LR,
        "fusion": cfg.BASE_LR * cfg.FUSION_LR_RATIO,
        "head": cfg.BASE_LR * cfg.HEAD_LR_RATIO,
    }

    param_groups = []
    for bucket in ["base", "fusion", "head"]:
        if buckets[bucket]["decay"]:
            param_groups.append({
                "params": buckets[bucket]["decay"],
                "lr": lr_map[bucket],
                "weight_decay": cfg.WEIGHT_DECAY,
                "group_name": bucket,
            })
        if buckets[bucket]["no_decay"]:
            param_groups.append({
                "params": buckets[bucket]["no_decay"],
                "lr": lr_map[bucket],
                "weight_decay": 0.0,
                "group_name": bucket,
            })

    optimizer = optim.AdamW(param_groups, betas=cfg.BETAS)
    return optimizer


def get_group_lr(optimizer, group_name: str) -> float:
    vals = [g["lr"] for g in optimizer.param_groups if g.get("group_name") == group_name]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def build_scheduler(optimizer, steps_per_epoch, cfg: TrainConfig):
    total_steps = max(cfg.EPOCHS * steps_per_epoch, 1)
    warmup_steps = max(cfg.WARMUP_EPOCHS * steps_per_epoch, 1)
    hold_steps = max(cfg.HOLD_EPOCHS * steps_per_epoch, 0)
    min_lr_ratio = cfg.MIN_LR_RATIO

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if current_step < warmup_steps + hold_steps:
            return 1.0
        progress = float(current_step - warmup_steps - hold_steps) / float(max(total_steps - warmup_steps - hold_steps, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def zero_optimizer_state(optimizer, scaler):
    optimizer.zero_grad(set_to_none=True)
    try:
        scaler.update()
    except Exception:
        pass


def optimizer_step(model, optimizer, scaler, scheduler, clip_norm):
    scaler.unscale_(optimizer)

    if not grads_are_finite(model):
        zero_optimizer_state(optimizer, scaler)
        return False, "nonfinite_grad"

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
    if not torch.isfinite(grad_norm):
        zero_optimizer_state(optimizer, scaler)
        return False, "bad_gradnorm"

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    return True, float(grad_norm)


def parse_config_from_args() -> TrainConfig:
    """Parse common command-line overrides while keeping editable defaults."""

    parser = argparse.ArgumentParser(description="Train CASD-DENet x2 for light field image super-resolution.")
    parser.add_argument("--network", dest="NETWORK_PY", default=CFG.NETWORK_PY, help="Path to casd_denet_x2.py.")
    parser.add_argument("--data-root", dest="DATA_ROOT", default=CFG.DATA_ROOT, help="Dataset root directory.")
    parser.add_argument("--save-dir", dest="SAVE_DIR", default=CFG.SAVE_DIR, help="Checkpoint output directory.")
    parser.add_argument("--log-dir", dest="LOG_DIR", default=CFG.LOG_DIR, help="Log output directory.")
    parser.add_argument("--vis-dir", dest="VIS_DIR", default=CFG.VIS_DIR, help="Visualization output directory.")
    parser.add_argument("--scale", dest="SCALE", type=int, default=CFG.SCALE, choices=(2, 4), help="Upsampling scale.")
    parser.add_argument("--feat-ch", dest="FEAT_CH", type=int, default=CFG.FEAT_CH, help="Feature channel width.")
    parser.add_argument("--epochs", dest="EPOCHS", type=int, default=CFG.EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch-size", dest="BATCH_SIZE", type=int, default=CFG.BATCH_SIZE, help="Training batch size.")
    parser.add_argument("--patch-schedule", default="1:96,25:128,90:160", help="Progressive HR patch schedule, e.g. 1:96,25:128,90:160.")
    parser.add_argument("--grad-accum", dest="GRAD_ACCUM", type=int, default=CFG.GRAD_ACCUM, help="Gradient accumulation steps.")
    parser.add_argument("--num-workers-train", dest="NUM_WORKERS_TRAIN", type=int, default=CFG.NUM_WORKERS_TRAIN)
    parser.add_argument("--num-workers-val", dest="NUM_WORKERS_VAL", type=int, default=CFG.NUM_WORKERS_VAL)
    parser.add_argument("--resume-from", dest="RESUME_FROM", default=CFG.RESUME_FROM, help="Checkpoint to resume from.")
    parser.add_argument("--resume-full", dest="RESUME_MODEL_ONLY", action="store_false", help="Resume optimizer/scheduler/scaler states too.")
    parser.set_defaults(RESUME_MODEL_ONLY=CFG.RESUME_MODEL_ONLY)

    args = parser.parse_args()
    patch_schedule_arg = getattr(args, "patch_schedule")
    delattr(args, "patch_schedule")

    cfg = TrainConfig()
    for key, value in vars(args).items():
        setattr(cfg, key, value)

    if patch_schedule_arg:
        schedule = []
        for item in patch_schedule_arg.split(","):
            start_epoch, patch_size = item.split(":")
            schedule.append((int(start_epoch), int(patch_size)))
        cfg.PATCH_SCHEDULE = tuple(schedule)

    cfg.RUN_NAME = f"CASD-DENet_x{cfg.SCALE}"
    return cfg


if __name__ == "__main__":
    cfg = parse_config_from_args()
    print("Using device:", DEVICE)
    ensure_dir(cfg.SAVE_DIR)
    ensure_dir(cfg.LOG_DIR)
    ensure_dir(cfg.VIS_DIR)

    set_random_seed(cfg.SEED)
    build_lfsr_net, _ = load_network_builder(cfg.NETWORK_PY)

    initial_patch = get_patch_for_epoch(cfg, 1)
    train_set, train_loader = create_train_loader(cfg, initial_patch)
    current_train_patch = initial_patch

    val_set = LightFieldSRDataset(
        cfg.DATA_ROOT,
        cfg.VAL_SPLIT,
        num_views=cfg.NUM_VIEWS,
        scale=cfg.SCALE,
        hr_patch=cfg.VAL_HR_PATCH,
        repeat=1,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        num_workers=cfg.NUM_WORKERS_VAL,
        pin_memory=True,
        persistent_workers=cfg.NUM_WORKERS_VAL > 0,
    )

    model = build_lfsr_net(
        num_views=cfg.NUM_VIEWS,
        feat_ch=cfg.FEAT_CH,
        scale_factor=cfg.SCALE,
        an=3,
        encoder_blocks=cfg.ENCODER_BLOCKS,
        epi_layers=cfg.APR_LAYERS,
        num_heads=cfg.NUM_HEADS,
        ffn_expansion=cfg.FFN_EXPANSION,
    ).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")
    save_config_txt(cfg, total_params)

    criterion = ProgressiveCompositeReconstructionLoss(total_epochs=cfg.EPOCHS).to(DEVICE)
    optimizer = build_optimizer(model, cfg)

    steps_per_epoch = math.ceil(len(train_loader) / cfg.GRAD_ACCUM)
    scheduler = build_scheduler(optimizer, steps_per_epoch, cfg)

    scaler = GradScaler(enabled=cfg.USE_AMP and torch.cuda.is_available())
    ema = EMA(model, decay=cfg.EMA_DECAY) if cfg.USE_EMA else None

    log_path = os.path.join(cfg.LOG_DIR, "train_log.txt")
    if not os.path.exists(log_path):
        append_log(
            log_path,
            "Epoch\tTrainPatch\tTrainLoss\tMain\tAux\tPix\tPixMSE\tRes\tResMSE\tGrad\tLap\tDetail\tSSIMLoss\tAng\tEdge\tCenter\tRGB\tRawPSNR\tRawSSIM\tEMA_PSNR\tEMA_SSIM\tLR_Base\tLR_Fusion\tLR_Head\tSkippedTrainBatches"
        )

    best_raw_psnr = -1.0
    best_raw_ssim = -1.0
    best_ema_psnr = -1.0
    best_ema_ssim = -1.0
    start_epoch = 1

    if cfg.RESUME_FROM and os.path.isfile(cfg.RESUME_FROM):
        ckpt = torch.load(cfg.RESUME_FROM, map_location=DEVICE)
        model_state = ckpt.get("model_state", ckpt)
        missing, unexpected = model.load_state_dict(model_state, strict=False)
        print(f"Loaded model from {cfg.RESUME_FROM} | missing={len(missing)} unexpected={len(unexpected)}")

        if not cfg.RESUME_MODEL_ONLY:
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scheduler_state" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            if "scaler_state" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_raw_psnr = ckpt.get("best_raw_psnr", -1.0)
            best_raw_ssim = ckpt.get("best_raw_ssim", -1.0)
            best_ema_psnr = ckpt.get("best_ema_psnr", -1.0)
            best_ema_ssim = ckpt.get("best_ema_ssim", -1.0)
            if cfg.USE_EMA and ema is not None and "ema_state" in ckpt:
                ema.shadow.load_state_dict(ckpt["ema_state"], strict=False)
            print(f"Resumed full state from {cfg.RESUME_FROM} (epoch {start_epoch - 1})")
        elif cfg.USE_EMA and ema is not None:
            ema.shadow.load_state_dict(model.state_dict(), strict=False)

    print(f"Training {cfg.EPOCHS} epochs | feat_ch={cfg.FEAT_CH} | initial_patch={current_train_patch} | val_patch={cfg.VAL_HR_PATCH}")
    print("Model: shallow_feature_extractor -> CASD encoder -> DBDE -> high-frequency fusion -> skip add -> reconstruction head")
    print("Strategy: progressive composite reconstruction loss + angular/detail/color constraints + warmup/hold/cosine schedule")

    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        target_patch = get_patch_for_epoch(cfg, epoch)
        if target_patch != current_train_patch:
            train_set, train_loader = create_train_loader(cfg, target_patch)
            current_train_patch = target_patch
            print(f"[Epoch {epoch}] Rebuilt training loader with HR patch = {current_train_patch}")

        criterion.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = total_main = total_aux = 0.0
        total_pix = total_pix_mse = total_res = total_res_mse = 0.0
        total_grad = total_lap = total_detail = total_ssim = 0.0
        total_ang = total_edge = total_center = total_rgb = 0.0
        steps = 0
        skipped_train_batches = 0
        skip_reasons = {
            "oom_forward": 0,
            "nonfinite_loss": 0,
            "oom_backward": 0,
            "nonfinite_grad": 0,
            "bad_gradnorm": 0,
        }

        pbar = tqdm(train_loader, desc=f"Train {epoch}/{cfg.EPOCHS}", ncols=220)
        for batch_idx, (lr_rgb_batch, gt_y_batch, gt_rgb_batch) in enumerate(pbar):
            lr_rgb_batch = lr_rgb_batch.to(DEVICE, non_blocking=True)
            gt_y_batch = gt_y_batch.to(DEVICE, non_blocking=True)
            gt_rgb_batch = gt_rgb_batch.to(DEVICE, non_blocking=True)

            try:
                with safe_amp_autocast(enabled=cfg.USE_AMP and torch.cuda.is_available()):
                    out = model(lr_rgb_batch)
                    loss_dict = criterion(out, gt_y_batch, gt_rgb_batch)
                    total_loss_tensor = loss_dict["total"]
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    skipped_train_batches += 1
                    skip_reasons["oom_forward"] += 1
                    pbar.set_postfix(skip=skipped_train_batches, note="oom_forward")
                    continue
                raise

            if not torch.isfinite(total_loss_tensor):
                optimizer.zero_grad(set_to_none=True)
                skipped_train_batches += 1
                skip_reasons["nonfinite_loss"] += 1
                pbar.set_postfix(skip=skipped_train_batches, note="nonfinite_loss")
                continue

            loss = total_loss_tensor / cfg.GRAD_ACCUM

            try:
                scaler.scale(loss).backward()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    skipped_train_batches += 1
                    skip_reasons["oom_backward"] += 1
                    pbar.set_postfix(skip=skipped_train_batches, note="oom_backward")
                    continue
                raise

            do_step = ((batch_idx + 1) % cfg.GRAD_ACCUM == 0) or ((batch_idx + 1) == len(train_loader))
            if do_step:
                ok, info = optimizer_step(model, optimizer, scaler, scheduler, cfg.CLIP_NORM)
                if not ok:
                    skipped_train_batches += 1
                    reason = str(info)
                    if reason in skip_reasons:
                        skip_reasons[reason] += 1
                    pbar.set_postfix(skip=skipped_train_batches, note=reason)
                    continue
                if cfg.USE_EMA and ema is not None and epoch >= cfg.EMA_START:
                    ema.update(model)

            total_loss += total_loss_tensor.detach().item()
            total_main += loss_dict["main"].item()
            total_aux += loss_dict["aux"].item()
            total_pix += loss_dict["pix"].item()
            total_pix_mse += loss_dict["pix_mse"].item()
            total_res += loss_dict["res"].item()
            total_res_mse += loss_dict["res_mse"].item()
            total_grad += loss_dict["grad"].item()
            total_lap += loss_dict["lap"].item()
            total_detail += loss_dict["detail"].item()
            total_ssim += loss_dict["ssim"].item()
            total_ang += loss_dict["ang"].item()
            total_edge += loss_dict["edge"].item()
            total_center += loss_dict["center"].item()
            total_rgb += loss_dict["rgb"].item()
            steps += 1

            lr_base = get_group_lr(optimizer, "base")
            lr_fusion = get_group_lr(optimizer, "fusion")
            lr_head = get_group_lr(optimizer, "head")
            pbar.set_postfix(
                patch=current_train_patch,
                loss=f"{loss_dict['total'].item():.4f}",
                pix=f"{loss_dict['pix'].item():.4f}",
                pmse=f"{loss_dict['pix_mse'].item():.5f}",
                rmse=f"{loss_dict['res_mse'].item():.5f}",
                ssim=f"{loss_dict['ssim'].item():.4f}",
                edge=f"{loss_dict['edge'].item():.4f}",
                lr0=f"{lr_base:.2e}",
                lr1=f"{lr_fusion:.2e}",
                lr2=f"{lr_head:.2e}",
                skip=skipped_train_batches,
            )

        if steps == 0:
            raise RuntimeError(
                f"All training batches were skipped at epoch {epoch}. "
                f"skip_reasons={skip_reasons}"
            )

        avg_loss = total_loss / max(steps, 1)
        avg_main = total_main / max(steps, 1)
        avg_aux = total_aux / max(steps, 1)
        avg_pix = total_pix / max(steps, 1)
        avg_pix_mse = total_pix_mse / max(steps, 1)
        avg_res = total_res / max(steps, 1)
        avg_res_mse = total_res_mse / max(steps, 1)
        avg_grad = total_grad / max(steps, 1)
        avg_lap = total_lap / max(steps, 1)
        avg_detail = total_detail / max(steps, 1)
        avg_ssim = total_ssim / max(steps, 1)
        avg_ang = total_ang / max(steps, 1)
        avg_edge = total_edge / max(steps, 1)
        avg_center = total_center / max(steps, 1)
        avg_rgb = total_rgb / max(steps, 1)

        raw_psnr, raw_ssim = validate(model, val_loader, epoch, scale=cfg.SCALE, shave=cfg.VAL_SHAVE, tag="Raw")
        ema_psnr, ema_ssim = 0.0, 0.0
        if cfg.USE_EMA and ema is not None and epoch >= cfg.EMA_START:
            ema_psnr, ema_ssim = validate(ema.get_model(), val_loader, epoch, scale=cfg.SCALE, shave=cfg.VAL_SHAVE, tag="EMA")

        lr_base = get_group_lr(optimizer, "base")
        lr_fusion = get_group_lr(optimizer, "fusion")
        lr_head = get_group_lr(optimizer, "head")
        append_log(
            log_path,
            f"{epoch}\t{current_train_patch}\t{avg_loss:.6f}\t{avg_main:.6f}\t{avg_aux:.6f}\t{avg_pix:.6f}\t{avg_pix_mse:.8f}\t{avg_res:.6f}\t{avg_res_mse:.8f}\t{avg_grad:.6f}\t{avg_lap:.6f}\t{avg_detail:.6f}\t{avg_ssim:.6f}\t{avg_ang:.6f}\t{avg_edge:.6f}\t{avg_center:.6f}\t{avg_rgb:.6f}\t{raw_psnr:.4f}\t{raw_ssim:.6f}\t{ema_psnr:.4f}\t{ema_ssim:.6f}\t{lr_base:.2e}\t{lr_fusion:.2e}\t{lr_head:.2e}\t{skipped_train_batches}"
        )

        if epoch % cfg.VIS_EVERY == 0:
            vis_model = ema.get_model() if (
                cfg.VIS_USE_EMA and cfg.USE_EMA and ema is not None and epoch >= cfg.EMA_START
            ) else model

            vis_info = {
                "train_patch": f"{current_train_patch}",
                "raw_psnr": f"{raw_psnr:.4f}",
                "raw_ssim": f"{raw_ssim:.6f}",
                "ema_psnr": f"{ema_psnr:.4f}",
                "ema_ssim": f"{ema_ssim:.6f}",
                "train_loss": f"{avg_loss:.6f}",
                "main_loss": f"{avg_main:.6f}",
                "aux_loss": f"{avg_aux:.6f}",
                "lr_base": f"{lr_base:.3e}",
                "lr_fusion": f"{lr_fusion:.3e}",
                "lr_head": f"{lr_head:.3e}",
            }

            save_center_visuals(
                vis_model,
                val_set,
                epoch,
                save_dir=cfg.VIS_DIR,
                prefix="ema" if (cfg.VIS_USE_EMA and cfg.USE_EMA and ema is not None and epoch >= cfg.EMA_START) else "raw",
                random_sample=cfg.VIS_RANDOM,
                sample_index=cfg.VIS_SAMPLE_INDEX,
                fixed_seed=42,
                metrics=vis_info,
            )

        save_dict = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_raw_psnr": max(best_raw_psnr, raw_psnr),
            "best_raw_ssim": max(best_raw_ssim, raw_ssim),
            "best_ema_psnr": max(best_ema_psnr, ema_psnr),
            "best_ema_ssim": max(best_ema_ssim, ema_ssim),
            "train_patch": current_train_patch,
        }
        if cfg.USE_EMA and ema is not None:
            save_dict["ema_state"] = ema.get_model().state_dict()

        if raw_psnr > best_raw_psnr:
            best_raw_psnr = raw_psnr
            save_dict["best_raw_psnr"] = best_raw_psnr
            torch.save(save_dict, os.path.join(cfg.SAVE_DIR, "best_raw_psnr.pth"))
            print(f"★ New best raw PSNR: {best_raw_psnr:.4f} (epoch {epoch})")

        if raw_ssim > best_raw_ssim:
            best_raw_ssim = raw_ssim
            save_dict["best_raw_ssim"] = best_raw_ssim
            torch.save(save_dict, os.path.join(cfg.SAVE_DIR, "best_raw_ssim.pth"))
            print(f"★ New best raw SSIM: {best_raw_ssim:.6f} (epoch {epoch})")

        if cfg.USE_EMA and ema is not None and epoch >= cfg.EMA_START:
            if ema_psnr > best_ema_psnr:
                best_ema_psnr = ema_psnr
                save_dict["best_ema_psnr"] = best_ema_psnr
                torch.save(save_dict, os.path.join(cfg.SAVE_DIR, "best_ema_psnr.pth"))
                print(f"★ New best EMA PSNR: {best_ema_psnr:.4f} (epoch {epoch})")

            if ema_ssim > best_ema_ssim:
                best_ema_ssim = ema_ssim
                save_dict["best_ema_ssim"] = best_ema_ssim
                torch.save(save_dict, os.path.join(cfg.SAVE_DIR, "best_ema_ssim.pth"))
                print(f"★ New best EMA SSIM: {best_ema_ssim:.6f} (epoch {epoch})")

        torch.save(save_dict, os.path.join(cfg.SAVE_DIR, "last.pth"))
        if epoch % cfg.SAVE_EVERY == 0:
            torch.save(save_dict, os.path.join(cfg.SAVE_DIR, f"epoch_{epoch:03d}.pth"))

    print(
        f"Training finished. Best raw PSNR={best_raw_psnr:.4f} Best raw SSIM={best_raw_ssim:.6f} | "
        f"Best EMA PSNR={best_ema_psnr:.4f} Best EMA SSIM={best_ema_ssim:.6f}"
    )
