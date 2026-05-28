"""CASD-DENet x2 network for light field image super-resolution.

The implementation follows the names used in the paper:
CASD-DENet, CASD Block, Angular-Spatial Aggregator (ASA), Dual-Axis
Parallax Reasoner (H-APR/V-APR), View-Aware Context (VAC) Calibrator,
DBDE Module, and selective high-frequency feature preservation.

Expected tensor layout is [B, A, C, H, W], where A = U x V. For the
released model configuration A=9 corresponds to a 3x3 light field.
"""

from __future__ import annotations

from collections import OrderedDict
import re
from typing import Dict, Iterable, List, MutableMapping, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Color-space utilities
# -----------------------------------------------------------------------------
def rgb_to_ycbcr(img: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Convert RGB light-field stacks to YCbCr.

    Args:
        img: RGB tensor with shape [B, A, 3, H, W] and range [0, 1].

    Returns:
        Three tensors (Y, Cb, Cr), each with shape [B, A, 1, H, W].
    """

    if img.ndim != 5 or img.size(2) != 3:
        raise ValueError(f"Expected [B, A, 3, H, W] RGB input, got {tuple(img.shape)}")
    r = img[:, :, 0:1]
    g = img[:, :, 1:2]
    b = img[:, :, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.500 * b + 0.5
    cr = 0.500 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y: Tensor, cb: Tensor, cr: Tensor) -> Tensor:
    """Convert YCbCr light-field stacks back to RGB."""

    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return torch.clamp(torch.cat([r, g, b], dim=2), 0.0, 1.0)


def bilinear_upsample_5d(x: Tensor, scale_factor: int) -> Tensor:
    """Bilinearly upsample a [B, A, C, H, W] tensor."""

    b, a, c, h, w = x.shape
    x_up = F.interpolate(
        x.reshape(b * a, c, h, w),
        scale_factor=scale_factor,
        mode="bilinear",
        align_corners=False,
    )
    return x_up.reshape(b, a, c, h * scale_factor, w * scale_factor)


# -----------------------------------------------------------------------------
# Basic layers
# -----------------------------------------------------------------------------
class ResidualScale(nn.Module):
    """Learnable scalar used to stabilize residual branches."""

    def __init__(self, init_value: float = 0.1) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init_value), dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


def _make_activation(act_layer: type[nn.Module]) -> nn.Module:
    if act_layer is nn.LeakyReLU:
        return act_layer(0.1, inplace=True)
    if act_layer in (nn.GELU, nn.Identity):
        return act_layer()
    try:
        return act_layer(inplace=True)
    except TypeError:
        return act_layer()


class ConvAct(nn.Sequential):
    """Convolution followed by an activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int | Tuple[int, int] = 3,
        s: int | Tuple[int, int] = 1,
        p: int | Tuple[int, int] = 1,
        d: int | Tuple[int, int] = 1,
        groups: int = 1,
        act_layer: type[nn.Module] = nn.LeakyReLU,
    ) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, groups=groups),
            _make_activation(act_layer),
        )


class DepthwiseConvAct(nn.Sequential):
    """Depthwise separable convolution followed by an activation."""

    def __init__(
        self,
        ch: int,
        k: int | Tuple[int, int] = 3,
        s: int | Tuple[int, int] = 1,
        p: int | Tuple[int, int] = 1,
        d: int | Tuple[int, int] = 1,
        act_layer: type[nn.Module] = nn.LeakyReLU,
    ) -> None:
        super().__init__(
            nn.Conv2d(ch, ch, k, s, p, dilation=d, groups=ch),
            nn.Conv2d(ch, ch, 1),
            _make_activation(act_layer),
        )


class ChannelAttention(nn.Module):
    """Lightweight channel attention used by residual channel-attention blocks."""

    def __init__(self, ch: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(ch // reduction, 8)
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.body(x)


class RCAB(nn.Module):
    """Residual Channel Attention Block."""

    def __init__(self, ch: int, reduction: int = 16, res_scale: float = 0.1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
        self.ca = ChannelAttention(ch, reduction)
        self.res_scale = ResidualScale(res_scale)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.res_scale(self.ca(self.body(x)))


class ResidualGroup(nn.Module):
    """A compact residual group built from RCAB blocks."""

    def __init__(self, ch: int, num_blocks: int = 4, reduction: int = 16, res_scale: float = 0.1) -> None:
        super().__init__()
        body = [RCAB(ch, reduction=reduction, res_scale=res_scale) for _ in range(num_blocks)]
        body.append(nn.Conv2d(ch, ch, 3, 1, 1))
        self.body = nn.Sequential(*body)
        self.res_scale = ResidualScale(res_scale)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.res_scale(self.body(x))


# -----------------------------------------------------------------------------
# CASD encoder components
# -----------------------------------------------------------------------------
class StemFeatureLifter(nn.Module):
    """SFL: lift shallow features before CASD encoding."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            ConvAct(ch, ch, 3, 1, 1),
            ConvAct(ch, ch, 3, 1, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


class ViewpointPositionalPrior(nn.Module):
    """VPP: learnable angular-view positional prior."""

    def __init__(self, feat_ch: int, angular_resolution: int) -> None:
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, angular_resolution * angular_resolution, feat_ch))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: Tensor, batch_size: int, num_views: int, height: int, width: int) -> Tensor:
        pe = self.pos_embed[:, :num_views].unsqueeze(-1).unsqueeze(-1)
        pe = pe.expand(batch_size, -1, -1, height, width).reshape(batch_size * num_views, -1, height, width)
        return x + pe


class SequenceTransformerLayer(nn.Module):
    """Transformer block used inside H-APR and V-APR."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        ffn_expansion: int = 2,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        res_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(proj_dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * ffn_expansion)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(proj_dropout),
            nn.Linear(hidden, d_model),
        )
        self.res_scale1 = ResidualScale(res_scale)
        self.res_scale2 = ResidualScale(res_scale)

    def forward(self, x: Tensor) -> Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + self.res_scale1(self.drop1(attn_out))
        x = x + self.res_scale2(self.ffn(self.norm2(x)))
        return x


class AngularSpatialAggregator(nn.Module):
    """ASA: aggregate local spatial-angular cues for each SAI feature."""

    def __init__(self, ch: int, num_layers: int = 5) -> None:
        super().__init__()
        self.body = nn.Sequential(*[ConvAct(ch, ch, 3, 1, 1) for _ in range(num_layers)])
        self.proj = nn.Conv2d(ch, ch, 3, 1, 1)
        self.res_scale = ResidualScale(0.1)

    def forward(self, x: Tensor) -> Tensor:
        b, a, c, h, w = x.shape
        x_flat = x.reshape(b * a, c, h, w)
        out = x_flat + self.res_scale(self.proj(self.body(x_flat)))
        return out.reshape(b, a, c, h, w)


class AxialParallaxReasoner(nn.Module):
    """H-APR or V-APR branch used by the Dual-Axis Parallax Reasoner."""

    def __init__(self, ch: int, axis: str, num_heads: int = 4, ffn_expansion: int = 2) -> None:
        super().__init__()
        if axis not in {"horizontal", "vertical"}:
            raise ValueError("axis must be 'horizontal' or 'vertical'")
        self.axis = axis
        if axis == "horizontal":
            self.pre_kernel = nn.Sequential(
                ConvAct(ch, ch, k=(1, 5), s=1, p=(0, 2)),
                DepthwiseConvAct(ch, k=(1, 3), s=1, p=(0, 1), act_layer=nn.LeakyReLU),
            )
        else:
            self.pre_kernel = nn.Sequential(
                ConvAct(ch, ch, k=(5, 1), s=1, p=(2, 0)),
                DepthwiseConvAct(ch, k=(3, 1), s=1, p=(1, 0), act_layer=nn.LeakyReLU),
            )
        self.transformer = SequenceTransformerLayer(
            d_model=ch,
            num_heads=num_heads,
            ffn_expansion=ffn_expansion,
            attn_dropout=0.0,
            proj_dropout=0.0,
            res_scale=0.1,
        )
        self.ffn = nn.Sequential(nn.Linear(ch, ch), nn.GELU(), nn.Linear(ch, ch))
        self.res_scale = ResidualScale(0.1)

    def forward(self, x: Tensor) -> Tensor:
        b, a, c, h, w = x.shape
        x_flat = x.reshape(b * a, c, h, w)
        feat = self.pre_kernel(x_flat).reshape(b, a, c, h, w)

        if self.axis == "horizontal":
            seq = feat.permute(0, 3, 1, 4, 2).reshape(b * h, a * w, c)
            seq = self.ffn(self.transformer(seq))
            out = seq.reshape(b, h, a, w, c).permute(0, 2, 4, 1, 3)
        else:
            seq = feat.permute(0, 4, 1, 3, 2).reshape(b * w, a * h, c)
            seq = self.ffn(self.transformer(seq))
            out = seq.reshape(b, w, a, h, c).permute(0, 2, 4, 3, 1)

        return x + self.res_scale(out)


class DualAxisParallaxReasoner(nn.Module):
    """Dual-Axis Parallax Reasoner with H-APR and V-APR branches."""

    def __init__(self, ch: int, num_layers: int = 2, num_heads: int = 4, ffn_expansion: int = 2) -> None:
        super().__init__()
        self.horizontal_apr = nn.ModuleList(
            [AxialParallaxReasoner(ch, axis="horizontal", num_heads=num_heads, ffn_expansion=ffn_expansion) for _ in range(num_layers)]
        )
        self.vertical_apr = nn.ModuleList(
            [AxialParallaxReasoner(ch, axis="vertical", num_heads=num_heads, ffn_expansion=ffn_expansion) for _ in range(num_layers)]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
        self.res_scale = ResidualScale(0.1)

    def forward(self, x: Tensor) -> Tensor:
        b, a, c, h, w = x.shape
        x_h = x
        x_v = x
        for h_apr, v_apr in zip(self.horizontal_apr, self.vertical_apr):
            x_h = h_apr(x_h)
            x_v = v_apr(x_v)

        fused = self.fuse(
            torch.cat(
                [x_h.reshape(b * a, c, h, w), x_v.reshape(b * a, c, h, w)],
                dim=1,
            )
        ).reshape(b, a, c, h, w)
        return x + self.res_scale(fused)


class ViewAwareContextCalibrator(nn.Module):
    """VAC Calibrator: gated calibration using shared context and view deviations."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.statistics_deviation_path = nn.Sequential(
            nn.Conv2d(ch * 3, ch, 1),
            nn.LeakyReLU(0.1, inplace=True),
            DepthwiseConvAct(ch, 3, 1, 1),
            RCAB(ch, 16, 0.1),
        )
        self.gating_path = nn.Sequential(nn.Conv2d(ch * 2, ch, 1), nn.Sigmoid())
        self.out_proj = nn.Conv2d(ch, ch, 3, 1, 1)
        self.res_scale = ResidualScale(0.1)

    def forward(self, x: Tensor) -> Tensor:
        b, a, c, h, w = x.shape
        mean_context = x.mean(dim=1, keepdim=True).expand(-1, a, -1, -1, -1)
        view_deviation = x - mean_context

        residual_input = torch.cat([x, mean_context, view_deviation], dim=2).reshape(b * a, c * 3, h, w)
        residual = self.out_proj(self.statistics_deviation_path(residual_input)).reshape(b, a, c, h, w)

        gate_input = torch.cat(
            [x.reshape(b * a, c, h, w), mean_context.reshape(b * a, c, h, w)],
            dim=1,
        )
        gate = self.gating_path(gate_input).reshape(b, a, c, h, w)
        return x + self.res_scale(gate * residual)


class CASDBlock(nn.Module):
    """Context-Aware Spatial-Angular-Disparity Block."""

    def __init__(self, ch: int, asa_layers: int = 5, apr_layers: int = 2, num_heads: int = 4, ffn_expansion: int = 2) -> None:
        super().__init__()
        self.asa = AngularSpatialAggregator(ch, num_layers=asa_layers)
        self.parallax_reasoner = DualAxisParallaxReasoner(
            ch,
            num_layers=apr_layers,
            num_heads=num_heads,
            ffn_expansion=ffn_expansion,
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
        self.vac_calibrator = ViewAwareContextCalibrator(ch)
        self.res_scale = ResidualScale(0.1)

    def forward(self, x: Tensor) -> Tensor:
        b, a, c, h, w = x.shape
        asa_feat = self.asa(x)
        parallax_feat = self.parallax_reasoner(x)
        fused = self.fusion(
            torch.cat(
                [asa_feat.reshape(b * a, c, h, w), parallax_feat.reshape(b * a, c, h, w)],
                dim=1,
            )
        ).reshape(b, a, c, h, w)
        fused = x + self.res_scale(fused)
        return self.vac_calibrator(fused)


# -----------------------------------------------------------------------------
# DBDE and high-frequency preservation modules
# -----------------------------------------------------------------------------
class LowFrequencyDetailBranch(nn.Module):
    """Low-frequency branch in DBDE for stable structural cues."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            ResidualGroup(ch, num_blocks=2, reduction=16, res_scale=0.1),
            ResidualGroup(ch, num_blocks=2, reduction=16, res_scale=0.1),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
        self.res_scale = ResidualScale(0.10)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.res_scale(self.body(x))


class HighFrequencyDistiller(nn.Module):
    """HF-Distiller: directional high-frequency feature extraction."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.pre = nn.Sequential(ConvAct(ch, ch, 3, 1, 1), RCAB(ch, 16, 0.1))
        self.horizontal_detail = nn.Sequential(ConvAct(ch, ch, (1, 7), 1, (0, 3)), ConvAct(ch, ch, (1, 5), 1, (0, 2)))
        self.vertical_detail = nn.Sequential(ConvAct(ch, ch, (7, 1), 1, (3, 0)), ConvAct(ch, ch, (5, 1), 1, (2, 0)))
        self.diagonal_detail = nn.Sequential(ConvAct(ch, ch, 3, 1, 2, d=2), ConvAct(ch, ch, 3, 1, 3, d=3))
        self.fusion = nn.Sequential(
            nn.Conv2d(ch * 4, ch, 1),
            nn.LeakyReLU(0.1, inplace=True),
            RCAB(ch, 16, 0.1),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
        self.res_scale = ResidualScale(0.10)

    def forward(self, x: Tensor) -> Tensor:
        base = self.pre(x)
        h_detail = self.horizontal_detail(base)
        v_detail = self.vertical_detail(base)
        d_detail = self.diagonal_detail(base)
        detail = self.fusion(torch.cat([base, h_detail, v_detail, d_detail], dim=1))
        return x + self.res_scale(detail)


class DBDEModule(nn.Module):
    """Dual-Branch Detail Enhancement Module."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.low_frequency_branch = LowFrequencyDetailBranch(ch)
        self.hf_distiller = HighFrequencyDistiller(ch)
        self.mixing = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1),
            nn.LeakyReLU(0.1, inplace=True),
            RCAB(ch, 16, 0.1),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
        self.res_scale = ResidualScale(0.08)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        low_feat = self.low_frequency_branch(x)
        high_feat = self.hf_distiller(x)
        enhanced_feat = x + self.res_scale(self.mixing(torch.cat([low_feat, high_feat], dim=1)))
        return low_feat, high_feat, enhanced_feat


class CASDEncoder(nn.Module):
    """CASD encoder with SFL, VPP, stacked CASD Blocks, and HF taps."""

    def __init__(
        self,
        in_ch: int = 72,
        feat_ch: int = 72,
        angular_resolution: int = 3,
        num_blocks: int = 4,
        apr_layers: int = 2,
        num_heads: int = 4,
        ffn_expansion: int = 2,
    ) -> None:
        super().__init__()
        self.angular_resolution = angular_resolution
        self.feat_ch = feat_ch
        self.num_blocks = num_blocks
        self.stem_feature_lifter = StemFeatureLifter(feat_ch) if in_ch == feat_ch else nn.Sequential(
            ConvAct(in_ch, feat_ch, 3, 1, 1),
            ConvAct(feat_ch, feat_ch, 3, 1, 1),
        )
        self.viewpoint_positional_prior = ViewpointPositionalPrior(feat_ch, angular_resolution)
        self.blocks = nn.ModuleList(
            [
                CASDBlock(
                    feat_ch,
                    asa_layers=5,
                    apr_layers=apr_layers,
                    num_heads=num_heads,
                    ffn_expansion=ffn_expansion,
                )
                for _ in range(num_blocks)
            ]
        )

        self.hf_tap_indices = sorted({0, max(num_blocks - 2, 0)})
        self.high_frequency_taps = nn.ModuleDict({str(idx): HighFrequencyDistiller(feat_ch) for idx in self.hf_tap_indices})
        self.high_frequency_gates = nn.ModuleDict(
            {str(idx): nn.Sequential(nn.Conv2d(feat_ch, feat_ch, 1), nn.Sigmoid()) for idx in self.hf_tap_indices}
        )

        self.dense_block_fusion = nn.Sequential(
            nn.Conv2d(feat_ch * (num_blocks + 1), feat_ch, 1),
            nn.LeakyReLU(0.1, inplace=True),
            RCAB(feat_ch, 16, 0.1),
            nn.Conv2d(feat_ch, feat_ch, 3, 1, 1),
        )
        self.encoder_tail = nn.Sequential(ConvAct(feat_ch, feat_ch, 3, 1, 1), RCAB(feat_ch, 16, 0.1))

    def forward(self, x_in: Tensor) -> Tuple[Tensor, Dict[str, object]]:
        b, a, c, h, w = x_in.shape
        x_flat = x_in.reshape(b * a, c, h, w)
        shallow = self.stem_feature_lifter(x_flat)
        x = self.viewpoint_positional_prior(shallow, b, a, h, w).reshape(b, a, self.feat_ch, h, w)

        dense_feats: List[Tensor] = [x]
        selected_high_feats: List[Tensor] = []
        for block_idx, block in enumerate(self.blocks):
            x = block(x)
            x_flat = x.reshape(b * a, self.feat_ch, h, w)
            if block_idx in self.hf_tap_indices:
                high_feat = self.high_frequency_taps[str(block_idx)](x_flat)
                high_gate = self.high_frequency_gates[str(block_idx)](high_feat)
                x_flat = x_flat + 0.06 * high_gate * high_feat
                x = x_flat.reshape(b, a, self.feat_ch, h, w)
                selected_high_feats.append(high_feat.reshape(b, a, self.feat_ch, h, w))
            dense_feats.append(x)

        fused = self.dense_block_fusion(torch.cat([f.reshape(b * a, self.feat_ch, h, w) for f in dense_feats], dim=1))
        x = self.encoder_tail(fused) + shallow
        return x.reshape(b, a, self.feat_ch, h, w), {
            "selected_high_feats": selected_high_feats,
            "selected_high_indices": self.hf_tap_indices,
        }


class HighFrequencyConcatFusion(nn.Module):
    """Concatenate selected CASD HF taps and DBDE output, then compress."""

    def __init__(self, ch: int, num_selected_high: int = 2) -> None:
        super().__init__()
        self.ch = ch
        self.num_selected_high = num_selected_high
        self.fuse = ConvAct(ch * (num_selected_high + 1), ch, 3, 1, 1)

    def forward(self, selected_high_feats: Iterable[Tensor], dbde_feat: Tensor) -> Tensor:
        high_feats = list(selected_high_feats)
        if not high_feats:
            high_feats = [torch.zeros_like(dbde_feat) for _ in range(self.num_selected_high)]
        elif len(high_feats) < self.num_selected_high:
            high_feats.extend([high_feats[-1]] * (self.num_selected_high - len(high_feats)))
        else:
            high_feats = high_feats[: self.num_selected_high]

        b, a, c, h, w = dbde_feat.shape
        concat_list = [t.reshape(b * a, c, h, w) for t in high_feats]
        concat_list.append(dbde_feat.reshape(b * a, c, h, w))
        return self.fuse(torch.cat(concat_list, dim=1)).reshape(b, a, c, h, w)


class UpsamplingHead(nn.Module):
    """PixelShuffle-based residual upsampling head."""

    def __init__(self, ch: int, scale_factor: int) -> None:
        super().__init__()
        self.expand = nn.Conv2d(ch, ch * (scale_factor**2), 1, 1, 0)
        self.shuffle = nn.PixelShuffle(scale_factor)
        self.refine = ConvAct(ch, 1, 3, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.refine(self.shuffle(self.expand(x)))


# -----------------------------------------------------------------------------
# CASD-DENet
# -----------------------------------------------------------------------------
class CASDDENet(nn.Module):
    """Context-Aware Spatial-Angular-Disparity and Detail Enhancement Network."""

    def __init__(
        self,
        num_views: int = 9,
        feat_ch: int = 72,
        scale_factor: int = 2,
        angular_resolution: int = 3,
        encoder_blocks: int = 4,
        apr_layers: int = 2,
        num_heads: int = 4,
        ffn_expansion: int = 2,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.feat_ch = feat_ch
        self.scale_factor = scale_factor
        self.angular_resolution = angular_resolution

        self.shallow_feature_extractor = nn.Conv2d(1, feat_ch, 3, 1, 1)
        self.casd_encoder = CASDEncoder(
            in_ch=feat_ch,
            feat_ch=feat_ch,
            angular_resolution=angular_resolution,
            num_blocks=encoder_blocks,
            apr_layers=apr_layers,
            num_heads=num_heads,
            ffn_expansion=ffn_expansion,
        )
        self.dbde_module = DBDEModule(feat_ch)
        self.high_frequency_fusion = HighFrequencyConcatFusion(feat_ch, num_selected_high=2)
        self.reconstruction_head = UpsamplingHead(feat_ch, scale_factor)

    def forward(self, lr_stack: Tensor) -> Dict[str, Tensor | List[Tensor]]:
        if lr_stack.ndim != 5:
            raise ValueError(f"Expected [B, A, C, H, W] input, got {tuple(lr_stack.shape)}")
        b, a, c, h, w = lr_stack.shape
        if a != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {a}")

        if c == 3:
            use_rgb = True
            y, cb, cr = rgb_to_ycbcr(lr_stack)
        elif c == 1:
            use_rgb = False
            y = lr_stack
            cb = cr = None
        else:
            raise ValueError(f"Unsupported input channels: {c}. Expected 1 or 3.")

        shallow_feat = self.shallow_feature_extractor(y.reshape(b * a, 1, h, w)).reshape(b, a, self.feat_ch, h, w)
        enc_feat, enc_aux = self.casd_encoder(shallow_feat)

        low_feat, high_feat, dbde_flat = self.dbde_module(enc_feat.reshape(b * a, self.feat_ch, h, w))
        dbde_feat = dbde_flat.reshape(b, a, self.feat_ch, h, w)
        fused_feat = self.high_frequency_fusion(enc_aux["selected_high_feats"], dbde_feat)
        fused_with_skip = fused_feat + shallow_feat

        y_residual = self.reconstruction_head(fused_with_skip.reshape(b * a, self.feat_ch, h, w)).reshape(
            b, a, 1, h * self.scale_factor, w * self.scale_factor
        )
        y_base = bilinear_upsample_5d(y, self.scale_factor)
        sr_y = torch.clamp(y_base + y_residual, 0.0, 1.0)

        if use_rgb:
            cb_up = bilinear_upsample_5d(cb, self.scale_factor)  # type: ignore[arg-type]
            cr_up = bilinear_upsample_5d(cr, self.scale_factor)  # type: ignore[arg-type]
            sr_rgb = ycbcr_to_rgb(sr_y, cb_up, cr_up)
        else:
            cb_up = cr_up = None
            sr_rgb = sr_y

        out: Dict[str, Tensor | List[Tensor]] = {
            "sr": sr_rgb,
            "sr_y": sr_y,
            "y_base": y_base,
            "y_residual": y_residual,
            "shallow_feat": shallow_feat,
            "enc_feat": enc_feat,
            "selected_high_feats": enc_aux["selected_high_feats"],
            "dbde_low_feat": low_feat.reshape(b, a, self.feat_ch, h, w),
            "dbde_high_feat": high_feat.reshape(b, a, self.feat_ch, h, w),
            "dbde_out_feat": dbde_feat,
            "concat_fused_feat": fused_feat,
            "fused_with_skip": fused_with_skip,
            # Backward-compatible output names used by earlier scripts.
            "dual_low_feat": low_feat.reshape(b, a, self.feat_ch, h, w),
            "dual_high_feat": high_feat.reshape(b, a, self.feat_ch, h, w),
            "dual_out_feat": dbde_feat,
        }
        if cb_up is not None and cr_up is not None:
            out["cb_up"] = cb_up
            out["cr_up"] = cr_up
        return out


def remap_legacy_state_dict(state_dict: MutableMapping[str, Tensor]) -> "OrderedDict[str, Tensor]":
    """Map keys from earlier local experimental checkpoints to the release names.

    The model class names and module attributes were renamed for paper/GitHub
    consistency. This helper keeps old checkpoints loadable when possible.
    """

    remapped: "OrderedDict[str, Tensor]" = OrderedDict()
    for key, value in state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key

        # Top-level modules.
        new_key = new_key.replace("input_conv.", "shallow_feature_extractor.")
        new_key = new_key.replace("encoder.", "casd_encoder.")
        new_key = new_key.replace("dual_branch.", "dbde_module.")
        new_key = new_key.replace("concat_fusion.", "high_frequency_fusion.")
        new_key = new_key.replace("upsample_head.", "reconstruction_head.")

        # CASD encoder aliases used by the x2 exact training file.
        new_key = new_key.replace("casd_encoder.head.", "casd_encoder.stem_feature_lifter.body.")
        new_key = new_key.replace("casd_encoder.ape.", "casd_encoder.viewpoint_positional_prior.")

        # CASD blocks.
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+)\.sa\.", r"\1.asa.", new_key)
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+)\.disp\.", r"\1.parallax_reasoner.", new_key)
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+)\.calib\.", r"\1.vac_calibrator.", new_key)
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+)\.fuse\.", r"\1.fusion.", new_key)

        # H-APR / V-APR internals.
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+\.parallax_reasoner)\.h_layers\.", r"\1.horizontal_apr.", new_key)
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+\.parallax_reasoner)\.v_layers\.", r"\1.vertical_apr.", new_key)
        new_key = re.sub(
            r"(casd_encoder\.blocks\.\d+\.parallax_reasoner\.(?:horizontal_apr|vertical_apr)\.\d+)\.pre\.",
            r"\1.pre_kernel.",
            new_key,
        )
        new_key = re.sub(
            r"(casd_encoder\.blocks\.\d+\.parallax_reasoner\.(?:horizontal_apr|vertical_apr)\.\d+)\.seq_block\.",
            r"\1.transformer.",
            new_key,
        )
        new_key = re.sub(
            r"(casd_encoder\.blocks\.\d+\.parallax_reasoner\.(?:horizontal_apr|vertical_apr)\.\d+)\.post\.",
            r"\1.ffn.",
            new_key,
        )
        # DualAxisParallaxReasoner keeps the original attribute name `fuse`.

        # VAC internals.
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+\.vac_calibrator)\.embed\.", r"\1.statistics_deviation_path.", new_key)
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+\.vac_calibrator)\.gate\.", r"\1.gating_path.", new_key)
        new_key = re.sub(r"(casd_encoder\.blocks\.\d+\.vac_calibrator)\.out\.", r"\1.out_proj.", new_key)

        # CASD encoder high-frequency taps and dense fusion.
        new_key = new_key.replace("casd_encoder.selected_high_extractors.", "casd_encoder.high_frequency_taps.")
        new_key = new_key.replace("casd_encoder.selected_high_gates.", "casd_encoder.high_frequency_gates.")
        new_key = new_key.replace("casd_encoder.block_fuse.", "casd_encoder.dense_block_fusion.")
        new_key = new_key.replace("casd_encoder.tail.", "casd_encoder.encoder_tail.")
        new_key = re.sub(r"(casd_encoder\.high_frequency_taps\.\d+)\.hor\.", r"\1.horizontal_detail.", new_key)
        new_key = re.sub(r"(casd_encoder\.high_frequency_taps\.\d+)\.ver\.", r"\1.vertical_detail.", new_key)
        new_key = re.sub(r"(casd_encoder\.high_frequency_taps\.\d+)\.diag\.", r"\1.diagonal_detail.", new_key)
        new_key = re.sub(r"(casd_encoder\.high_frequency_taps\.\d+)\.fuse\.", r"\1.fusion.", new_key)

        # DBDE module.
        new_key = new_key.replace("dbde_module.low.", "dbde_module.low_frequency_branch.")
        new_key = new_key.replace("dbde_module.high.", "dbde_module.hf_distiller.")
        new_key = new_key.replace("dbde_module.mix.", "dbde_module.mixing.")
        new_key = new_key.replace("dbde_module.hf_distiller.hor.", "dbde_module.hf_distiller.horizontal_detail.")
        new_key = new_key.replace("dbde_module.hf_distiller.ver.", "dbde_module.hf_distiller.vertical_detail.")
        new_key = new_key.replace("dbde_module.hf_distiller.diag.", "dbde_module.hf_distiller.diagonal_detail.")
        new_key = new_key.replace("dbde_module.hf_distiller.fuse.", "dbde_module.hf_distiller.fusion.")

        remapped[new_key] = value
    return remapped


# Backward-compatible class aliases for older scripts/checkpoints.
LightFieldSRNet = CASDDENet
CAVBlock = CASDBlock
NewModelBlockTransformer = CASDBlock
SpatialAngleExtractor = AngularSpatialAggregator
DisparityExtractorTransformer = DualAxisParallaxReasoner
EPIAxisTransformerBlock = AxialParallaxReasoner
ViewContextCalibrator = ViewAwareContextCalibrator
LRHighFreqDetailExtractor = HighFrequencyDistiller
LRDualBranchDetailExtractor = DBDEModule
SimpleConcatFusion = HighFrequencyConcatFusion
SimpleUpsampleHead = UpsamplingHead


def build_lfsr_net(
    num_views: int = 9,
    feat_ch: int = 72,
    scale_factor: int = 2,
    an: int = 3,
    encoder_blocks: int = 4,
    epi_layers: int = 2,
    num_heads: int = 4,
    ffn_expansion: int = 2,
) -> CASDDENet:
    """Factory kept for training/testing scripts."""

    return CASDDENet(
        num_views=num_views,
        feat_ch=feat_ch,
        scale_factor=scale_factor,
        angular_resolution=an,
        encoder_blocks=encoder_blocks,
        apr_layers=epi_layers,
        num_heads=num_heads,
        ffn_expansion=ffn_expansion,
    )


if __name__ == "__main__":
    model = build_lfsr_net(num_views=9, feat_ch=16, scale_factor=2, encoder_blocks=1, epi_layers=1, num_heads=1)
    x = torch.randn(1, 9, 3, 8, 8)
    model.eval()
    with torch.no_grad():
        y = model(x)
    print("sr      :", tuple(y["sr"].shape))
    print("sr_y    :", tuple(y["sr_y"].shape))
    print("y_base  :", tuple(y["y_base"].shape))
    print("residual:", tuple(y["y_residual"].shape))
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {params:,}")
