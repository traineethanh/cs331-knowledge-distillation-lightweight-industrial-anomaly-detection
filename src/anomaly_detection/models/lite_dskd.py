"""Lightweight Dual-Student Knowledge Distillation (Lite-DSKD) Architecture.

Method B (Student 2):
- B1: Factorized Multi-Scale Deep Feature Embedding (Lite-DFE: DS-MSA + BDRF)
- B2: Width-Asymmetric Dual-Student Architecture (Slim-DSKD with width_mult alpha)
- B3: Unified Lite-DSKD (Lite-DFE + Slim-DSKD + 1x1 Channel-Aligned Projection Heads)

Reference Proposal: docs/research/method_b_proposal.md
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import BasicBlock

from src.anomaly_detection.models.dskd import (
    DecoderBasicBlock,
    DenseDeepFeatureEmbedding,
    ResNet18FeatureExtractor,
    l2_normalize_features,
)


def _scaled_channels(base_channels: Sequence[int], width_mult: float) -> Tuple[int, ...]:
    """Scales channel counts by width_mult, clamping to at least 1."""
    if width_mult <= 0.0 or width_mult > 1.0:
        raise ValueError(f"width_mult must be in (0, 1], got {width_mult}")
    return tuple(max(1, int(round(c * width_mult))) for c in base_channels)


class ChannelProjectionHead(nn.Module):
    """Lightweight 1x1 pointwise linear projection + BatchNorm to align student channels to teacher."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SlimResNet18Encoder(nn.Module):
    """Width-asymmetric truncated 3-stage ResNet-18 Student Encoder S_e^(alpha)."""

    def __init__(self, width_mult: float = 0.5) -> None:
        super().__init__()
        self.width_mult = float(width_mult)
        c1, c2, c3 = _scaled_channels((64, 128, 256), self.width_mult)
        self.out_channels = (c1, c2, c3)
        self._inplanes = c1

        self.conv1 = nn.Conv2d(3, c1, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(c1, blocks=2, stride=1)
        self.layer2 = self._make_layer(c2, blocks=2, stride=2)
        self.layer3 = self._make_layer(c3, blocks=2, stride=2)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self._inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self._inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

        layers = [BasicBlock(self._inplanes, planes, stride=stride, downsample=downsample)]
        self._inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self._inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        g1 = self.layer1(x)
        g2 = self.layer2(g1)
        g3 = self.layer3(g2)
        return [g1, g2, g3]


class _DWConvBNReLU(nn.Sequential):
    """Depthwise 3x3 convolution + BatchNorm + ReLU."""

    def __init__(self, channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )


class _PWConvBNReLU(nn.Sequential):
    """Pointwise 1x1 convolution + BatchNorm + ReLU."""

    def __init__(self, in_channels: int, out_channels: int, relu: bool = True) -> None:
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class LiteDFE(nn.Module):
    """Factorized Multi-Scale Deep Feature Embedding (Lite-DFE: DS-MSA + BDRF).

    Replaces dense 3x3 multi-scale downsampling and wide residual fusion with
    depthwise-separable multi-scale alignment (DS-MSA) and bottlenecked
    depthwise residual fusion (BDRF).
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (32, 64, 128),
        width_mult: float = 0.5,
        branch_channels: Optional[int] = None,
        bottleneck_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        c1, c2, c3 = in_channels
        d_b = branch_channels if branch_channels is not None else max(1, int(round(64 * width_mult)))
        d_mid = max(1, int(round(bottleneck_ratio * c3)))
        self.branch_channels = d_b
        self.bottleneck_channels = d_mid

        # DS-MSA: align F1 (64x64), F2 (32x32), F3 (16x16) to (16x16, d_b)
        self.branch1 = nn.Sequential(
            _DWConvBNReLU(c1, stride=2),
            _DWConvBNReLU(c1, stride=2),
            _PWConvBNReLU(c1, d_b, relu=True),
        )
        self.branch2 = nn.Sequential(
            _DWConvBNReLU(c2, stride=2),
            _PWConvBNReLU(c2, d_b, relu=True),
        )
        self.branch3 = _PWConvBNReLU(c3, d_b, relu=True)

        # BDRF: Bottlenecked Depthwise Residual Fusion (3*d_b -> d_mid -> c3)
        cat_channels = 3 * d_b
        self.bdrf_main = nn.Sequential(
            _PWConvBNReLU(cat_channels, d_mid, relu=True),
            _DWConvBNReLU(d_mid, stride=1),
            _PWConvBNReLU(d_mid, c3, relu=False),
        )
        self.bdrf_shortcut = _PWConvBNReLU(cat_channels, c3, relu=False)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        g1, g2, g3 = features
        u1 = self.branch1(g1)
        u2 = self.branch2(g2)
        u3 = self.branch3(g3)

        u_cat = torch.cat([u1, u2, u3], dim=1)
        out = self.bdrf_main(u_cat) + self.bdrf_shortcut(u_cat)
        return F.relu(out, inplace=True)


class SlimReversedResNet18Decoder(nn.Module):
    """Width-asymmetric Reversed ResNet-18 Decoder S_d^(alpha)."""

    def __init__(self, width_mult: float = 0.5, upsample_mode: str = "bilinear") -> None:
        super().__init__()
        self.width_mult = float(width_mult)
        self.upsample_mode = upsample_mode
        c1, c2, c3 = _scaled_channels((64, 128, 256), self.width_mult)
        self.out_channels = (c1, c2, c3)

        # rev_layer3: c3 -> c3 (16x16)
        self.block3_1 = DecoderBasicBlock(c3, c3)
        self.block3_2 = DecoderBasicBlock(c3, c3)

        # rev_layer2: upsample 16x16 -> 32x32, c3 -> c2
        self.upsample2 = nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=False)
        self.block2_1 = DecoderBasicBlock(c3, c2)
        self.block2_2 = DecoderBasicBlock(c2, c2)

        # rev_layer1: upsample 32x32 -> 64x64, c2 -> c1
        self.upsample1 = nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=False)
        self.block1_1 = DecoderBasicBlock(c2, c1)
        self.block1_2 = DecoderBasicBlock(c1, c1)

    def forward(self, f_emb: torch.Tensor) -> List[torch.Tensor]:
        d3 = self.block3_2(self.block3_1(f_emb))
        d2 = self.block2_2(self.block2_1(self.upsample2(d3)))
        d1 = self.block1_2(self.block1_1(self.upsample1(d2)))
        return [d1, d2, d3]


class LiteDSKDModel(nn.Module):
    """Complete Lightweight Dual-Student Knowledge Distillation (Lite-DSKD) Network.

    Supports ablation variants:
    - B1 (Lite-DFE only): width_mult=1.0, dfe_type="lite"
    - B2 (Slim-DSKD only): width_mult<1.0, dfe_type="dense" (uses projected features)
    - B3 (Full Lite-DSKD): width_mult<1.0 (e.g. 0.50 or 0.75), dfe_type="lite"

    Exposes the exact same forward/param-group interface as DSKDModel so it is
    100% plug-and-play with both DSKDTrainer (Method B) and FCDSKDTrainer (C1).
    """

    TEACHER_CHANNELS: Tuple[int, int, int] = (64, 128, 256)

    def __init__(
        self,
        pretrained_teacher: bool = True,
        width_mult: float = 0.5,
        dfe_type: str = "lite",
        bottleneck_ratio: float = 0.5,
        branch_channels: Optional[int] = None,
        has_f3_conv: bool = True,
        dfe_input_type: str = "raw",
        detach_dfe_input: bool = True,
        upsample_mode: str = "bilinear",
    ) -> None:
        super().__init__()
        if dfe_type not in ("lite", "dense"):
            raise ValueError(f"dfe_type must be 'lite' or 'dense', got {dfe_type}")

        self.width_mult = float(width_mult)
        self.dfe_type = dfe_type
        self.dfe_input_type = dfe_input_type
        self.detach_dfe_input = detach_dfe_input

        self.teacher = ResNet18FeatureExtractor(pretrained=pretrained_teacher, frozen=True)
        self.student_encoder = SlimResNet18Encoder(width_mult=self.width_mult)
        self.student_decoder = SlimReversedResNet18Decoder(
            width_mult=self.width_mult,
            upsample_mode=upsample_mode,
        )

        s_channels = self.student_encoder.out_channels
        if s_channels != self.TEACHER_CHANNELS:
            self.proj_e = nn.ModuleList(
                [ChannelProjectionHead(sc, tc) for sc, tc in zip(s_channels, self.TEACHER_CHANNELS)]
            )
            self.proj_d = nn.ModuleList(
                [ChannelProjectionHead(sc, tc) for sc, tc in zip(s_channels, self.TEACHER_CHANNELS)]
            )
        else:
            self.proj_e = nn.ModuleList([nn.Identity() for _ in self.TEACHER_CHANNELS])
            self.proj_d = nn.ModuleList([nn.Identity() for _ in self.TEACHER_CHANNELS])

        if dfe_type == "lite":
            self.dfe: nn.Module = LiteDFE(
                in_channels=s_channels,
                width_mult=self.width_mult,
                branch_channels=branch_channels,
                bottleneck_ratio=bottleneck_ratio,
            )
            self.dfe_out_adapter: nn.Module = nn.Identity()
        else:
            # Dense DFE operates on teacher-width (projected) features for B2 ablation
            self.dfe = DenseDeepFeatureEmbedding(has_f3_conv=has_f3_conv)
            if s_channels[2] != self.TEACHER_CHANNELS[2]:
                self.dfe_out_adapter = _PWConvBNReLU(
                    self.TEACHER_CHANNELS[2], s_channels[2], relu=True
                )
            else:
                self.dfe_out_adapter = nn.Identity()

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Forward pass returning (f_t, f_e, f_d) with teacher-aligned channels (64, 128, 256)."""
        with torch.no_grad():
            f_t = self.teacher(x)

        g_e = self.student_encoder(x)
        f_e = [proj(g) for proj, g in zip(self.proj_e, g_e)]

        dfe_feats = f_e if self.dfe_type == "dense" else g_e
        if self.dfe_input_type == "norm":
            dfe_feats = [l2_normalize_features(f) for f in dfe_feats]
        if self.detach_dfe_input:
            dfe_feats = [f.detach() for f in dfe_feats]

        f_emb = self.dfe_out_adapter(self.dfe(dfe_feats))
        g_d = self.student_decoder(f_emb)
        f_d = [proj(g) for proj, g in zip(self.proj_d, g_d)]

        return f_t, f_e, f_d

    def get_encoder_params(self) -> List[nn.Parameter]:
        """Returns parameters belonging to Student Encoder system (S_e + proj_e)."""
        params = [p for p in self.student_encoder.parameters() if p.requires_grad]
        params.extend(p for p in self.proj_e.parameters() if p.requires_grad)
        return params

    def get_decoder_system_params(self) -> List[nn.Parameter]:
        """Returns parameters belonging to DFE + Student Decoder system (DFE + S_d + proj_d)."""
        params = [p for p in self.dfe.parameters() if p.requires_grad]
        params.extend(p for p in self.dfe_out_adapter.parameters() if p.requires_grad)
        params.extend(p for p in self.student_decoder.parameters() if p.requires_grad)
        params.extend(p for p in self.proj_d.parameters() if p.requires_grad)
        return params

    def active_inference_parameters(self, use_encoder_branch: bool = False) -> int:
        """Counts active parameters at inference time.

        In standalone Method B (Algorithm 2), proj_e is not needed at inference time.
        In C1 (Method A + B), both proj_e and proj_d are active.
        """
        total = sum(p.numel() for p in self.parameters())
        if not use_encoder_branch:
            proj_e_params = sum(p.numel() for p in self.proj_e.parameters())
            total -= proj_e_params
        return total
