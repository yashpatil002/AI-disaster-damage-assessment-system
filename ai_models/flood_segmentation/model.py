"""U-Net segmentation network for floodwater mapping.

A compact residual U-Net implemented directly in PyTorch so that training and
inference stay CPU friendly (the project is designed to run without a GPU).
The encoder is fed by a small ResNet-style stem; the decoder produces a single
logit map that is thresholded to obtain the binary flood mask.

Two output modes are supported:
  * ``binary``  - 1 logit  : water / no-water segmentation
  * ``multiclass`` - 4 logits : background, water, flooded-building/road, other
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class ResEncoder(nn.Module):
    """Small ResNet-ish encoder returning 4 feature maps."""

    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, stride=2, padding=1, bias=False),   # /2
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )
        self.b1 = ConvBlock(base, base)
        self.pool1 = nn.MaxPool2d(2)                                     # /4
        self.b2 = ConvBlock(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)                                     # /8
        self.b3 = ConvBlock(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)                                     # /16
        self.b4 = ConvBlock(base * 4, base * 8)

    def forward(self, x):
        f1 = self.b1(self.stem(x))       # /2   base
        f2 = self.b2(self.pool1(f1))     # /4   base*2
        f3 = self.b3(self.pool2(f2))     # /8   base*4
        f4 = self.b4(self.pool3(f3))     # /16  base*8
        return f1, f2, f3, f4


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch, dropout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class FloodUNet(nn.Module):
    """U-Net for floodwater segmentation.

    Parameters
    ----------
    num_classes:
        1 for binary flood segmentation, >1 for multi-class segmentation.
    base:
        Width of the first encoder level (32 is a good CPU/accuracy trade-off).
    """

    def __init__(self, num_classes: int = 1, base: int = 32, in_channels: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.encoder = ResEncoder(in_ch=in_channels, base=base)
        b = base
        self.up3 = DecoderBlock(b * 8, b * 4, b * 4, dropout)
        self.up2 = DecoderBlock(b * 4, b * 2, b * 2, dropout)
        self.up1 = DecoderBlock(b * 2, b, b, dropout)
        self.up0 = DecoderBlock(b, b, b, dropout)
        self.head = nn.Conv2d(b, num_classes, 1)

    def forward(self, x):
        f1, f2, f3, f4 = self.encoder(x)
        d3 = self.up3(f4, f3)
        d2 = self.up2(d3, f2)
        d1 = self.up1(d2, f1)
        d0 = self.up0(d1, f1)
        out = self.head(d0)
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(num_classes: int = 1, base: int = 32) -> FloodUNet:
    return FloodUNet(num_classes=num_classes, base=base)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
