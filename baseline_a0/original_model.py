"""Portable multiband underwater image enhancer.

Input: NCHW RGB float tensor in [0, 1], with both dimensions divisible by 4
and at least 8. The archived training and evaluation use 256 x 256.
Clamp the output to [0, 1] for display.
"""

import torch
from torch import nn
from torch.nn import functional as F

INPUT_SIDE = 256
TILE = 4
WIDTH = 64
STRIDES = (2, 4, 8)
MAX_GAIN = 0.75


def resize(features, size):
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


class ConvBlock(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.depth = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.mix = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x):
        return x + self.mix(F.silu(self.norm(self.depth(x))))


class _PhaseBackbone(nn.Module):
    """Packed-grid backbone with the original seeded initialization."""

    def __init__(self):
        super().__init__()
        phases = 3 * TILE ** 2
        self.stem = nn.Conv2d(phases + 3, WIDTH, 3, padding=1)
        self.local = nn.Sequential(ConvBlock(WIDTH), ConvBlock(WIDTH, 2), ConvBlock(WIDTH))
        self.down = nn.Conv2d(WIDTH, WIDTH, 3, stride=2, padding=1)
        self.context = nn.Sequential(ConvBlock(WIDTH), ConvBlock(WIDTH, 2), ConvBlock(WIDTH, 4), ConvBlock(WIDTH))
        self.summary = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(WIDTH, WIDTH, 1), nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(2 * WIDTH, WIDTH, 1), nn.SiLU(), nn.Conv2d(WIDTH, phases + 3, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, image):
        color, detail = self.corrections(image)
        return image + color + detail


class MultibandEnhancer(_PhaseBackbone):
    """Use one color field and three image-conditioned cross-channel detail matrices."""

    def __init__(self):
        super().__init__()
        # The original phase head is initialized first to preserve the RNG sequence.
        head = self.head[-1]
        self.head[-1] = nn.Conv2d(head.in_channels, 3 + 9 * len(STRIDES), 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def corrections(self, image):
        packed = F.pixel_unshuffle(image, TILE)
        tile_mean = packed.unflatten(1, (3, TILE ** 2)).mean(dim=2)
        scene = tile_mean.mean(dim=(-2, -1), keepdim=True).expand_as(tile_mean)
        local = self.local(self.stem(torch.cat((2 * packed - 1, 2 * scene - 1), dim=1)))
        context = self.context(self.down(local))
        context = context + self.summary(context)
        coarse = self.head(torch.cat((local, resize(context, local.shape[-2:])), dim=1)).float()
        size = image.shape[-2:]
        color = resize(coarse[:, :3], size)
        detail = torch.zeros_like(image)
        fine = image
        for stride, weights in zip(STRIDES, coarse[:, 3:].split(9, dim=1)):
            blur = resize(F.avg_pool2d(image, stride), size)
            band = fine - blur
            matrix = (MAX_GAIN * resize(weights, size).tanh()).unflatten(1, (3, 3))
            detail = detail + (matrix * band[:, None]).sum(dim=2)
            fine = blur
        return color, detail
