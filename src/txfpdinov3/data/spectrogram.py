"""Backbone input conversion for the transmitter-fingerprint experiment."""

from __future__ import annotations

import torch

from txfpdinov3.constants import IMAGENET_MEAN, IMAGENET_STD


def to_backbone_input(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std
