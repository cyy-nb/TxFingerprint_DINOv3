"""Image front ends for transmitter-fingerprint presence detection.

The primary representation is one three-channel image:

* channel 0: fixed-range constellation density;
* channel 1: raw time-domain I;
* channel 2: raw time-domain Q.

``raw_iq`` and ``constellation`` are retained as single-source ablations.
``i_only`` and ``q_only`` provide separate branches for feature-level fusion.
None of the representations normalizes each image independently. The dataset
fixes a common scale per scene/channel, so per-image normalization would remove
the power and DC differences the fingerprint experiment is meant to measure.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _gaussian_kernel(
    size: int = 5, sigma: float = 1.5, device: torch.device | None = None
) -> torch.Tensor:
    coordinates = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    weights = torch.exp(-(coordinates**2) / (2.0 * sigma**2))
    weights = weights / weights.sum()
    return (weights[:, None] * weights[None, :]).view(1, 1, size, size)


def _as_complex(iq: torch.Tensor) -> torch.Tensor:
    if iq.is_complex():
        return iq.to(torch.complex64)
    return torch.complex(iq[..., 0], iq[..., 1])


def raw_iq_grid_images(
    iq: torch.Tensor,
    image_size: int = 448,
    grid: tuple[int, int] = (64, 32),
    scale: float = 1.0,
) -> torch.Tensor:
    """Render I/Q samples as a measured 64 x 32 grid, then resize the canvas.

    One grid cell is exactly one complex sample. Bilinear interpolation changes
    canvas resolution, not the number of measured values.
    """
    z = _as_complex(iq)
    rows, cols = grid
    if z.shape[-1] != rows * cols:
        raise ValueError(
            f"expected {rows * cols} complex samples, got {z.shape[-1]}"
        )
    batch = z.shape[0]
    real = z.real.reshape(batch, rows, cols)
    imag = z.imag.reshape(batch, rows, cols)
    real = 0.5 + 0.5 * torch.tanh(real / scale)
    imag = 0.5 + 0.5 * torch.tanh(imag / scale)
    real = F.interpolate(
        real.unsqueeze(1),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    imag = F.interpolate(
        imag.unsqueeze(1),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    return torch.cat([real, imag, torch.zeros_like(real)], dim=1).clamp(0, 1)


def _single_plane_rgb(
    iq: torch.Tensor,
    image_size: int,
    grid: tuple[int, int],
    scale: float,
    which: str,
) -> torch.Tensor:
    """Render one I/Q plane as a grayscale RGB image.

    Repeating one plane across RGB matches the single-form constellation input:
    it gives the frozen patch embedding three pretrained channel filters to read
    the same scalar field. It does not add independent information.
    """
    real, imag = _raw_iq_grid_planes(iq, image_size, grid, scale)
    plane = real if which == "i" else imag
    return plane.repeat(1, 3, 1, 1).clamp(0, 1)


def i_only_images(
    iq: torch.Tensor,
    image_size: int = 448,
    grid: tuple[int, int] = (64, 32),
    scale: float = 1.0,
) -> torch.Tensor:
    return _single_plane_rgb(iq, image_size, grid, scale, "i")


def q_only_images(
    iq: torch.Tensor,
    image_size: int = 448,
    grid: tuple[int, int] = (64, 32),
    scale: float = 1.0,
) -> torch.Tensor:
    return _single_plane_rgb(iq, image_size, grid, scale, "q")


def _raw_iq_grid_planes(
    iq: torch.Tensor,
    image_size: int,
    grid: tuple[int, int],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return resized raw-I and raw-Q planes without adding a third channel."""
    z = _as_complex(iq)
    rows, cols = grid
    if z.shape[-1] != rows * cols:
        raise ValueError(
            f"expected {rows * cols} complex samples, got {z.shape[-1]}"
        )
    batch = z.shape[0]
    real = z.real.reshape(batch, rows, cols)
    imag = z.imag.reshape(batch, rows, cols)
    real = 0.5 + 0.5 * torch.tanh(real / scale)
    imag = 0.5 + 0.5 * torch.tanh(imag / scale)
    real = F.interpolate(
        real.unsqueeze(1),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    imag = F.interpolate(
        imag.unsqueeze(1),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    return real, imag


def constellation_density_images(
    iq: torch.Tensor,
    image_size: int = 448,
    bins: int = 128,
    range_limit: float = 1.5,
    density_scale: float = 4.0,
) -> torch.Tensor:
    """Render a fixed-range constellation density plane.

    The fixed ``[-range_limit, range_limit]`` range is intentional: per-image
    contrast stretching would hide amplitude and DC differences.
    """
    z = _as_complex(iq)
    batch = z.shape[0]
    scale = bins / (2.0 * range_limit)
    real_bin = ((z.real + range_limit) * scale).long().clamp(0, bins - 1)
    imag_bin = ((z.imag + range_limit) * scale).long().clamp(0, bins - 1)
    flat = (imag_bin * bins + real_bin).reshape(batch, -1)
    histogram = torch.zeros(
        batch, bins * bins, device=z.device, dtype=torch.float32
    )
    histogram.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
    histogram = histogram.view(batch, 1, bins, bins)
    histogram = F.conv2d(
        histogram,
        _gaussian_kernel(device=z.device),
        padding=2,
    )
    density = torch.log1p(histogram) / math.log1p(density_scale)
    density = density.clamp(0, 1)
    density = F.interpolate(
        density,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    return density.repeat(1, 3, 1, 1).clamp(0, 1)


def constellation_iq_images(
    iq: torch.Tensor,
    image_size: int = 448,
    grid: tuple[int, int] = (64, 32),
    bins: int = 128,
    range_limit: float = 1.5,
    density_scale: float = 4.0,
    iq_scale: float = 1.0,
) -> torch.Tensor:
    """Render the primary fused input: density, raw I, and raw Q.

    All three channels use the same absolute scales across samples. The two
    raw planes preserve one measured complex sample per 64 x 32 grid cell;
    bilinear resizing changes display resolution, not the sample count.
    """
    density = constellation_density_images(
        iq,
        image_size=image_size,
        bins=bins,
        range_limit=range_limit,
        density_scale=density_scale,
    )[:, :1]
    real, imag = _raw_iq_grid_planes(iq, image_size, grid, iq_scale)
    return torch.cat([density, real, imag], dim=1).clamp(0, 1)


def make_tx_fp_images(
    iq: torch.Tensor,
    representation: str,
    image_size: int = 448,
) -> torch.Tensor:
    if representation == "constellation_iq":
        return constellation_iq_images(iq, image_size=image_size)
    if representation == "raw_iq":
        return raw_iq_grid_images(iq, image_size=image_size)
    if representation == "i_only":
        return i_only_images(iq, image_size=image_size)
    if representation == "q_only":
        return q_only_images(iq, image_size=image_size)
    if representation == "constellation":
        return constellation_density_images(iq, image_size=image_size)
    raise ValueError(f"unknown representation: {representation}")
