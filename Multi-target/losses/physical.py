"""
Physical-plausibility regularisers for the stage-9 printability stage.

These terms keep the optimised perturbation within a physically realisable
budget so that the resulting adversarial patch is defensible as a
"printability-constrained simulation" (PLAN L158):

* :func:`linf_budget` — penalises the maximum-magnitude pixel update of an
  image patch beyond a configured ε.
* :func:`tv_smoothness` — total-variation smoothness for the patch, removing
  high-frequency speckle that wouldn't survive printing or sensing.
* :func:`nps_loss` — Non-Printability Score (Sharif et al. CCS 2016) penalising
  pixels far from the 30-colour printable palette. Pushes the optimiser toward
  the standard ink colour gamut.
* :func:`mask_area_budget` — penalises mask coverage exceeding a fraction
  of the image. Encourages compact patches.
* :func:`offset_budget` — caps the L2 magnitude of LiDAR xyz offsets (legacy).
"""

from __future__ import annotations

import torch


# Standard 30-colour printable palette (Sharif et al. 2016, ACCESSORIZE attack)
# Values are sRGB-normalised to [0, 1] (matches mmcv's float tensor convention
# after to_tensor). Caller must pass NPS its patch in the same normalisation;
# our pipeline keeps patches on the unnormalised image tensor scale (~ [-2, 2]
# in BEVFormer / SOLOFusion because of img_norm_cfg). To make NPS scale-aware,
# we offer `palette_in_image_units` to rescale into the same range as patch.
PRINTABLE_PALETTE_SRGB = [
    (0.250, 0.078, 0.063), (0.518, 0.075, 0.118), (0.420, 0.165, 0.184),
    (0.625, 0.220, 0.255), (0.929, 0.114, 0.169), (0.973, 0.275, 0.310),
    (0.937, 0.388, 0.388), (0.973, 0.486, 0.435), (0.973, 0.553, 0.494),
    (0.973, 0.659, 0.561), (0.973, 0.792, 0.612), (0.973, 0.851, 0.671),
    (0.945, 0.808, 0.451), (0.953, 0.745, 0.231), (0.875, 0.580, 0.165),
    (0.486, 0.357, 0.137), (0.176, 0.310, 0.157), (0.298, 0.518, 0.149),
    (0.498, 0.737, 0.220), (0.604, 0.847, 0.318), (0.353, 0.612, 0.671),
    (0.149, 0.376, 0.620), (0.180, 0.220, 0.498), (0.341, 0.180, 0.518),
    (0.518, 0.318, 0.620), (0.620, 0.318, 0.500), (0.973, 0.973, 0.973),
    (0.612, 0.612, 0.612), (0.314, 0.314, 0.314), (0.020, 0.020, 0.020),
]


def linf_budget(patch: torch.Tensor, *, epsilon: float) -> torch.Tensor:
    """Hinge penalty on the L∞ norm of ``patch``."""
    return torch.relu(patch.abs().max() - epsilon)


def tv_smoothness(patch: torch.Tensor) -> torch.Tensor:
    """
    Anisotropic total variation of an image patch.

    Accepts CHW or BCHW tensors. The result is normalised by the number of
    pixel pairs so different patch sizes stay comparable.
    """
    if patch.dim() == 3:
        patch = patch.unsqueeze(0)
    if patch.dim() != 4:
        raise ValueError("patch must be CHW or BCHW")
    diff_h = (patch[:, :, 1:, :] - patch[:, :, :-1, :]).abs().mean()
    diff_w = (patch[:, :, :, 1:] - patch[:, :, :, :-1]).abs().mean()
    return diff_h + diff_w


def nps_loss(
    patch: torch.Tensor,
    *,
    palette: torch.Tensor | None = None,
) -> torch.Tensor:
    """Non-Printability Score (Sharif et al. CCS 2016).

    For each pixel in ``patch``, computes the minimum L2 distance to any colour
    in ``palette``. The mean over all pixels is the loss. Pushes the optimiser
    toward producing patches that fall close to a printable colour gamut.

    Args:
        patch: (C, H, W) or (B, C, H, W) — patch tensor in the same scale as
            the palette. **You are responsible for matching scales.** If the
            patch lives in image-norm space (typical mmcv pipeline output),
            re-scale the palette via `palette_in_image_units` first.
        palette: (K, 3) tensor of printable colours. Default = `PRINTABLE_PALETTE_SRGB`
            on the same device/dtype as `patch`, in sRGB [0, 1].

    Returns:
        0-d tensor, the mean min-distance-to-palette across all pixels.

    Raises:
        ValueError: patch has wrong rank or channel count.
    """
    if patch.dim() == 3:
        patch = patch.unsqueeze(0)
    if patch.dim() != 4:
        raise ValueError(f"patch must be CHW or BCHW, got dim={patch.dim()}")
    if patch.shape[1] != 3:
        raise ValueError(f"patch must have 3 channels (RGB), got {patch.shape[1]}")

    if palette is None:
        palette = patch.new_tensor(PRINTABLE_PALETTE_SRGB)
    if palette.dim() != 2 or palette.shape[-1] != 3:
        raise ValueError(f"palette must be (K, 3), got {palette.shape}")

    # patch: (B, 3, H, W) → (B, H, W, 3)
    p = patch.permute(0, 2, 3, 1).contiguous()
    # palette: (K, 3) → (1, 1, 1, K, 3) for broadcasting
    pal = palette.view(1, 1, 1, palette.shape[0], 3)
    # diff: (B, H, W, K, 3); squared euclid: (B, H, W, K); min over K: (B, H, W)
    diff = p.unsqueeze(-2) - pal
    sq = diff.pow(2).sum(dim=-1)
    min_sq = sq.min(dim=-1).values  # (B, H, W)
    # take sqrt for L2 distance, mean over all pixels
    return min_sq.clamp_min(0.0).sqrt().mean()


def palette_in_image_units(
    palette_srgb: torch.Tensor,
    *,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    pixel_max: float = 255.0,
) -> torch.Tensor:
    """Re-scale an sRGB-[0,1] palette into mmcv's normalised-image tensor units.

    Image pipelines in mmdet3d / BEVFormer / SOLOFusion typically apply
    `(pixel_value - mean) / std` where pixel_value is in [0, 255]. The patch
    tensor inside the forward graph is therefore in this normalised space,
    not [0, 1] sRGB. To compute NPS on the same tensor, the palette must be
    pushed through the same transform:

        rgb_pixel_255 = rgb_srgb * 255
        rgb_norm = (rgb_pixel_255 - mean) / std

    Args:
        palette_srgb: (K, 3) tensor in sRGB [0, 1].
        mean: per-channel mean used in img_norm_cfg, in [0, 255] units.
        std: per-channel std used in img_norm_cfg, in [0, 255] units.
        pixel_max: 255 for standard pipelines.

    Returns:
        (K, 3) palette in the same units as the patch tensor.
    """
    mean_t = palette_srgb.new_tensor(mean).view(1, 3)
    std_t = palette_srgb.new_tensor(std).view(1, 3)
    return (palette_srgb * pixel_max - mean_t) / std_t


def mask_area_budget(mask: torch.Tensor, *, max_fraction: float) -> torch.Tensor:
    """Hinge penalty on mask coverage exceeding ``max_fraction`` of pixels."""
    fraction = mask.float().mean()
    return torch.relu(fraction - max_fraction)


def offset_budget(delta: torch.Tensor, *, max_norm: float) -> torch.Tensor:
    """Hinge penalty on the L2 norm of a 3-vector LiDAR offset."""
    return torch.relu(delta.norm() - max_norm)
