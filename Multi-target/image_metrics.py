"""Offline color and smoothness measurements on already saved RGB images."""
import numpy as np


def image_scores(image, palette):
    """Return mean nearest-color distance and anisotropic TV in the input units.

    Supply one H x W x 3 image and a K x 3 color table in the same units.
    The result is a pair of scalar diagnostics. No training framework is needed.
    """
    rgb = np.asarray(image, dtype=np.float64)
    colors = np.asarray(palette, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
        raise ValueError("Expected an RGB image of at least 2 x 2 pixels")
    if colors.ndim != 2 or colors.shape[1] != 3 or not len(colors):
        raise ValueError("Expected a nonempty RGB palette")
    if not np.isfinite(rgb).all() or not np.isfinite(colors).all():
        raise ValueError("Images and palettes must be finite")
    nearest = np.full(rgb.shape[:2], np.inf)
    for color in colors:
        np.minimum(nearest, np.linalg.norm(rgb - color, axis=2), out=nearest)
    tv = sum(np.abs(np.diff(rgb, axis=k)).mean() for k in (0, 1))
    return {"NPS": float(nearest.mean()), "TV": float(tv)}
