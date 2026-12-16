# src/attack/scswr_mask.py
"""Localised SCSWR query mask (P1.3).

BEVFormer's SpatialCrossAttention rebatches BEV queries into a
``(bs*num_cams, max_len, ...)`` tensor: for camera ``i`` the rebatched row
``k`` corresponds to BEV query ``indexes[i][k]`` (the k-th BEV query visible in
camera i; ``indexes[i]`` is the nonzero set of ``bev_mask[i]``). The cached
SCSWR attention weights live in this rebatched space.

Previously the SCSWR loss was applied with an all-ones mask, i.e. to *every*
rebatched query (the whole scene). These helpers instead build a mask that is
True only for rebatched rows whose underlying BEV query falls inside the
target object's BEV footprint, so the depth-redirect loss is localised to the
attacked car(s) — the intended SCSWR semantics.

The functions are model-free (they take the target world coordinates and the
captured ``indexes``), so the BEV-grid geometry is unit-testable on CPU.
"""
from __future__ import annotations

from typing import List, Sequence

import torch


def target_bev_queries(
    centers_xy: Sequence[Sequence[float]],
    *,
    bev_h: int,
    bev_w: int,
    pc_range: Sequence[float],
    radius_cells: int = 2,
) -> set:
    """Flattened BEV query indices inside the footprint of each target centre.

    The BEV query grid is row-major (`flat = row * bev_w + col`), with `col`
    increasing along world x and `row` along world y over the planar extent
    `[pc_range[0], pc_range[3]] x [pc_range[1], pc_range[4]]`. A square of
    half-width `radius_cells` around each target cell is included so the
    car footprint (≈2 cells at the BEVFormer-tiny 50x50 / 102.4 m grid) is
    covered.
    """
    x0, y0, _, x1, y1 = pc_range[0], pc_range[1], pc_range[3], pc_range[4], None
    x1 = pc_range[3]
    y1 = pc_range[4]
    out: set = set()
    for cx, cy in centers_xy:
        col = int(round((cx - x0) / (x1 - x0) * bev_w))
        row = int(round((cy - y0) / (y1 - y0) * bev_h))
        for dr in range(-radius_cells, radius_cells + 1):
            for dc in range(-radius_cells, radius_cells + 1):
                r, c = row + dr, col + dc
                if 0 <= r < bev_h and 0 <= c < bev_w:
                    out.add(r * bev_w + c)
    return out


def rebatch_mask_from_indexes(
    indexes: List[torch.Tensor],
    max_len: int,
    target_queries: set,
    device,
) -> torch.Tensor:
    """Build the ``(num_cams, max_len)`` SCSWR mask from per-camera ``indexes``.

    ``indexes[i]`` is a 1-D tensor of BEV query indices visible in camera i
    (length ≤ max_len). Row ``(i, k)`` is True iff ``indexes[i][k]`` is a
    target query. Padding positions ``k >= len(indexes[i])`` stay False.
    """
    num_cams = len(indexes)
    mask = torch.zeros(num_cams, max_len, dtype=torch.bool, device=device)
    tq = target_queries
    for i, idx in enumerate(indexes):
        idx_list = idx.tolist() if torch.is_tensor(idx) else list(idx)
        for k, q in enumerate(idx_list):
            if k >= max_len:
                break
            if int(q) in tq:
                mask[i, k] = True
    return mask
