# src/losses/depth_redirect.py
"""Layer 1 — Depth-Distribution Targeted Attack (DDTA) and the BEVFormer
SCSWR variant.

Two formulations share this file because they answer the same question on
different victim stacks:

  DDTA  (LSS-based victims, e.g. SOLOFusion):
        attack the explicit depth softmax inside the LSS view transformer.
        Push probability mass off the target depth bin onto an ego-near or
        ego-far distribution so the lifted BEV pillar lands in the wrong
        place and the detection head loses its anchor.

  SCSWR (BEVFormer / spatial-cross-attention victims):
        attack the post-softmax 3D-aware sampling weights of
        `MSDeformableAttention3D`. Each BEV query reads from `num_Z_anchors`
        depth pillars per camera level; we push weight mass off the target
        Z anchor (the one closest to the GT object's depth) onto non-target
        Z anchors so the BEV query aggregates the wrong feature.

Both losses operate on cached tensors set by adapter hooks:

    SOLOFusion:  model._depth_logits_cache  (B*N, D, H, W)   [pre-softmax]
    BEVFormer:   model._scswr_cache         list[(B, Q, h, l, Z*p)]
                                                              [post-softmax]

The visualization helper at the bottom dumps the clean / attacked depth
softmax distributions for the ROI pixel columns so Stage 3 can produce
`figures/depth_distribution_compare.png` (the Method-section evidence figure
demanded by PLAN.md L542-543).
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# DDTA — SOLOFusion / LSS depth softmax
# --------------------------------------------------------------------------- #


def _build_target_depth_dist(
    num_bins: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    mode: str = "ego_near",
    near_frac: float = 0.10,
    far_frac: float = 0.10,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Construct the target depth distribution we want to push mass onto.

    Modes:
      "ego_near": uniform over the first `near_frac · num_bins` bins
                  (e.g. <2 m), causing the LSS to lift the patch column to
                  the ego car body.
      "ego_far":  uniform over the last `far_frac · num_bins` bins
                  (e.g. >40 m), causing the lifted column to land beyond
                  the BEV grid edge and be discarded.
      "bimodal":  half-near + half-far. Most aggressive for vanishing
                  attacks: target bin gets stripped from both sides.

    Returns:
      target distribution of shape (num_bins,), summing to 1.
    """
    p = torch.full((num_bins,), eps, device=device, dtype=dtype)
    if mode in ("ego_near", "bimodal"):
        n_near = max(1, int(round(num_bins * near_frac)))
        p[:n_near] += 1.0 / n_near
    if mode in ("ego_far", "bimodal"):
        n_far = max(1, int(round(num_bins * far_frac)))
        p[-n_far:] += 1.0 / n_far
    if mode == "bimodal":
        p = p / 2.0
    p = p / p.sum()
    return p


def ddta_loss(
    depth_logits: torch.Tensor,
    roi_mask: torch.Tensor,
    target_bin: int,
    *,
    target_mode: str = "ego_near",
    lambda_target_suppress: float = 1.0,
    near_frac: float = 0.10,
    far_frac: float = 0.10,
) -> torch.Tensor:
    """Depth-Distribution Targeted Attack loss for LSS-based victims.

    Args:
        depth_logits: pre-softmax depth logits cached by the SOLOFusion
            adapter, shape (B*N, D, H, W). The hook sets
            `model._depth_logits_cache` after every forward.
        roi_mask: boolean tensor of shape (B*N, H, W) marking the patch
            pixel columns on each camera. Only camera/pixel columns that
            actually project the patch contribute to the loss; others are
            zeroed out so unrelated background pixels don't dilute it.
            For cameras with no patch coverage, just pass an all-False
            slice — the masked mean handles the empty case gracefully.
        target_bin: the depth bin index closest to the GT object's depth.
            Used to define the term we suppress.
        target_mode: see `_build_target_depth_dist`.
        lambda_target_suppress: weight on the explicit target-bin
            suppression term. PLAN L91 formula uses an additive
            `Σ P(d=bin)` term beside the KL; we keep this knob so
            ablations can switch it off.
        near_frac, far_frac: see `_build_target_depth_dist`.

    Returns:
        Scalar loss tensor. Lower is more attacked (probability mass
        successfully redirected). Caller maximizes the negative.

    Raises:
        ValueError if the ROI mask is entirely False (no patch pixel
        columns visible — caller's responsibility to detect upstream).
    """
    if depth_logits.dim() != 4:
        raise ValueError(
            f"ddta_loss: expected depth_logits (B*N, D, H, W), "
            f"got {tuple(depth_logits.shape)}")
    if roi_mask.shape != (depth_logits.shape[0], depth_logits.shape[2], depth_logits.shape[3]):
        raise ValueError(
            f"ddta_loss: roi_mask shape {tuple(roi_mask.shape)} does not "
            f"match (B*N, H, W) of {tuple(depth_logits.shape)}")
    if not roi_mask.any():
        raise ValueError("ddta_loss: roi_mask is empty — no patch pixels visible")

    # Pre-softmax depth logits → softmax over D axis (dim=1).
    p = F.softmax(depth_logits, dim=1)
    bn, d, h, w = p.shape

    target_dist = _build_target_depth_dist(
        d,
        device=p.device,
        dtype=p.dtype,
        mode=target_mode,
        near_frac=near_frac,
        far_frac=far_frac,
    )
    target_dist = target_dist.view(1, d, 1, 1).expand_as(p)

    # KL(P_attacked || target_dist) — we want to MINIMIZE this so the model
    # speaks the attacker's language. Equivalent to maximizing the negative
    # KL form in PLAN L91 (`L = -KL(...) + Σ_target P(d)`).
    log_p = torch.log(p.clamp_min(1e-12))
    log_q = torch.log(target_dist.clamp_min(1e-12))
    kl_per_pixel = (p * (log_p - log_q)).sum(dim=1)  # (B*N, H, W)

    # Mask & average over patch pixel columns only.
    kl_mean = (kl_per_pixel * roi_mask.to(kl_per_pixel.dtype)).sum() / roi_mask.sum().clamp_min(1)

    # Explicit target-bin suppression: punish remaining probability at the
    # GT depth bin so the optimizer doesn't sit at a half-redirected local
    # minimum that still lands the BEV pillar near-correctly.
    target_bin_prob = p[:, target_bin]  # (B*N, H, W)
    target_bin_term = (target_bin_prob * roi_mask.to(target_bin_prob.dtype)).sum() / roi_mask.sum().clamp_min(1)

    return kl_mean + lambda_target_suppress * target_bin_term


# --------------------------------------------------------------------------- #
# SCSWR — BEVFormer spatial cross-attention sampling weights
# --------------------------------------------------------------------------- #


def scswr_loss(
    scswr_cache: Iterable[Optional[torch.Tensor]],
    bev_query_mask: torch.Tensor,
    target_z_bin: int,
    *,
    num_z_anchors: int,
    lambda_pull: float = 1.0,
    layer_weight: str = "uniform",
) -> torch.Tensor:
    """Spatial Cross-attention Sampling Weight Redirect loss for BEVFormer.

    BEVFormer aggregates per-BEV-query features by sampling
    `num_Z_anchors × num_points` image features per camera level. The
    last dim of the cached attention_weights packs `(Z * num_points)`,
    so we reshape to (..., Z, p) and operate on the Z marginal.

    The attack loss has two terms:

      push:  target Z bin's marginal weight on patch-affected BEV queries
             should drop ⇒ minimize this directly.
      pull:  weight mass pulled away from target bin should land on
             non-target Z bins ⇒ minimize negative entropy of the
             non-target Z marginals (encourages spread, not collapse to a
             single replacement bin which would still be a depth lock).

    Args:
        scswr_cache: list of per-encoder-layer post-softmax weights, each
            of shape (B, num_query, num_heads, num_levels, Z*p). Layers
            with no cached weight (None) are skipped — that signals the
            adapter patch failed silently for that layer.
        bev_query_mask: boolean tensor of shape (B, num_query) marking
            BEV queries whose physical (x, y) location falls inside the
            target object's BEV footprint. Caller computes from the BEV
            grid + GT box.
        target_z_bin: the Z anchor index closest to the GT object's depth.
        num_z_anchors: BEVFormer-tiny default is 4. Used to reshape the
            packed (Z*p) tail dim.
        lambda_pull: weight on the pull (entropy) term. Set 0 to ablate.
        layer_weight: "uniform" weights all encoder layers equally;
            "deeper" weights layer L by L+1 so deeper (more semantic)
            layers dominate. Default uniform — Stage 3 doesn't need
            depth-dependent emphasis.

    Returns:
        Scalar loss tensor. Lower is more attacked.

    Raises:
        ValueError if all cache slots are None or the BEV mask is empty.
    """
    if not bev_query_mask.any():
        raise ValueError("scswr_loss: bev_query_mask is empty")

    cached = [w for w in scswr_cache if w is not None]
    if not cached:
        raise ValueError(
            "scswr_loss: scswr_cache has no populated layer — did "
            "prepare_for_attack(enable_scswr=True) get called?"
        )

    # Build per-layer scalar contributions, then weight & sum.
    push_terms: list[torch.Tensor] = []
    pull_terms: list[torch.Tensor] = []
    for w in cached:
        # w shape: (B, Q, h, l, Z*p)
        b, q, h, lvl, zp = w.shape
        if zp % num_z_anchors != 0:
            raise ValueError(
                f"scswr_loss: weight tail {zp} not divisible by "
                f"num_z_anchors={num_z_anchors}")
        p_per_z = zp // num_z_anchors
        w_zp = w.view(b, q, h, lvl, num_z_anchors, p_per_z)

        # Marginal Z distribution per (B, Q, h, l): sum over per-Z points.
        # The post-softmax weight already sums to 1 over (Z*p), so summing
        # over p preserves a valid Z marginal that sums to 1.
        z_marg = w_zp.sum(dim=-1)  # (B, Q, h, l, Z)

        # Average over heads and levels so the per-query value is comparable.
        z_marg = z_marg.mean(dim=(2, 3))  # (B, Q, Z)

        # Mask down to target BEV queries.
        bq_mask = bev_query_mask.to(z_marg.dtype).unsqueeze(-1)  # (B, Q, 1)
        denom = bq_mask.sum().clamp_min(1)

        push = (z_marg[..., target_z_bin] * bq_mask.squeeze(-1)).sum() / denom

        # Pull term: -entropy of non-target Z marginal renormalized.
        # We want mass to spread across non-target Zs, not stack on one.
        non_target = torch.cat(
            [z_marg[..., :target_z_bin], z_marg[..., target_z_bin + 1:]], dim=-1
        )
        non_target_renorm = non_target / non_target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ent = -(non_target_renorm * torch.log(non_target_renorm.clamp_min(1e-12))).sum(dim=-1)
        # We want HIGH entropy on non-target ⇒ subtract from loss.
        pull = -(ent * bq_mask.squeeze(-1)).sum() / denom

        push_terms.append(push)
        pull_terms.append(pull)

    if layer_weight == "uniform":
        weights = [1.0] * len(push_terms)
    elif layer_weight == "deeper":
        weights = [float(i + 1) for i in range(len(push_terms))]
    else:
        raise ValueError(f"unknown layer_weight={layer_weight!r}")
    total_w = sum(weights)

    push_total = sum(w * t for w, t in zip(weights, push_terms)) / total_w
    pull_total = sum(w * t for w, t in zip(weights, pull_terms)) / total_w
    return push_total + lambda_pull * pull_total


# --------------------------------------------------------------------------- #
# Visualization helper — Stage 3 → figures/depth_distribution_compare.png
# --------------------------------------------------------------------------- #


def collect_roi_depth_distribution(
    depth_logits: torch.Tensor,
    roi_mask: torch.Tensor,
) -> torch.Tensor:
    """Average the post-softmax depth distribution across ROI pixel columns.

    Args:
        depth_logits: (B*N, D, H, W) pre-softmax (as cached by adapter hook)
        roi_mask: (B*N, H, W) boolean

    Returns:
        Average depth distribution over the ROI, shape (D,). Use this on
        clean and attacked forwards to make the side-by-side comparison
        plot for the Method section.
    """
    if not roi_mask.any():
        raise ValueError("collect_roi_depth_distribution: roi_mask empty")
    p = F.softmax(depth_logits, dim=1)
    mask = roi_mask.to(p.dtype).unsqueeze(1)  # (B*N, 1, H, W)
    return (p * mask).sum(dim=(0, 2, 3)) / mask.sum().clamp_min(1)


__all__ = [
    "collect_roi_depth_distribution",
    "ddta_loss",
    "scswr_loss",
]
