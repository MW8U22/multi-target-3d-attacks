# src/attack/target_set.py
"""Multi-target selection and loss for the per-frame car-set attack.

The single-target attack (``diagnostic_gate.pick_target_detection_bevformer``)
suppresses one car query per sample. On dense scenes this is bounded by the
1/N AP ceiling (erasing 1 of N cars can move mean AP by at most ~1/N), which
is exactly why HSC-Patch and the pixel-PGD baseline are statistically tied on
aggregate AP in Section 4 of the paper.

This module generalises the selection to the *full confident car set* in a
sample and provides the corresponding multi-target loss, so a single patch can
be optimised to vanish every committed car detection simultaneously and break
the 1/N ceiling on dense scenes.

The functions here are deliberately model-free (they take already-extracted
score/centre tensors) so they can be unit-tested on synthetic data without a
GPU or a built BEVFormer. The model-facing driver that feeds real
decoder outputs into them lives in ``scripts/14_multitarget_attack.py``.
"""
from __future__ import annotations

from typing import Dict, List

import torch


def select_target_set_core(
    car_scores: torch.Tensor,      # (Q,)  sigmoid car-class score per query
    pred_xy: torch.Tensor,         # (Q, 2) predicted box centre, metric (m)
    gt_xy: torch.Tensor,           # (M, 2) car-GT centres, metric (m)
    *,
    score_thresh: float = 0.3,
    match_radius_m: float = 2.0,
    dist_min: float = 5.0,
    dist_max: float = 30.0,
) -> List[Dict]:
    """Return the per-GT confident car detections to suppress.

    Mirrors the single-target picker's matching rules
    (score >= ``score_thresh``, matched to a car GT within ``match_radius_m``,
    ego distance in ``[dist_min, dist_max]``) but keeps **every** matched GT
    rather than only the global best. To avoid attacking the same physical car
    through two queries, at most one query is kept per matched GT — the
    highest-scoring one.

    Returns a list (sorted by descending score) of
    ``{query_idx, gt_idx, score, match_dist}`` dicts; empty if nothing matches.
    """
    if car_scores.numel() == 0 or gt_xy.numel() == 0:
        return []

    ego_dist = torch.linalg.norm(pred_xy, dim=1)
    cand = (
        (car_scores >= score_thresh)
        & (ego_dist >= dist_min)
        & (ego_dist <= dist_max)
    )
    if not bool(cand.any()):
        return []

    # best query per matched GT: gt_idx -> (score, query_idx, match_dist)
    best_per_gt: Dict[int, tuple] = {}
    for qi in torch.where(cand)[0].tolist():
        d = torch.linalg.norm(gt_xy - pred_xy[qi].unsqueeze(0), dim=1)
        md = float(d.min().item())
        if md > match_radius_m:
            continue                       # false positive, not a real car
        gt_idx = int(d.argmin().item())
        sc = float(car_scores[qi].item())
        cur = best_per_gt.get(gt_idx)
        if cur is None or sc > cur[0]:
            best_per_gt[gt_idx] = (sc, qi, md)

    targets = [
        {"query_idx": qi, "gt_idx": gt_idx, "score": sc, "match_dist": md}
        for gt_idx, (sc, qi, md) in best_per_gt.items()
    ]
    targets.sort(key=lambda t: t["score"], reverse=True)
    return targets


def multitarget_attack_loss(
    car_scores: torch.Tensor,          # (Q,) raw logits OR probabilities
    target_query_idxs: List[int],
    *,
    from_logits: bool = True,
    reduction: str = "mean",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Vanishing loss summed over a target set.

    For each target query ``q`` we drive its car probability toward 0 with the
    standard vanishing term ``-log(1 - p_q)``; the set loss is the mean (or
    sum) over targets. This is the multi-target generalisation of the
    single-target ``-log(1 - sigmoid(c_q))`` used in stages 7--9.

    ``from_logits`` applies a sigmoid first (pass raw decoder logits);
    set it False if ``car_scores`` are already probabilities.
    Gradients flow through ``car_scores`` to the patch as usual.
    """
    if len(target_query_idxs) == 0:
        # No committed car to attack: zero loss that still carries a grad path.
        return car_scores.sum() * 0.0

    idx = torch.as_tensor(target_query_idxs, dtype=torch.long,
                          device=car_scores.device)
    sel = car_scores.index_select(0, idx)
    p = torch.sigmoid(sel) if from_logits else sel
    p = p.clamp(min=eps, max=1.0 - eps)
    per_target = -torch.log1p(-p)          # -log(1 - p), numerically stable
    return per_target.mean() if reduction == "mean" else per_target.sum()
