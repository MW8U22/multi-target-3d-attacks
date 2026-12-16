"""Per-frame car detection metrics for saved predictions.

This offline proxy uses 11-point interpolated precision at four planar
center-distance thresholds. It does not compute the official dataset AP.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np


CAR_CLASS_IDX = 0

# Center-distance thresholds in meters.
DIST_THRESHOLDS_M: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)


@dataclass
class CarMetrics:
    """Per-sample car-class detection metrics."""
    n_pred: int                    # Number of eligible car predictions.
    n_gt: int                      # Number of reference cars.
    ap_per_threshold: Dict[float, float] = field(default_factory=dict)
    recall_per_threshold: Dict[float, float] = field(default_factory=dict)

    @property
    def car_AP(self) -> float:
        """Mean per-frame AP over the selected thresholds."""
        if not self.ap_per_threshold:
            return 0.0
        return float(np.mean(list(self.ap_per_threshold.values())))

    def to_dict(self) -> Dict:
        return {
            "n_pred": self.n_pred,
            "n_gt": self.n_gt,
            "car_AP": self.car_AP,
            "ap_per_threshold": self.ap_per_threshold,
            "recall_per_threshold": self.recall_per_threshold,
        }


def _xy_distance_matrix(
    pred_centers_xy: np.ndarray,    # (P, 2)
    gt_centers_xy: np.ndarray,      # (G, 2)
) -> np.ndarray:
    """L2 distance on BEV plane, returns (P, G)."""
    if pred_centers_xy.shape[0] == 0 or gt_centers_xy.shape[0] == 0:
        return np.zeros((pred_centers_xy.shape[0], gt_centers_xy.shape[0]))
    diff = pred_centers_xy[:, None, :] - gt_centers_xy[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def _ap_from_pr(
    matched_flags: np.ndarray,      # (P,) bool, sorted by score desc
    n_gt: int,
) -> float:
    """11-point AP via PASCAL VOC max-precision interpolation on the PR curve.

    For each of 11 evenly spaced recall levels we take the maximum precision at
    recall >= that level, then average; this is the VOC rule, not a trapezoidal
    PR-AUC and not the official nuScenes 101-point integration (see note below).

    matched_flags[i] = 1 if pred i was matched to a GT, 0 otherwise.
    Treats unmatched predictions as false positives.
    """
    if n_gt == 0:
        return 0.0
    if matched_flags.size == 0:
        return 0.0

    tp_cum = np.cumsum(matched_flags.astype(np.float64))
    fp_cum = np.cumsum((~matched_flags).astype(np.float64))
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    recalls = tp_cum / n_gt

    # 11-point interpolated AP (PASCAL VOC style). This is a simplified
    # approximation of the official nuScenes center-distance AP, which
    # integrates precision over recall>=0.1 with a 101-point recall grid and
    # a 0.1 precision cutoff — not the VOC 11-point rule used here.
    recall_levels = np.linspace(0.0, 1.0, 11)
    ap = 0.0
    for r in recall_levels:
        mask = recalls >= r
        p = precisions[mask].max() if mask.any() else 0.0
        ap += p / 11.0
    return float(ap)


def compute_car_metrics(
    pred_centers_xy: np.ndarray,    # (P, 2)
    pred_scores: np.ndarray,        # (P,)
    pred_labels: np.ndarray,        # (P,) int
    gt_centers_xy: np.ndarray,      # (G, 2)
    gt_labels: np.ndarray,          # (G,) int
    *,
    car_class_idx: int = CAR_CLASS_IDX,
    dist_thresholds_m: Sequence[float] = DIST_THRESHOLDS_M,
    score_min: float = 0.0,
) -> CarMetrics:
    """Compute per-sample car-class AP + recall at multiple distance thresholds.

    Args:
        pred_centers_xy: (P, 2) predicted box centers on BEV plane (meters).
        pred_scores: (P,) sigmoid / softmax scores in [0, 1].
        pred_labels: (P,) class indices.
        gt_centers_xy: (G, 2) GT box centers on BEV plane.
        gt_labels: (G,) class indices.
        car_class_idx: index of "car" class in label space.
        dist_thresholds_m: list of center-distance thresholds (m). Default = nuScenes
            standard (0.5, 1.0, 2.0, 4.0).
        score_min: minimum score for a prediction to count (default 0 includes all nonnegative scores).

    Returns:
        CarMetrics with per-threshold AP + recall and aggregate car_AP.
    """
    # Filter to car class only.
    pred_is_car = (pred_labels == car_class_idx) & (pred_scores >= score_min)
    gt_is_car = (gt_labels == car_class_idx)

    p_xy = pred_centers_xy[pred_is_car]
    p_sc = pred_scores[pred_is_car]
    g_xy = gt_centers_xy[gt_is_car]

    n_pred = int(p_xy.shape[0])
    n_gt = int(g_xy.shape[0])

    metrics = CarMetrics(n_pred=n_pred, n_gt=n_gt)

    if n_pred == 0 or n_gt == 0:
        for thr in dist_thresholds_m:
            metrics.ap_per_threshold[float(thr)] = 0.0
            metrics.recall_per_threshold[float(thr)] = 0.0
        return metrics

    # Sort predictions by score descending (greedy matching from most-confident).
    order = np.argsort(-p_sc)
    p_xy_sorted = p_xy[order]

    # Build distance matrix once; reuse across thresholds.
    dist = _xy_distance_matrix(p_xy_sorted, g_xy)   # (P, G)

    for thr in dist_thresholds_m:
        # Greedy matching: for each prediction (in score order), match the nearest
        # unmatched GT within `thr`; if none, prediction is FP.
        matched = np.zeros(n_pred, dtype=bool)
        gt_taken = np.zeros(n_gt, dtype=bool)
        for i in range(n_pred):
            # find nearest unmatched gt within thr
            candidate_dists = dist[i].copy()
            candidate_dists[gt_taken] = np.inf
            j = int(np.argmin(candidate_dists))
            if candidate_dists[j] <= thr:
                matched[i] = True
                gt_taken[j] = True

        ap = _ap_from_pr(matched, n_gt=n_gt)
        recall = float(matched.sum() / max(n_gt, 1))
        metrics.ap_per_threshold[float(thr)] = ap
        metrics.recall_per_threshold[float(thr)] = recall

    return metrics


def metric_drop(clean_value: float, attacked_value: float,
                eps: float = 1e-8) -> Dict[str, float]:
    """Return absolute and relative drop, plus signed delta (clean - attacked).

    A positive drop means the second value was lower.
    """
    abs_drop = float(clean_value - attacked_value)
    rel_drop = float(abs_drop / max(abs(clean_value), eps))
    return {
        "clean": float(clean_value),
        "attacked": float(attacked_value),
        "abs_drop": abs_drop,
        "rel_drop_pct": round(rel_drop * 100, 3),
    }


# --------------------------------------------------------------------------- #
# Subset aggregation
# --------------------------------------------------------------------------- #

@dataclass
class SubsetEvalReport:
    """Aggregated per-sample car metrics over a subset, with clean/attacked split."""
    n_samples: int
    clean_metrics: List[CarMetrics]
    attacked_metrics: List[CarMetrics]
    # Aggregate
    mean_car_AP_clean: float
    mean_car_AP_attacked: float
    car_AP_drop: Dict[str, float]
    # Per threshold (matched to DIST_THRESHOLDS_M)
    per_threshold_recall_clean: Dict[float, float]
    per_threshold_recall_attacked: Dict[float, float]
    per_threshold_recall_drop: Dict[float, Dict[str, float]]

    def to_dict(self) -> Dict:
        return {
            "n_samples": self.n_samples,
            "mean_car_AP_clean": self.mean_car_AP_clean,
            "mean_car_AP_attacked": self.mean_car_AP_attacked,
            "car_AP_drop": self.car_AP_drop,
            "per_threshold_recall_clean": self.per_threshold_recall_clean,
            "per_threshold_recall_attacked": self.per_threshold_recall_attacked,
            "per_threshold_recall_drop": self.per_threshold_recall_drop,
            "clean_metrics": [m.to_dict() for m in self.clean_metrics],
            "attacked_metrics": [m.to_dict() for m in self.attacked_metrics],
        }


def aggregate_subset(
    clean_metrics: Sequence[CarMetrics],
    attacked_metrics: Sequence[CarMetrics],
    *,
    dist_thresholds_m: Sequence[float] = DIST_THRESHOLDS_M,
) -> SubsetEvalReport:
    """Aggregate per-sample car metrics into a SubsetEvalReport.

    Args:
        clean_metrics: per-sample CarMetrics from clean forward.
        attacked_metrics: per-sample CarMetrics from attacked forward.
            Must be same length, same sample order.

    Returns:
        SubsetEvalReport with mean car_AP + per-threshold recalls + drops.
    """
    if len(clean_metrics) != len(attacked_metrics):
        raise ValueError(
            f"clean / attacked metrics length mismatch: "
            f"{len(clean_metrics)} vs {len(attacked_metrics)}")
    n = len(clean_metrics)
    if n == 0:
        raise ValueError("aggregate_subset: empty metrics list")

    mean_ap_clean = float(np.mean([m.car_AP for m in clean_metrics]))
    mean_ap_att = float(np.mean([m.car_AP for m in attacked_metrics]))
    car_ap_drop = metric_drop(mean_ap_clean, mean_ap_att)

    per_thr_clean = {}
    per_thr_att = {}
    per_thr_drop = {}
    for thr in dist_thresholds_m:
        thr_f = float(thr)
        rc = np.mean([m.recall_per_threshold.get(thr_f, 0.0) for m in clean_metrics])
        ra = np.mean([m.recall_per_threshold.get(thr_f, 0.0) for m in attacked_metrics])
        per_thr_clean[thr_f] = float(rc)
        per_thr_att[thr_f] = float(ra)
        per_thr_drop[thr_f] = metric_drop(float(rc), float(ra))

    return SubsetEvalReport(
        n_samples=n,
        clean_metrics=list(clean_metrics),
        attacked_metrics=list(attacked_metrics),
        mean_car_AP_clean=mean_ap_clean,
        mean_car_AP_attacked=mean_ap_att,
        car_AP_drop=car_ap_drop,
        per_threshold_recall_clean=per_thr_clean,
        per_threshold_recall_attacked=per_thr_att,
        per_threshold_recall_drop=per_thr_drop,
    )


_OFFICIAL_TP_KEYS = ("mATE", "mASE", "mAOE", "mAVE", "mAAE")
_OFFICIAL_CAR_AP_KEYS = (
    "car_AP_dist_0.5", "car_AP_dist_1.0", "car_AP_dist_2.0", "car_AP_dist_4.0")


def extract_official_metrics(detail: Dict[str, float]) -> Dict[str, float]:
    """Pull mAP / NDS / car-AP / TP-errors out of mmdet3d's verbose detail dict.

    mmdet3d returns keys like ``pts_bbox_NuScenes/mAP``,
    ``pts_bbox_NuScenes/car_AP_dist_0.5``, ``pts_bbox_NuScenes/mATE`` …; this
    strips the prefix and keeps the headline numbers used in the paper.
    """
    out: Dict[str, float] = {}
    for k, v in detail.items():
        short = k.split("/")[-1]
        if short in ("mAP", "NDS") or short in _OFFICIAL_TP_KEYS \
                or short in _OFFICIAL_CAR_AP_KEYS:
            out[short] = float(v)
    if {"car_AP_dist_0.5", "car_AP_dist_1.0", "car_AP_dist_2.0",
            "car_AP_dist_4.0"}.issubset(out):
        out["car_AP_mean"] = float(np.mean([
            out[k] for k in _OFFICIAL_CAR_AP_KEYS]))
    return out
