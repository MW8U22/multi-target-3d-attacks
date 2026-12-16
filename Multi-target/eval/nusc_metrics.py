# src/eval/nusc_metrics.py
"""nuScenes-style detection metrics — Stage 6+ 主指标管线.

PLAN.md L165 主指标对齐 BEV-Attack TMLR 2024 / nuScenes detection benchmark：

  - **car-class AP @ center-distance thresholds** (nuScenes 不用 IoU，而是
    BEV 平面 center 距离阈值 0.5 / 1.0 / 2.0 / 4.0 m，对车类按平均 4 个阈值
    AP 算 car AP)
  - **car-class recall @ given dist threshold**（典型 0.5m / 1.0m / 2.0m）
  - **mAP / NDS**: 整体多类 nuScenes 标准指标，调 mmdet3d 的
    NuScenesDataset.evaluate() 在全集上跑（per-sample 慢，留给 stage 7
    最终 81-sample 全集评估）

本模块提供两层接口：

  1. `compute_car_metrics(pred_boxes, pred_scores, gt_boxes, ...)` —
     **per-sample 快速车类指标**。手算 center-distance matching + AP via
     trapezoidal PR-AUC。attack 训练 loop 内可调，每 sample < 10 ms。
  2. `eval_subset_clean_vs_attacked(model, dataset, sample_idxs, patch, ...)` —
     **subset 评估**：对一组 sample 跑 clean + attacked forward，per-sample
     算 car AP/recall，再聚合 mean / drop。Stage 7 主线评估走这条。
  3. `nusc_full_eval(model, dataset, sample_idxs, predictions, ...)` —
     **全集 mAP/NDS**：把 predictions 喂给 mmdet3d 的 dataset.evaluate()，
     拿 nuScenes 官方 mAP/NDS。Stage 7 81-sample 全集 paper-final 数字用。

mmdet3d 的 nuScenes evaluate 期望 predictions 是 list of dict，每个 dict 含
`pts_bbox` 字段，里面是 LiDARInstance3DBoxes / scores_3d / labels_3d。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# nuScenes car-class index (mmdet3d 默认 NuScenesDataset class ordering)
CAR_CLASS_IDX = 0

# nuScenes detection benchmark 的 4 个 center-distance 阈值（米）
DIST_THRESHOLDS_M: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)


@dataclass
class CarMetrics:
    """Per-sample car-class detection metrics."""
    n_pred: int                    # 当前 sample 内被预测为 car 的 detection 数
    n_gt: int                      # 当前 sample 内 car GT 数
    ap_per_threshold: Dict[float, float] = field(default_factory=dict)
    recall_per_threshold: Dict[float, float] = field(default_factory=dict)

    @property
    def car_AP(self) -> float:
        """Average over `DIST_THRESHOLDS_M` — 等价 nuScenes car class AP."""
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
        score_min: minimum score for a prediction to count (default 0 = no filtering;
            attack analysis often uses 0 to capture full PR curve).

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
    p_sc_sorted = p_sc[order]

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


# --------------------------------------------------------------------------- #
# mmdet3d-bridge: pull pred centers / scores / labels out of pts_bbox output
# --------------------------------------------------------------------------- #

def extract_centers_scores_labels(
    pts_bbox_result: Dict,
    *,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pull (centers_xy, scores, labels) out of a mmdet3d-format pts_bbox dict.

    mmdet3d returns a dict with keys 'boxes_3d', 'scores_3d', 'labels_3d':
        boxes_3d: LiDARInstance3DBoxes or BoxInstance3D with .gravity_center
        scores_3d: torch.Tensor (P,)
        labels_3d: torch.Tensor (P,) int
    """
    boxes_3d = pts_bbox_result["boxes_3d"]
    scores_3d = pts_bbox_result["scores_3d"]
    labels_3d = pts_bbox_result["labels_3d"]

    if hasattr(boxes_3d, "gravity_center"):
        centers = boxes_3d.gravity_center  # (P, 3)
    elif hasattr(boxes_3d, "tensor"):
        centers = boxes_3d.tensor[:, :3]
    else:
        centers = boxes_3d[:, :3]

    centers_xy = centers[:, :2].detach().cpu().numpy() if torch.is_tensor(centers) \
        else np.asarray(centers)[:, :2]
    scores = scores_3d.detach().cpu().numpy() if torch.is_tensor(scores_3d) \
        else np.asarray(scores_3d)
    labels = labels_3d.detach().cpu().numpy() if torch.is_tensor(labels_3d) \
        else np.asarray(labels_3d).astype(np.int64)
    return centers_xy, scores, labels.astype(np.int64)


def extract_gt_centers_labels(
    gt_bboxes_3d,
    gt_labels_3d,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pull (gt_centers_xy, gt_labels) out of a mmdet3d GT batch entry."""
    if hasattr(gt_bboxes_3d, "gravity_center"):
        centers = gt_bboxes_3d.gravity_center
    elif hasattr(gt_bboxes_3d, "tensor"):
        centers = gt_bboxes_3d.tensor[:, :3]
    else:
        centers = gt_bboxes_3d[:, :3]
    centers_xy = centers[:, :2].detach().cpu().numpy() if torch.is_tensor(centers) \
        else np.asarray(centers)[:, :2]
    labels = gt_labels_3d.detach().cpu().numpy() if torch.is_tensor(gt_labels_3d) \
        else np.asarray(gt_labels_3d).astype(np.int64)
    return centers_xy, labels.astype(np.int64)


# --------------------------------------------------------------------------- #
# Drop helper — used everywhere in stage 7-8 reports
# --------------------------------------------------------------------------- #

def metric_drop(clean_value: float, attacked_value: float,
                eps: float = 1e-8) -> Dict[str, float]:
    """Return absolute and relative drop, plus signed delta (clean - attacked).

    Convention: positive drop = attack worked (metric went down).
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


# --------------------------------------------------------------------------- #
# Official nuScenes mAP / NDS (mode B) — wraps mmdet3d NuScenesDataset.evaluate
# --------------------------------------------------------------------------- #

# Keys lifted out of the verbose mmdet3d metric dict. The metric prefix
# (e.g. ``pts_bbox_NuScenes``) is stripped so callers get stable short names.
_OFFICIAL_TP_KEYS = ("mATE", "mASE", "mAOE", "mAVE", "mAAE")
_OFFICIAL_CAR_AP_KEYS = (
    "car_AP_dist_0.5", "car_AP_dist_1.0", "car_AP_dist_2.0", "car_AP_dist_4.0")


def _empty_pts_bbox(template_boxes):
    """Build an empty pts_bbox dict matching a template box class / dim."""
    box_dim = template_boxes.tensor.shape[-1]
    empty_boxes = template_boxes.__class__(
        template_boxes.tensor.new_zeros((0, box_dim)),
        box_dim=box_dim, origin=(0.5, 0.5, 0.5))
    return {
        "boxes_3d": empty_boxes,
        "scores_3d": template_boxes.tensor.new_zeros((0,)),
        "labels_3d": template_boxes.tensor.new_zeros((0,), dtype=torch.long),
    }


def _pts_to_cpu(pts_bbox: Dict) -> Dict:
    """Detach + move a pts_bbox dict to CPU (mmdet3d formatting wants CPU)."""
    boxes = pts_bbox["boxes_3d"]
    boxes_cpu = boxes.to("cpu") if hasattr(boxes, "to") else boxes
    scores = pts_bbox["scores_3d"]
    labels = pts_bbox["labels_3d"]
    return {
        "boxes_3d": boxes_cpu,
        "scores_3d": scores.detach().cpu() if torch.is_tensor(scores) else scores,
        "labels_3d": labels.detach().cpu() if torch.is_tensor(labels) else labels,
    }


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


def nusc_full_eval(
    dataset,
    pred_by_token: Dict[str, Dict],
    *,
    jsonfile_prefix: str,
    metric: str = "bbox",
    fill_missing_empty: bool = True,
) -> Dict[str, float]:
    """Official nuScenes mAP / NDS via mmdet3d ``NuScenesDataset.evaluate``.

    This is the "mode B" referenced in the module docstring: instead of the
    per-sample VOC-11-point car-AP proxy, it runs the real nuScenes
    ``DetectionEval`` (center-distance AP integrated over the 10 detection
    classes, plus the TP errors that feed NDS).

    Args:
        dataset: an mmdet3d ``NuScenesDataset`` (or subclass, e.g. BEVFormer's
            ``CustomNuScenesDataset``) whose ``data_infos`` carry the sample
            tokens of the split being scored. nuScenes ``DetectionEval`` asserts
            that the predicted sample-token set equals the GT split, so
            ``data_infos`` must cover exactly the eval split (for v1.0-mini this
            is the 81-frame ``mini_val``).
        pred_by_token: ``sample_token -> pts_bbox`` dict, each carrying
            ``boxes_3d`` (a ``*Instance3DBoxes``), ``scores_3d`` and
            ``labels_3d``. Typically the model's ``get_bboxes`` output.
        jsonfile_prefix: directory/prefix for the temporary submission JSON that
            mmdet3d writes before scoring.
        metric: mmdet3d metric name, default ``'bbox'``.
        fill_missing_empty: when a ``data_infos`` token has no entry in
            ``pred_by_token``, insert an empty detection so the token set stays
            complete (instead of raising). Useful when only a subset of frames
            were attacked and the rest carry the clean prediction.

    Returns:
        dict with ``mAP``, ``NDS``, ``car_AP_dist_{0.5,1.0,2.0,4.0}``,
        ``car_AP_mean`` and the mean TP errors ``mATE/mASE/mAOE/mAVE/mAAE``.
    """
    template = None
    for pts in pred_by_token.values():
        if pts is not None and pts.get("boxes_3d") is not None:
            template = pts["boxes_3d"]
            break
    if template is None:
        raise ValueError("nusc_full_eval: pred_by_token has no usable boxes_3d")

    results: List[Dict] = []
    n_missing = 0
    for info in dataset.data_infos:
        token = info["token"]
        pts = pred_by_token.get(token)
        if pts is None:
            if not fill_missing_empty:
                raise KeyError(f"nusc_full_eval: no prediction for token {token}")
            n_missing += 1
            pts = _empty_pts_bbox(template)
        results.append({"pts_bbox": _pts_to_cpu(pts)})

    if n_missing:
        print(f"[nusc_full_eval] {n_missing}/{len(results)} tokens had no "
              f"prediction → filled empty")

    detail = dataset.evaluate(
        results, metric=metric, jsonfile_prefix=jsonfile_prefix)
    official = extract_official_metrics(detail)
    official["n_samples"] = len(results)
    official["n_filled_empty"] = n_missing
    return official


__all__ = [
    "CAR_CLASS_IDX",
    "DIST_THRESHOLDS_M",
    "CarMetrics",
    "SubsetEvalReport",
    "aggregate_subset",
    "compute_car_metrics",
    "extract_centers_scores_labels",
    "extract_gt_centers_labels",
    "extract_official_metrics",
    "metric_drop",
    "nusc_full_eval",
]
