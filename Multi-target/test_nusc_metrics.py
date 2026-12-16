"""Reference tests for the per-frame car-AP proxy."""
from __future__ import annotations

import numpy as np
import pytest

from nusc_metrics import (
    DIST_THRESHOLDS_M,
    CarMetrics,
    aggregate_subset,
    compute_car_metrics,
    extract_official_metrics,
    metric_drop,
)


# --------------------------------------------------------------------------- #
# compute_car_metrics
# --------------------------------------------------------------------------- #

def test_perfect_predictions_full_recall():
    """3 cars at known positions, predictions exactly on top → recall@all = 1."""
    centers = np.array([[10.0, 5.0], [-3.0, 12.0], [20.0, -7.0]])
    scores = np.array([0.95, 0.9, 0.85])
    labels = np.array([0, 0, 0])  # all car

    m = compute_car_metrics(
        pred_centers_xy=centers, pred_scores=scores, pred_labels=labels,
        gt_centers_xy=centers, gt_labels=labels,
    )

    assert m.n_pred == 3 and m.n_gt == 3
    for thr in DIST_THRESHOLDS_M:
        assert m.recall_per_threshold[thr] == pytest.approx(1.0)
    # All 3 are TP at any threshold → AP should be ~1
    assert m.car_AP == pytest.approx(1.0, abs=1e-6)


def test_no_predictions_zero_metrics():
    m = compute_car_metrics(
        pred_centers_xy=np.zeros((0, 2)),
        pred_scores=np.zeros(0),
        pred_labels=np.zeros(0, dtype=int),
        gt_centers_xy=np.array([[1.0, 2.0]]),
        gt_labels=np.array([0]),
    )
    assert m.n_pred == 0 and m.n_gt == 1
    assert m.car_AP == 0.0
    for v in m.recall_per_threshold.values():
        assert v == 0.0


def test_no_gt_zero_metrics():
    """No car GT in scene → AP should be 0 (nothing to recall)."""
    m = compute_car_metrics(
        pred_centers_xy=np.array([[1.0, 2.0]]),
        pred_scores=np.array([0.9]),
        pred_labels=np.array([0]),
        gt_centers_xy=np.zeros((0, 2)),
        gt_labels=np.zeros(0, dtype=int),
    )
    assert m.n_pred == 1 and m.n_gt == 0
    assert m.car_AP == 0.0


def test_threshold_boundary_matching():
    """Pred at distance 0.75m from GT — counts at thr=1.0/2.0/4.0, not at 0.5."""
    m = compute_car_metrics(
        pred_centers_xy=np.array([[0.75, 0.0]]),
        pred_scores=np.array([0.99]),
        pred_labels=np.array([0]),
        gt_centers_xy=np.array([[0.0, 0.0]]),
        gt_labels=np.array([0]),
    )
    assert m.recall_per_threshold[0.5] == 0.0
    assert m.recall_per_threshold[1.0] == 1.0
    assert m.recall_per_threshold[2.0] == 1.0
    assert m.recall_per_threshold[4.0] == 1.0


def test_far_false_positive_hurts_ap_but_not_recall():
    """Two preds, one matches close, one far FP. Recall=1 (gt matched), but
    AP < 1 due to interleaved FP if confident."""
    # Two GTs at known positions, both car
    gt_xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    gt_lbl = np.array([0, 0])
    # Pred A: very confident, but 20m away from both GTs (FP at thr=4)
    # Pred B: less confident, exactly on GT[0]
    pred_xy = np.array([[100.0, 100.0], [0.0, 0.0]])
    pred_sc = np.array([0.99, 0.7])
    pred_lbl = np.array([0, 0])

    m = compute_car_metrics(
        pred_centers_xy=pred_xy, pred_scores=pred_sc, pred_labels=pred_lbl,
        gt_centers_xy=gt_xy, gt_labels=gt_lbl,
    )
    # recall@2 should be 0.5 (1 matched out of 2 GT — only the one near GT[0])
    assert m.recall_per_threshold[2.0] == 0.5
    # AP < 1 because of confident FP first in ranking
    assert 0.0 < m.car_AP < 1.0


def test_greedy_matching_one_gt_one_match():
    """Two predictions near the same GT, only the higher-score should count TP.

    Note: with TP-first then FP, 11-point AP = 1.0 because max-precision-at-
    recall-≥-r equals 1 at every recall level (the first prediction hit at
    precision=1, recall=1). This matches nuScenes / PASCAL VOC 11-point AP
    semantics — "with the most confident threshold cut, we did perfectly".
    Duplicate FPs don't hurt AP unless they appear *before* the TP in score order.
    """
    gt_xy = np.array([[0.0, 0.0]])
    gt_lbl = np.array([0])
    pred_xy = np.array([[0.1, 0.0], [0.2, 0.0]])
    pred_sc = np.array([0.9, 0.5])
    pred_lbl = np.array([0, 0])

    m = compute_car_metrics(
        pred_centers_xy=pred_xy, pred_scores=pred_sc, pred_labels=pred_lbl,
        gt_centers_xy=gt_xy, gt_labels=gt_lbl,
    )
    assert m.recall_per_threshold[0.5] == 1.0
    # TP-first → AP stays at 1.0 (see docstring)
    assert m.car_AP == pytest.approx(1.0, abs=1e-6)


def test_fp_first_lowers_ap():
    """When a confident FP precedes the TP, 11-point AP drops below 1.

    FP (high score, far from GT) → precision starts at 0; even after TP at
    rank 2 we have precision=0.5 at recall=1.
    """
    gt_xy = np.array([[0.0, 0.0]])
    gt_lbl = np.array([0])
    pred_xy = np.array([[50.0, 50.0], [0.0, 0.0]])  # FP first, TP second
    pred_sc = np.array([0.95, 0.6])
    pred_lbl = np.array([0, 0])

    m = compute_car_metrics(
        pred_centers_xy=pred_xy, pred_scores=pred_sc, pred_labels=pred_lbl,
        gt_centers_xy=gt_xy, gt_labels=gt_lbl,
    )
    # TP still hit eventually → recall = 1.0
    assert m.recall_per_threshold[0.5] == 1.0
    # But 11-point AP < 1 because PR curve precision = 0.5 at every recall
    assert 0.3 < m.car_AP < 0.7


def test_class_filter_only_car_counted():
    """Pedestrian predictions ignored even when at car GT location."""
    gt_xy = np.array([[0.0, 0.0]])
    gt_lbl = np.array([0])  # car
    pred_xy = np.array([[0.0, 0.0]])
    pred_sc = np.array([0.99])
    pred_lbl = np.array([8])  # pedestrian

    m = compute_car_metrics(
        pred_centers_xy=pred_xy, pred_scores=pred_sc, pred_labels=pred_lbl,
        gt_centers_xy=gt_xy, gt_labels=gt_lbl,
        car_class_idx=0,
    )
    # No car pred → recall = 0
    assert m.n_pred == 0
    assert m.recall_per_threshold[0.5] == 0.0


def test_score_filter_applied():
    """score_min cutoff drops low-confidence predictions."""
    pred_xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    pred_sc = np.array([0.95, 0.1])  # second is low conf
    pred_lbl = np.array([0, 0])
    gt_xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    gt_lbl = np.array([0, 0])

    m = compute_car_metrics(
        pred_centers_xy=pred_xy, pred_scores=pred_sc, pred_labels=pred_lbl,
        gt_centers_xy=gt_xy, gt_labels=gt_lbl,
        score_min=0.5,
    )
    # score_min=0.5 cuts second pred → only 1 pred, 1 GT matched, 1 GT missed
    assert m.n_pred == 1
    assert m.recall_per_threshold[0.5] == 0.5


# --------------------------------------------------------------------------- #
# aggregate_subset
# --------------------------------------------------------------------------- #

def _mk_metrics(car_ap: float, recalls: dict) -> CarMetrics:
    m = CarMetrics(n_pred=1, n_gt=1)
    for thr in DIST_THRESHOLDS_M:
        m.ap_per_threshold[thr] = car_ap
        m.recall_per_threshold[thr] = recalls.get(thr, 0.0)
    return m


def test_aggregate_clean_vs_attacked_drop():
    clean = [
        _mk_metrics(0.9, {0.5: 1.0, 1.0: 1.0, 2.0: 1.0, 4.0: 1.0}),
        _mk_metrics(0.8, {0.5: 0.5, 1.0: 1.0, 2.0: 1.0, 4.0: 1.0}),
    ]
    attacked = [
        _mk_metrics(0.4, {0.5: 0.0, 1.0: 0.5, 2.0: 1.0, 4.0: 1.0}),
        _mk_metrics(0.3, {0.5: 0.0, 1.0: 0.0, 2.0: 0.5, 4.0: 1.0}),
    ]
    rep = aggregate_subset(clean, attacked)
    assert rep.n_samples == 2
    assert rep.mean_car_AP_clean == pytest.approx(0.85)
    assert rep.mean_car_AP_attacked == pytest.approx(0.35)
    assert rep.car_AP_drop["abs_drop"] == pytest.approx(0.5)
    assert rep.car_AP_drop["rel_drop_pct"] == pytest.approx(58.824, abs=0.01)


def test_aggregate_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        aggregate_subset(
            [_mk_metrics(0.5, {})],
            [_mk_metrics(0.5, {}), _mk_metrics(0.5, {})],
        )


def test_aggregate_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        aggregate_subset([], [])


# --------------------------------------------------------------------------- #
# metric_drop
# --------------------------------------------------------------------------- #

def test_metric_drop_basic():
    out = metric_drop(clean_value=0.8, attacked_value=0.3)
    assert out["clean"] == 0.8
    assert out["attacked"] == 0.3
    assert out["abs_drop"] == pytest.approx(0.5)
    assert out["rel_drop_pct"] == pytest.approx(62.5)


def test_metric_drop_zero_clean_safe():
    """Clean = 0 should not divide-by-zero."""
    out = metric_drop(clean_value=0.0, attacked_value=0.0)
    assert np.isfinite(out["rel_drop_pct"])


def test_metric_drop_negative_when_score_grew():
    out = metric_drop(clean_value=0.3, attacked_value=0.5)
    assert out["abs_drop"] < 0
    assert out["rel_drop_pct"] < 0


# --------------------------------------------------------------------------- #
# extract_official_metrics (mode B — official nuScenes detail dict parsing)
# --------------------------------------------------------------------------- #

def test_extract_official_strips_prefix_and_keeps_headline():
    """mmdet3d returns prefixed keys; we strip the prefix and keep mAP/NDS/car."""
    detail = {
        "pts_bbox_NuScenes/mAP": 0.2607,
        "pts_bbox_NuScenes/NDS": 0.3157,
        "pts_bbox_NuScenes/mATE": 0.8749,
        "pts_bbox_NuScenes/mASE": 0.4644,
        "pts_bbox_NuScenes/mAOE": 0.7670,
        "pts_bbox_NuScenes/mAVE": 0.7363,
        "pts_bbox_NuScenes/mAAE": 0.3040,
        "pts_bbox_NuScenes/car_AP_dist_0.5": 0.20,
        "pts_bbox_NuScenes/car_AP_dist_1.0": 0.45,
        "pts_bbox_NuScenes/car_AP_dist_2.0": 0.60,
        "pts_bbox_NuScenes/car_AP_dist_4.0": 0.62,
        # non-car per-class keys must be ignored
        "pts_bbox_NuScenes/truck_AP_dist_0.5": 0.10,
        "pts_bbox_NuScenes/car_trans_err": 0.71,
    }
    out = extract_official_metrics(detail)
    assert out["mAP"] == pytest.approx(0.2607)
    assert out["NDS"] == pytest.approx(0.3157)
    assert out["mATE"] == pytest.approx(0.8749)
    assert out["car_AP_dist_2.0"] == pytest.approx(0.60)
    # car_AP_mean = mean of the 4 dist thresholds
    assert out["car_AP_mean"] == pytest.approx((0.20 + 0.45 + 0.60 + 0.62) / 4)
    # truck/per-class-error keys dropped
    assert "truck_AP_dist_0.5" not in out
    assert "car_trans_err" not in out


def test_extract_official_no_car_ap_skips_mean():
    """If the car dist-APs are absent, car_AP_mean is not fabricated."""
    out = extract_official_metrics({
        "pts_bbox_NuScenes/mAP": 0.10,
        "pts_bbox_NuScenes/NDS": 0.20,
    })
    assert out["mAP"] == pytest.approx(0.10)
    assert "car_AP_mean" not in out
