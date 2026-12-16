# src/eval/cross_view_hit.py
"""Stage 4 — Cross-View Hit-Rate evaluation for ground-patch attack.

PLAN.md L558 成功标准之一：跨相机 hit rate（多少视角的 detection 被攻击）
从 ~1 提升到 ~2，即 Layer-1+Layer-2 联合攻击应该让更多相机的检测受影响。

定义：
  对一个目标 GT object，"camera c 被攻击影响" 当且仅当——
    (a) clean forward 下 camera c 的 BEV detection 中存在一个 query box
        与 GT IoU(BEV) ≥ iou_thresh AND clean_score ≥ clean_thresh
    (b) attacked forward 下同一 query box 的 attacked_score 满足
        (clean_score - attacked_score) / clean_score ≥ drop_thresh
        OR  attacked_score < score_floor

由于 BEVFormer / SOLOFusion 是 BEV-level detection（不区分 camera），我们用
"BEV 检测落点 + 哪个相机能看到该 BEV 落点的 footprint" 来归并 detection 到
相机维度。具体见 `assign_detection_to_cameras`。

Public API:
  - assign_detection_to_cameras(...): 把单个 BEV detection 分配到能看到它
    的相机集合。
  - cross_view_hit_rate(...): 给定 clean + attacked 检测列表，输出每相机
    hit 字典 + 总 hit count。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class CameraHitReport:
    """单 sample 的跨视角攻击报告。"""
    n_cameras_visible: int          # GT 在多少相机的图像里可见
    n_cameras_hit_clean: int        # clean 时多少相机检测到了 GT
    n_cameras_hit_attacked: int     # attacked 时多少相机检测到了 GT（可能更少）
    n_cameras_attack_succeeded: int # 多少相机的 detection 被攻击显著降低
    visible_camera_ids: List[int]
    per_cam_clean_score: Dict[int, float]
    per_cam_attacked_score: Dict[int, float]
    per_cam_score_drop_pct: Dict[int, float]


def _bev_box_corners(
    center_xy: np.ndarray, lwh: np.ndarray, yaw: float,
) -> np.ndarray:
    """生成 BEV 矩形 4 角点（俯视图，z 忽略），逆时针。"""
    l, w = float(lwh[0]), float(lwh[1])
    cx, cy = float(center_xy[0]), float(center_xy[1])
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    half = np.array([
        [+l / 2, +w / 2],
        [-l / 2, +w / 2],
        [-l / 2, -w / 2],
        [+l / 2, -w / 2],
    ])
    R = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
    return (R @ half.T).T + np.array([cx, cy])


def _bev_iou_axis_aligned(
    box_a_xywh: np.ndarray, box_b_xywh: np.ndarray,
) -> float:
    """轴对齐 BEV IoU（忽略 yaw 旋转）。
    (cx, cy, w, h) → (x1, y1, x2, y2) 包围盒近似计算。
    给跨相机 hit 判定用，足够快、足够准。
    """
    def _to_corners(b):
        cx, cy, w, h = b
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    ax1, ay1, ax2, ay2 = _to_corners(box_a_xywh)
    bx1, by1, bx2, by2 = _to_corners(box_b_xywh)
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    a_area = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = a_area + b_area - inter
    return float(inter / union) if union > 1e-8 else 0.0


def assign_detection_to_cameras(
    target_xy: np.ndarray,
    target_size: np.ndarray,
    target_yaw: float,
    lidar2img: torch.Tensor,
    image_size: Tuple[int, int],
    *,
    margin: int = 0,
) -> List[int]:
    """判断 GT 目标在哪些相机里可见——把目标的 8 个 3D 角点投影到每个相机，
    至少 4 个角点落在图像内的相机就标记为可见。

    Args:
        target_xy: (2,) GT 中心 xy（LiDAR 系，z 由 lidar_height 默认推断）
        target_size: (3,) GT 长宽高 (l, w, h)
        target_yaw: GT 朝向角
        lidar2img: (N_cam, 4, 4) 投影矩阵
        image_size: (H, W) 图像尺寸
        margin: 图像外的允许像素余量（默认 0 = 严格在图像内）

    Returns:
        可见相机 id 列表（升序）。
    """
    l, w, h = float(target_size[0]), float(target_size[1]), float(target_size[2])
    cx, cy = float(target_xy[0]), float(target_xy[1])
    z_bottom = -1.84  # NUSCENES_LIDAR_HEIGHT
    z_top = z_bottom + h
    cos_y, sin_y = np.cos(target_yaw), np.sin(target_yaw)
    R = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
    half = np.array([
        [+l / 2, +w / 2], [-l / 2, +w / 2],
        [-l / 2, -w / 2], [+l / 2, -w / 2],
    ])
    rot_xy = (R @ half.T).T + np.array([cx, cy])
    corners = []
    for (x, y) in rot_xy:
        corners.append([x, y, z_bottom])
        corners.append([x, y, z_top])
    corners = np.asarray(corners)  # (8, 3)
    corners_h = np.column_stack([corners, np.ones(8)])  # (8, 4)

    img_h, img_w = image_size
    n_cam = lidar2img.shape[0]
    visible = []
    for c in range(n_cam):
        P = lidar2img[c].cpu().numpy()
        proj = (P @ corners_h.T).T  # (8, 4)
        z_ok = proj[:, 2] > 1e-3
        if z_ok.sum() < 4:
            continue
        uv = np.zeros((8, 2))
        uv[z_ok] = proj[z_ok, :2] / proj[z_ok, 2:3]
        in_frame = (
            z_ok &
            (uv[:, 0] >= -margin) & (uv[:, 0] < img_w + margin) &
            (uv[:, 1] >= -margin) & (uv[:, 1] < img_h + margin)
        )
        if in_frame.sum() >= 4:
            visible.append(c)
    return visible


def cross_view_hit_rate(
    target_xy: np.ndarray,
    target_size: np.ndarray,
    target_yaw: float,
    lidar2img: Optional[torch.Tensor],
    image_size: Tuple[int, int],
    per_cam_clean_score: Dict[int, float],
    per_cam_attacked_score: Dict[int, float],
    *,
    drop_thresh: float = 0.30,
    score_floor: float = 0.10,
    clean_score_min: float = 0.30,
    pre_visible_cameras: Optional[Sequence[int]] = None,
) -> CameraHitReport:
    """汇总 single-sample 的 cross-view hit-rate 报告。

    Args:
        target_xy / target_size / target_yaw / lidar2img / image_size:
            用于 GT 几何可见性判定。SOLOFusion / BEVDet-family 不暴露 4x4
            lidar2img（含 post-augmentation 不能整合进单矩阵），此时把
            `lidar2img=None` 同时传 `pre_visible_cameras=[...]` 即可。
        per_cam_clean_score / per_cam_attacked_score:
            从单视角 forward 拿到的 detection 最高 car-class score。caller
            可以用 per-camera ROI mask 截 detection 头的输出，或重复 N 次
            full-scene forward 每次只贴一个相机的 patch 来近似。
        drop_thresh: per-cam (clean - attacked) / clean 达到这个比例算
            "攻击成功"。默认 0.30。
        score_floor: per-cam attacked_score 跌破这个值也算攻击成功（哪怕
            clean score 本来不高）。
        clean_score_min: per-cam clean_score 达到这个值才进入 "hit_clean"
            统计；过低的相机算"GT 不可分类"，不计入。
        pre_visible_cameras: 调用方已经算好的可见相机 id 列表。优先于
            lidar2img-based visibility（SOLOFusion 路径必传）。

    Returns:
        CameraHitReport，给论文 ablation 表格直接用。
    """
    if pre_visible_cameras is not None:
        visible = sorted(int(c) for c in pre_visible_cameras)
    else:
        if lidar2img is None:
            raise ValueError(
                "cross_view_hit_rate: 需要传 lidar2img 或 pre_visible_cameras"
            )
        visible = assign_detection_to_cameras(
            target_xy, target_size, target_yaw, lidar2img, image_size,
        )

    hit_clean = 0
    hit_attacked = 0
    attack_succ = 0
    drop_dict: Dict[int, float] = {}

    for c in visible:
        clean_s = float(per_cam_clean_score.get(c, 0.0))
        att_s = float(per_cam_attacked_score.get(c, 0.0))
        if clean_s >= clean_score_min:
            hit_clean += 1
        if att_s >= clean_score_min:
            hit_attacked += 1
        rel_drop = (clean_s - att_s) / max(clean_s, 1e-6)
        drop_dict[c] = rel_drop
        if clean_s >= clean_score_min and (
            rel_drop >= drop_thresh or att_s < score_floor
        ):
            attack_succ += 1

    return CameraHitReport(
        n_cameras_visible=len(visible),
        n_cameras_hit_clean=hit_clean,
        n_cameras_hit_attacked=hit_attacked,
        n_cameras_attack_succeeded=attack_succ,
        visible_camera_ids=visible,
        per_cam_clean_score={c: float(per_cam_clean_score.get(c, 0.0))
                             for c in visible},
        per_cam_attacked_score={c: float(per_cam_attacked_score.get(c, 0.0))
                                for c in visible},
        per_cam_score_drop_pct={c: round(100 * drop_dict[c], 2)
                                for c in visible},
    )


__all__ = [
    "CameraHitReport",
    "assign_detection_to_cameras",
    "cross_view_hit_rate",
]
