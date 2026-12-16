# src/losses/mvc_loss.py
"""Layer 2 — Multi-View Consistency Loss (MVCL).

Stage 4 把 Layer 1 (DDTA / SCSWR) 从单相机扩到多相机监督。物理 ground
patch 在 nuScenes 5-15 m 处典型可见相机数 = 2~3（CAM_FRONT + 邻接的
FRONT_LEFT/FRONT_RIGHT）。Layer 2 在共享 patch tensor 的基础上加两项
显式约束：

  (1) aggregate_layer1_multiview:
        把 N 个可见相机各自的 Layer-1 标量 loss 加权聚合成单标量，
        让 patch 必须同时满足所有视角的攻击约束。
  (2) mvcl_consistency_loss:
        per-camera "attack effect" 的方差/范围惩罚。如果 patch 只在某
        一个相机上猛攻、对其他视角无效，variance 大；优化 driver 让
        variance 小，强迫 patch 是真正的"跨视角通用"对抗。

PLAN.md L552-558 的成功标准用 score drop X (Layer1 only) vs Y (Layer1+2)
对比；本模块只提供数学组件，交由 scripts/05_layer2_mvc.py 组装。
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch


def aggregate_layer1_multiview(
    per_cam_losses: Sequence[torch.Tensor],
    *,
    weights: Optional[Sequence[float]] = None,
    reduce: str = "mean",
) -> torch.Tensor:
    """聚合 N 个可见相机的 Layer-1 标量 loss。

    Args:
        per_cam_losses: 每相机一个 0-d tensor (DDTA 或 SCSWR 的输出)。
            必须 graph-bearing 才能反传。
        weights: 长度 = len(per_cam_losses)。可选权重——例如按可见面积
            或距离图像中心的反距离归一化。None = 均匀。
        reduce: "mean" | "sum" | "max"
            - "mean" (默认)：weighted mean，是 PLAN L173 λ_d 项的多相机
              扩展，不放大量级。
            - "sum"：所有相机 loss 直接加，会让相机数多的样本 loss 更大。
              留作 ablation。
            - "max"：worst-camera 优化，关注最难攻击的视角。

    Returns:
        单标量 tensor，可与 L_attack / L_mvc 相加后 backward。

    Raises:
        ValueError: per_cam_losses 为空 or weights 长度不匹配。
    """
    if len(per_cam_losses) == 0:
        raise ValueError("aggregate_layer1_multiview: per_cam_losses 为空")

    losses = torch.stack([l for l in per_cam_losses])  # (N,)

    if weights is None:
        w = torch.ones_like(losses) / float(losses.shape[0])
    else:
        if len(weights) != losses.shape[0]:
            raise ValueError(
                f"weights 长度 {len(weights)} 与 per_cam_losses 数量 "
                f"{losses.shape[0]} 不一致"
            )
        w_t = losses.new_tensor(list(weights))
        w_total = w_t.sum().clamp_min(1e-8)
        w = w_t / w_total

    if reduce == "mean":
        return (losses * w).sum()
    if reduce == "sum":
        return losses.sum()
    if reduce == "max":
        return losses.max()
    raise ValueError(f"未知 reduce: {reduce!r}")


def mvcl_consistency_loss(
    per_cam_metrics: Sequence[torch.Tensor],
    *,
    mode: str = "variance",
) -> torch.Tensor:
    """跨视角攻击一致性惩罚。

    输入是 per-camera 的"攻击效果指标"——典型选择是 per-cam attacked
    target_score（越低 = 攻击越成功），让 driver 把"score 应该一致下降"
    这件事写进 loss。也可以是 per-cam Layer-1 loss 值本身。

    Args:
        per_cam_metrics: 每相机一个 0-d tensor。N 个相机。
        mode:
            - "variance" (默认)：使用无偏方差。N=1 时退化为 0（只有一个
              视角时一致性约束自动失效）。
            - "range": max - min。对极端不一致更敏感，但梯度噪。
            - "max_minus_mean": 最强相机偏离平均的程度，论文里少见但更
              可解释（"哪个 camera 拖后腿"）。

    Returns:
        单标量 tensor。N=1 时返回零张量（仍带梯度图）。

    Raises:
        ValueError: per_cam_metrics 为空 或 mode 未知。
    """
    if len(per_cam_metrics) == 0:
        raise ValueError("mvcl_consistency_loss: per_cam_metrics 为空")

    metrics = torch.stack([m for m in per_cam_metrics])
    n = metrics.shape[0]

    if n == 1:
        return metrics.sum() * 0.0  # 0 但保留 graph 防 backward 报错

    if mode == "variance":
        return metrics.var(unbiased=True)
    if mode == "range":
        return metrics.max() - metrics.min()
    if mode == "max_minus_mean":
        return metrics.max() - metrics.mean()
    raise ValueError(f"未知 mode: {mode!r}")


def mvcl_loss(
    per_cam_layer1_losses: Sequence[torch.Tensor],
    per_cam_metrics: Sequence[torch.Tensor],
    *,
    layer1_weights: Optional[Sequence[float]] = None,
    layer1_reduce: str = "mean",
    consistency_mode: str = "variance",
    lambda_consistency: float = 0.5,
) -> torch.Tensor:
    """组合形式：aggregate(Layer1) + λ · consistency(metrics)。

    PLAN.md L173 公式中 L_mvc 整体的便捷封装。Stage 4 driver 可以直接
    `loss = lambda_attack * L_attack + lambda_layer1 * mvcl_loss(...)`。

    Args:
        per_cam_layer1_losses: 每相机的 DDTA/SCSWR 标量 loss。
        per_cam_metrics: 每相机的攻击效果指标（典型：attacked target_score）。
            两个 list 的长度必须一致——同样的 N 个可见相机。
        layer1_weights / layer1_reduce: 见 aggregate_layer1_multiview。
        consistency_mode: 见 mvcl_consistency_loss。
        lambda_consistency: 一致性项权重。0 = 退化到 aggregate 单项。

    Returns:
        单标量 tensor。
    """
    if len(per_cam_layer1_losses) != len(per_cam_metrics):
        raise ValueError(
            f"per_cam_layer1_losses 与 per_cam_metrics 数量不一致："
            f"{len(per_cam_layer1_losses)} vs {len(per_cam_metrics)}"
        )

    agg = aggregate_layer1_multiview(
        per_cam_layer1_losses, weights=layer1_weights, reduce=layer1_reduce,
    )
    cons = mvcl_consistency_loss(per_cam_metrics, mode=consistency_mode)
    return agg + lambda_consistency * cons


__all__ = [
    "aggregate_layer1_multiview",
    "mvcl_consistency_loss",
    "mvcl_loss",
]
