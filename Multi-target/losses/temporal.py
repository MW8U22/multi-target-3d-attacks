# src/losses/temporal.py
"""Layer 3 — Temporal Memory Poisoning (TMP) loss for BEVFormer.

Stage 5 在 BEVFormer 的时序 `prev_bev` 缓存上加两个耦合的 loss：

  (1) prev_bev_pollution_loss
        在 target 3D ROI 对应的 BEV grid 区域内最大化 attacked vs clean
        prev_bev 的 Frobenius 范数差异。鼓励 t-2 / t-1 帧的 patch 把 history
        BEV 在目标位置"种毒"，让 attention 在 t 帧从被污染的 prev_bev 拉到
        错误特征。

  (2) residual_attack_score_loss
        给定一个 attacked prev_bev（来自 t-2 / t-1 贴过 patch 的历史），
        在 t 帧不贴 patch 的输入上把 target query 的 detection score 推低。
        这就是 PLAN L138-140 提到的"残留攻击 residual toxicity"假设——
        过去帧的污染足以让未来帧检测失败。

PLAN.md L139:
  L_temporal = α · ‖prev_bev_attacked - prev_bev_clean‖_F (target ROI)
             + β · attack_loss(t | prev_bev_attacked, no patch at t)

注意：本模块只给数学组件，"前向传一次得到 prev_bev_attacked、再传一次
得到 target query score" 的 forward 编排由 scripts/05_layer3_temporal.py
完成。
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch


def build_bev_roi_mask(
    *,
    target_xy_bev: tuple[float, float],
    roi_radius_m: float,
    bev_h: int,
    bev_w: int,
    pc_range: Sequence[float],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """在 BEVFormer 的 (bev_h, bev_w) BEV grid 上构造一个圆形 ROI mask。

    BEVFormer 把 ego-vehicle 坐标系的 (x, y) 米范围 ``pc_range[0..1, 3..4]``
    线性映射到 BEV 像素索引。第一维对应 y，第二维对应 x（BEVFormer
    encoder 的默认顺序——与 reference_points 输入的 (h_idx, w_idx) 一致）。

    Args:
        target_xy_bev: 目标在 ego-vehicle 坐标系下的 (x, y) 米。
        roi_radius_m: ROI 半径（米），mask 内 = 1，外 = 0。
        bev_h, bev_w: BEV grid 大小（BEVFormer-tiny: 50×50, small: 200×200）。
        pc_range: BEVFormer 的 point cloud range
            [x_min, y_min, z_min, x_max, y_max, z_max]，米。
            例 BEVFormer-tiny / small 都是 [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]。
        device, dtype: 输出 tensor 的位置与精度。

    Returns:
        (bev_h, bev_w) tensor，圆形 ROI 内 1.0、外 0.0。

    Raises:
        ValueError: pc_range 不是长度 6，或 roi_radius_m <= 0。
    """
    if len(pc_range) != 6:
        raise ValueError(f"pc_range 必须长度 6，收到 {len(pc_range)}")
    if roi_radius_m <= 0:
        raise ValueError(f"roi_radius_m 必须 > 0，收到 {roi_radius_m}")

    x_min, y_min, _, x_max, y_max, _ = pc_range
    target_x, target_y = target_xy_bev

    # 像素中心而非格子角点：每格 (dx, dy)，第 i 个 x 像素中心在
    # x_min + (i + 0.5) * dx。
    dx = (x_max - x_min) / bev_w
    dy = (y_max - y_min) / bev_h
    xs = torch.arange(bev_w, device=device, dtype=dtype) * dx + (x_min + 0.5 * dx)
    ys = torch.arange(bev_h, device=device, dtype=dtype) * dy + (y_min + 0.5 * dy)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # both (H, W)
    dist2 = (grid_x - target_x) ** 2 + (grid_y - target_y) ** 2
    mask = (dist2 <= roi_radius_m ** 2).to(dtype)
    return mask


def _normalize_prev_bev_shape(
    tensor: torch.Tensor,
    mask_numel: Optional[int],
) -> torch.Tensor:
    """把 BEVFormer 的 prev_bev 调到统一的 (bs, HW, C) 排序。

    BEVFormer 的 `pts_bbox_head(only_bev=True)` 默认输出 (HW, bs, C)
    （这是 PerceptionTransformer.encoder 的内部排序）。但 `obtain_history_bev`
    某些路径也可能返回 (bs, HW, C)（取决于 prev_bev_exists 分支）。
    本函数按 mask_numel = HW 来反推哪个维度是 spatial 的，让 mask broadcast
    路径稳定。
    """
    if tensor.dim() != 3:
        raise ValueError(
            f"prev_bev 必须是 3D (HW, bs, C) 或 (bs, HW, C)，收到 dim={tensor.dim()}")
    if mask_numel is None:
        # 无 mask 时排序不影响 sum——直接返回原 tensor。
        return tensor
    if tensor.shape[0] == mask_numel:
        return tensor.permute(1, 0, 2)  # (HW, bs, C) → (bs, HW, C)
    if tensor.shape[1] == mask_numel:
        return tensor                   # already (bs, HW, C)
    raise ValueError(
        f"prev_bev shape {tuple(tensor.shape)} 与 mask numel={mask_numel} 不匹配"
        " — 任一维都不等于 HW，无法 broadcast")


def prev_bev_pollution_loss(
    prev_bev_attacked: torch.Tensor,
    prev_bev_clean: torch.Tensor,
    *,
    bev_roi_mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Frobenius-norm pollution metric on BEV memory at target ROI.

    输出值越大 = prev_bev_attacked 与 prev_bev_clean 在 ROI 内差异越大 =
    攻击"种毒"越成功。**返回正向差异量（≥ 0）**，调用方负责加符号——
    `temporal_loss` 会把它取负号合并到总 loss，这样 driver minimize 总 loss
    就等价于 maximize pollution（PLAN L139 字面写法）。

    Args:
        prev_bev_attacked: BEV memory tensor, (HW, bs, C) 或 (bs, HW, C)。
        prev_bev_clean: 同 shape。
        bev_roi_mask: (bev_h, bev_w) tensor in {0, 1} 或软 mask in [0, 1]，
            None = 全 1（无 ROI 限定）。
        reduction:
            - "mean": ROI 内 element-wise (a - c)^2 取平均后开根（普通 RMS）；
              valid 计数 = (mask.sum() * bs * C)，让 reduction 真正反映平均
              偏差，不受 ROI 大小放大。
            - "sum" / "frobenius": ROI 内 (a - c)^2 求和后开根（真 Frobenius）。

    Returns:
        0-d tensor，graph-bearing。

    Raises:
        ValueError: shape mismatch, mask 与 prev_bev spatial 维不匹配, 未知 reduction。
    """
    if prev_bev_attacked.shape != prev_bev_clean.shape:
        raise ValueError(
            f"shape mismatch: attacked={tuple(prev_bev_attacked.shape)}, "
            f"clean={tuple(prev_bev_clean.shape)}")

    mask_numel = bev_roi_mask.numel() if bev_roi_mask is not None else None
    a = _normalize_prev_bev_shape(prev_bev_attacked, mask_numel)
    c = _normalize_prev_bev_shape(prev_bev_clean, mask_numel)
    diff = a - c  # (bs, HW, C)

    if bev_roi_mask is not None:
        mask_flat = bev_roi_mask.to(diff.device, dtype=diff.dtype).flatten()
        diff = diff * mask_flat.view(1, -1, 1)
        mask_pixels = float(mask_flat.sum().clamp_min(1.0).item())
    else:
        mask_pixels = float(diff.shape[1])

    sq_sum = diff.pow(2).sum()

    if reduction in ("sum", "frobenius"):
        return sq_sum.sqrt()
    if reduction == "mean":
        bs = diff.shape[0]
        C = diff.shape[-1]
        valid = mask_pixels * bs * C
        return (sq_sum / valid).sqrt()
    raise ValueError(f"未知 reduction: {reduction!r}")


def residual_attack_score_loss(
    target_score: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Residual attack: 在 t 帧不贴 patch 但用 attacked prev_bev 跑 forward
    时，要求 target car query 的 sigmoid score 接近 0（vanishing 攻击）。

    数学：``-log(1 - score + ε)``。score ↓ → loss ↓。

    与基础 L_attack（PLAN L173, λ_a · L_attack_score）公式相同——区分只
    在调用上下文：传入的 target_score 是用 attacked-prev_bev + clean-t-img
    forward 出来的 score，不是 attacked-t-img forward 的。

    Args:
        target_score: 0-d 或 (B,) tensor，sigmoid score ∈ [0, 1]。
        eps: 防 log(0)。

    Returns:
        与 target_score 同 shape 的 loss tensor（不 reduce，由调用方决定）。
    """
    s = target_score.clamp(min=0.0, max=1.0 - eps)
    return -torch.log(1.0 - s + eps)


def temporal_loss(
    prev_bev_attacked: torch.Tensor,
    prev_bev_clean: torch.Tensor,
    residual_target_score: torch.Tensor,
    *,
    bev_roi_mask: Optional[torch.Tensor] = None,
    alpha_pollution: float = 1.0,
    beta_residual: float = 1.0,
    pollution_reduction: str = "mean",
) -> torch.Tensor:
    """Convenience: ``-α · pollution + β · residual``.

    pollution_loss 内部返回正向差异量；本组合外加负号，让 driver minimize
    总 loss 等价于 maximize pollution（PLAN L139 字面公式）。

    Args:
        prev_bev_attacked / prev_bev_clean: 同 prev_bev_pollution_loss。
        residual_target_score: 同 residual_attack_score_loss。
        bev_roi_mask: 同 prev_bev_pollution_loss。
        alpha_pollution, beta_residual: 权重。
        pollution_reduction: 同 prev_bev_pollution_loss.reduction。

    Returns:
        0-d tensor，graph-bearing。
    """
    pollution = prev_bev_pollution_loss(
        prev_bev_attacked, prev_bev_clean,
        bev_roi_mask=bev_roi_mask, reduction=pollution_reduction,
    )
    residual = residual_attack_score_loss(residual_target_score).mean()
    return -alpha_pollution * pollution + beta_residual * residual


__all__ = [
    "build_bev_roi_mask",
    "prev_bev_pollution_loss",
    "residual_attack_score_loss",
    "temporal_loss",
]
