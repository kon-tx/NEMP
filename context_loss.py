"""
context_loss.py

所有图片统一 512×512，码字长度 n=4096。
二维十字上下文损失直接用固定 width=512，无需 meta 参数。

对外接口（唯一改动：移除了 meta_hw_start 参数）：
    compute_context_loss(pred_probs, target_probs, flip_prob,
                         context_k=2, device=None,
                         context_type="1d", width=None)
"""
import torch
import torch.nn.functional as F
import numpy as np

# 图片固定尺寸
IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512


def _as_grid(x, width: int):
    """
    将 [B, N] reshape 为 [B, H_grid, W]（W=width）。
    要求 N % width == 0。
    """
    if x.dim() != 2:
        raise ValueError(f"期望输入为 [batch, n]，但得到 shape={tuple(x.shape)}")
    b, n = x.shape
    if width <= 0 or (n % width) != 0:
        raise ValueError(
            f"无法按 width={width} reshape：n={n} 不可整除或 width 非法"
        )
    h = n // width
    return x.view(b, h, width)


def compute_cross_context_loss_2d(pred_probs, target_probs, width=IMAGE_WIDTH, device=None):
    """
    二维"十字上下文"(上/下/左/右) 的 context 损失。

    输入:
        pred_probs   : [B, n]  预测概率
        target_probs : [B, n]  目标概率（可含 NaN 边界标记）
        width        : int     图片宽度，默认 512（固定）
        device       : torch.device

    说明:
        将 [B, n] reshape 为 [B, h_grid, width]，
        仅对内部像素（非边界行列）计算上下左右4邻域的 MSE 损失，
        NaN 位置自动忽略。
    """
    if device is None:
        device = pred_probs.device

    pred_g = _as_grid(pred_probs, width)   # [B, h_grid, W]
    tgt_g  = _as_grid(target_probs, width) # [B, h_grid, W]

    if pred_g.shape != tgt_g.shape:
        raise ValueError(
            f"pred/target shape 不一致: {tuple(pred_g.shape)} vs {tuple(tgt_g.shape)}"
        )

    # 内部区域（去掉最外一圈）
    pc = pred_g[:, 1:-1, 1:-1]
    pu = pred_g[:, 0:-2, 1:-1]
    pd = pred_g[:, 2:,   1:-1]
    pl = pred_g[:, 1:-1, 0:-2]
    pr = pred_g[:, 1:-1, 2:]

    tc = tgt_g[:, 1:-1, 1:-1]
    tu = tgt_g[:, 0:-2, 1:-1]
    td = tgt_g[:, 2:,   1:-1]
    tl = tgt_g[:, 1:-1, 0:-2]
    tr = tgt_g[:, 1:-1, 2:]

    # 忽略任何 target 为 NaN 的位置（包含边界标记）
    valid = (torch.isfinite(tc) & torch.isfinite(tu) &
             torch.isfinite(td) & torch.isfinite(tl) & torch.isfinite(tr))
    if not valid.any():
        return torch.tensor(0.0, device=device)

    pred_stack = torch.stack([pc, pu, pd, pl, pr], dim=-1)  # [B, h', w', 5]
    tgt_stack  = torch.stack([tc, tu, td, tl, tr], dim=-1)

    diff2 = (pred_stack - tgt_stack) ** 2
    return diff2[valid].mean()


def compute_context_loss(pred_probs, target_probs, flip_prob,
                         context_k=2, device=None,
                         context_type="1d", width=None):
    """
    计算 context 损失。

    参数:
        pred_probs   : [B, n]  预测概率
        target_probs : [B, n]  目标概率
        flip_prob    : [B] 或标量  翻转概率（1d 路径用到）
        context_k    : int     1d 滑窗半径
        device       : torch.device
        context_type : "1d" | "2d"/"cross2d"/"cross_2d"/"grid"
        width        : int     二维路径的图片宽度，None 时使用 IMAGE_WIDTH=512

    返回:
        context_loss : scalar tensor
    """
    if device is None:
        device = pred_probs.device

    # ---- 二维十字上下文 ----
    if context_type.lower() in ["2d", "cross2d", "cross_2d", "grid"]:
        # 使用固定宽度 512；调用方也可通过 width 参数覆盖
        w = width if width is not None else IMAGE_WIDTH
        return compute_cross_context_loss_2d(
            pred_probs, target_probs, width=w, device=device
        )

    # ---- 一维滑窗上下文 ----
    batch_size, n = pred_probs.shape
    total_context_loss = 0.0
    valid_samples = 0

    for b in range(batch_size):
        pred_b   = pred_probs[b]   # [n]
        target_b = target_probs[b] # [n]

        sample_context_loss = 0.0
        valid_positions = 0

        for i in range(context_k, n - context_k):
            pred_window   = pred_b[i - context_k: i + context_k + 1]
            target_window = target_b[i - context_k: i + context_k + 1]
            window_loss   = F.mse_loss(pred_window, target_window)
            sample_context_loss += window_loss
            valid_positions += 1

        if valid_positions > 0:
            total_context_loss += sample_context_loss / valid_positions
            valid_samples += 1

    if valid_samples > 0:
        return total_context_loss / valid_samples
    return torch.tensor(0.0, device=device)


def compute_adaptive_context_loss(pred_probs, target_probs, flip_prob,
                                  context_k=2, device=None):
    """自适应 context 损失（1d，根据翻转概率调整权重）"""
    if device is None:
        device = pred_probs.device

    batch_size, n = pred_probs.shape
    total_context_loss = 0.0
    total_weight = 0.0

    for b in range(batch_size):
        pred_b  = pred_probs[b]
        target_b = target_probs[b]
        flip_p  = flip_prob[b] if flip_prob.dim() > 0 else flip_prob
        adaptive_weight = 1.0 + flip_p * 5.0

        sample_context_loss = 0.0
        valid_positions = 0

        for i in range(context_k, n - context_k):
            pred_w   = pred_b[i - context_k: i + context_k + 1]
            target_w = target_b[i - context_k: i + context_k + 1]
            sample_context_loss += F.mse_loss(pred_w, target_w)
            valid_positions += 1

        if valid_positions > 0:
            total_context_loss += (sample_context_loss / valid_positions) * adaptive_weight
            total_weight += adaptive_weight

    if total_weight > 0:
        return total_context_loss / total_weight
    return torch.tensor(0.0, device=device)


def compute_context_loss_advanced(pred_probs, target_probs, flip_prob,
                                  context_k=2, device=None):
    """高级 context 损失（MSE + KL 组合，1d）"""
    if device is None:
        device = pred_probs.device

    batch_size, n = pred_probs.shape
    total_context_loss = 0.0
    valid_samples = 0

    for b in range(batch_size):
        pred_b   = pred_probs[b]
        target_b = target_probs[b]

        sample_context_loss = 0.0
        valid_positions = 0

        for i in range(context_k, n - context_k):
            pred_w   = pred_b[i - context_k: i + context_k + 1]
            target_w = target_b[i - context_k: i + context_k + 1]

            mse_loss = F.mse_loss(pred_w, target_w)
            pred_c   = torch.clamp(pred_w,   1e-6, 1 - 1e-6)
            target_c = torch.clamp(target_w, 1e-6, 1 - 1e-6)
            kl_loss  = F.kl_div(torch.log(pred_c), target_c, reduction='batchmean')

            sample_context_loss += mse_loss + 0.1 * kl_loss
            valid_positions += 1

        if valid_positions > 0:
            total_context_loss += sample_context_loss / valid_positions
            valid_samples += 1

    if valid_samples > 0:
        return total_context_loss / valid_samples
    return torch.tensor(0.0, device=device)


# ---- 测试 ----
def test_context_loss():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, n   = 2, IMAGE_WIDTH * IMAGE_HEIGHT   # 2 × (512×512)

    pred_probs   = torch.rand(B, n, device=device)
    target_probs = torch.rand(B, n, device=device)
    flip_prob    = torch.tensor([0.1, 0.2], device=device)

    loss_2d = compute_context_loss(
        pred_probs, target_probs, flip_prob,
        context_type="cross2d", device=device
    )
    print(f"2D cross context loss (fixed 512): {loss_2d.item():.6f}")

    # 小尺寸1d测试
    pred_small   = torch.rand(B, 20, device=device)
    target_small = torch.rand(B, 20, device=device)
    loss_1d = compute_context_loss(
        pred_small, target_small, flip_prob,
        context_type="1d", device=device
    )
    print(f"1D context loss: {loss_1d.item():.6f}")


if __name__ == "__main__":
    test_context_loss()