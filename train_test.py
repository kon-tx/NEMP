"""
train_test.py

- batch 格式：5 元素 (v_gt, s_gt, r, flip_prob, probs_slice)，无 meta
- 图片固定 512×512，context_loss 使用固定 width=512
- 修复 batch_size=1 时 squeeze 导致 n 维度丢失的 bug
"""
import torch
import torch.nn.functional as F
import numpy as np
import losses
import utils
from context_loss import compute_context_loss

# 图片固定宽度，用于 2d context loss reshape
IMG_WIDTH = 512


def train(args, model, device, train_loader, optimizer, epoch):
    """
    训练一个 epoch。
    model 可以是 DDP 包装后的模型，也可以是原始模型。
    DDP 会在 loss.backward() 时自动做梯度 AllReduce。
    """
    model.train()

    for batch_idx, batch in enumerate(train_loader):
        # 5 元素解包
        if isinstance(batch, (tuple, list)) and len(batch) == 5:
            v_gt, s_gt, r, flip_prob, probs_slice = batch
        else:
            # 兼容旧版单样本列表格式
            batch       = [e[0] for e in batch]
            v_gt, s_gt, r, flip_prob, probs_slice = batch

        v_gt        = v_gt.to(device)
        s_gt        = s_gt.to(device)
        r           = r.to(device)
        flip_prob   = flip_prob.to(device)
        probs_slice = probs_slice.to(device)

        optimizer.zero_grad(set_to_none=True)

        d_pred, _, reg = model(r, flip_prob, s_gt,
                               iterations=args.inference_iter,
                               probs_init=probs_slice)

        # L2 正则化
        l2_loss = torch.tensor(0.0, device=device)
        for param in model.parameters():
            l2_loss = l2_loss + torch.norm(param, p=2)
        l2_weight = args.l2_weight

        context_k = getattr(train_loader.dataset, 'context_k',
                            getattr(args, 'context_k', 2))

        # ----------------------------------------------------------------
        # 统一把 d_pred 整理成 [B, n] 形状
        # 模型批量输出是 [B, 1, n]，单样本输出是 [1, n] 或 [n]
        # 用 reshape(-1, d_pred.shape[-1]) 而非 squeeze，避免 B=1 时维度丢失
        # ----------------------------------------------------------------
        d_pred_2d = d_pred.reshape(-1, d_pred.shape[-1])   # [B, n]
        batch_size = d_pred_2d.shape[0]

        d_pred_clamped = torch.clamp(d_pred_2d, 1e-6, 1 - 1e-6)  # [B, n]

        # v_gt 对齐到 [B, n]
        if v_gt.dim() == 1:
            v_gt = v_gt.unsqueeze(0)            # [1, n]
        v_gt_clamped = torch.clamp(v_gt, 0.0, 1.0)

        loss_main = F.binary_cross_entropy(d_pred_clamped, v_gt_clamped)

        # probs_slice 对齐到 [B, n]
        if probs_slice.dim() == 1:
            probs_slice = probs_slice.unsqueeze(0)
        probs_clean  = torch.nan_to_num(probs_slice, nan=0.5)
        target_probs = torch.clamp(probs_clean, 1e-6, 1 - 1e-6)   # [B, n]

        # flip_prob 对齐到 [B]
        fp_1d = flip_prob.reshape(-1)   # [B]

        # context loss：固定 width=512
        context_term = compute_context_loss(
            d_pred_clamped, target_probs, fp_1d,
            context_k=context_k, device=device,
            context_type="cross2d",
            width=IMG_WIDTH,
        )

        # ── 策略A：保守性约束 loss ────────────────────────────────
        # model._conservative_loss 在 _forward_nemp_batch 里累积
        # polar × |correction|，训练模型在 BP 好时少修正,迭代10次为0.05，迭代60为0.008
        conservative_weight = getattr(args, 'conservative_weight', 0.008)
        raw_model = model.module if hasattr(model, 'module') else model
        conservative_loss = getattr(raw_model, '_conservative_loss',
                                    torch.tensor(0.0, device=device))

        # ── 策略B：flip_prob 加权 loss ────────────────────────────
        # 低噪声样本（flip 小）权重更大，迫使模型重视低噪声区间的准确性
        # weight = 1 / (flip_mean + 0.05)，归一化使均值为1
        flip_mean = fp_1d.mean()
        flip_weight = 1.0 / (flip_mean + 0.05)
        flip_weight = flip_weight / (1.0 / (0.16 + 0.05))  # 以 flip=0.16 为基准归一化

        loss = (flip_weight * loss_main
                + getattr(args, 'context_loss_weight', 0.01) * context_term
                + reg
                + l2_weight * l2_loss
                + conservative_weight * conservative_loss)

        loss.backward()
        optimizer.step()

        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tBatch: {}'.format(
                epoch,
                batch_idx * batch_size,
                len(train_loader.dataset),
                100. * batch_idx / len(train_loader),
                loss.item(),
                batch_size,
            ))



def test(args, model, device, loader, shift_prob=0):
    """
    验证 / 测试。
    model 应传入原始（unwrapped）模型，避免 DDP 的额外同步开销。
    """
    model.eval()
    lossxprob  = {}
    berxprob   = {}
    itersxprob = {}

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # 5 元素解包
            if isinstance(batch, (tuple, list)) and len(batch) == 5:
                m_gt, s_gt, r, flip_prob, probs_slice = batch
            else:
                batch = [e[0] for e in batch]
                m_gt, s_gt, r, flip_prob, probs_slice = batch

            m_gt        = m_gt.to(device)
            s_gt        = s_gt.to(device)
            r           = r.to(device)
            flip_prob   = flip_prob.to(device)
            probs_slice = probs_slice.to(device)

            flip_prob_values = flip_prob.reshape(-1).cpu().numpy()  # [B]

            s_pred, iters, _ = model(r, flip_prob + shift_prob, s_gt,
                                     iterations=args.inference_iter,
                                     probs_init=probs_slice)

            # 统一整理成 [B, n]，避免 squeeze 丢维度
            s_pred_2d  = s_pred.reshape(-1, s_pred.shape[-1])   # [B, n]
            batch_size = s_pred_2d.shape[0]

            context_k = getattr(loader.dataset, 'context_k',
                                getattr(args, 'context_k', 2))

            # probs_slice 对齐到 [B, n]
            if probs_slice.dim() == 1:
                probs_slice = probs_slice.unsqueeze(0)

            for b in range(batch_size):
                fp_round = round(float(flip_prob_values[b]), 5)
                if fp_round not in lossxprob:
                    lossxprob[fp_round]  = []
                    berxprob[fp_round]   = []
                    itersxprob[fp_round] = []

                sp_b  = torch.clamp(s_pred_2d[b], 1e-6, 1 - 1e-6)   # [n]
                gt_b  = torch.clamp(m_gt[b] if m_gt.dim() > 1 else m_gt, 0.0, 1.0)

                tgt_b = torch.clamp(
                    torch.nan_to_num(probs_slice[b], nan=0.5), 1e-6, 1 - 1e-6
                )   # [n]

                # context loss：固定 width=512，单样本包成 [1, n]
                ctx_b = compute_context_loss(
                    sp_b.unsqueeze(0), tgt_b.unsqueeze(0),
                    flip_prob.reshape(-1)[b:b+1],
                    context_k=context_k, device=device,
                    context_type="cross2d",
                    width=IMG_WIDTH,
                )

                loss = (F.binary_cross_entropy(sp_b, gt_b)
                        + getattr(args, 'context_loss_weight', 0.1) * ctx_b)

                pred_binary = (sp_b > 0.5).float()
                acc = losses.ber(pred_binary, gt_b)

                lossxprob[fp_round].append(loss.item())
                berxprob[fp_round].append(acc.item())
                itersxprob[fp_round].append(iters)


            if batch_idx % (max(int(len(loader) / 50), 1)) == 0 or batch_idx == len(loader) - 1:
                utils.printProgressBar(
                    batch_idx + 1, len(loader),
                    prefix='Testing progress:', suffix='Complete', length=50,
                )

    # 汇总各 flip_prob 的平均值
    total_loss    = 0.0
    total_acc     = 0.0
    total_samples = 0

    for fp in lossxprob:
        n = len(lossxprob[fp])
        lossxprob[fp]  = float(np.mean(lossxprob[fp]))
        berxprob[fp]   = float(np.mean(berxprob[fp]))
        itersxprob[fp] = float(np.mean(itersxprob[fp]))
        total_loss    += lossxprob[fp] * n
        total_acc     += berxprob[fp]  * n
        total_samples += n

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    avg_ber  = total_acc  / total_samples if total_samples > 0 else 0.0

    def print_bsc_bers(flip_prob_arr, bers):
        if isinstance(bers, dict):
            bers_list = []
            for key in flip_prob_arr:
                key_r = round(float(key), 5)
                if key_r in bers:
                    bers_list.append(bers[key_r])
                else:
                    closest = min(bers.keys(), key=lambda x: abs(x - float(key)))
                    bers_list.append(bers[closest])
            bers = bers_list
        flip_str = "Flip Prob"
        ber_str  = "BERs     "
        for _ in flip_prob_arr:
            flip_str += " \t %.3f"
            ber_str  += " \t %.4f"
        print(flip_str % tuple(float(x) for x in flip_prob_arr))
        print(ber_str  % tuple(bers))

    print_bsc_bers(loader.dataset.flip_prob, berxprob)
    print('%s Loss: %.6f \t BER: %.6f' % (loader.dataset.partition, avg_loss, avg_ber))

    return berxprob, avg_loss, itersxprob
