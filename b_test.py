"""
b_test.py - 测试脚本（单进程运行，无需 torchrun）

用法：
    python b_test.py
"""
from __future__ import print_function

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 指定用物理 GPU 2

import torch
import numpy as np
from PIL import Image
from ldpc_dataset import LDPC, batch_collate_fn
from model import HYBRID_MODEL, Baseline
from settings import args
import settings
import utils
from train_test import train, test
import postprocess as pp


# ===== 重构图像开关（可按需修改） =====
RECONSTRUCT_IMAGES = False
RECON_OUTPUT_DIR = "outputs/reconstructions"


def _save_model_reconstruction(model, dataset_test, flip_prob, model_name, bit_plane, device,
                               infer_iter=60, batch_size=64, image_stem="unknown"):
    # 仅取当前 flip_prob 对应样本（保持原始顺序）
    selected = []
    for sample in dataset_test.data:
        fp = float(sample[3][0])
        if abs(fp - float(flip_prob)) < 1e-6:
            selected.append(sample)

    if len(selected) == 0:
        print(f"[Recon] {model_name}: no samples for flip_prob={flip_prob}")
        return None

    # 回退：若未传入有效图片名，则从样本 meta 提取
    if (not image_stem) or (image_stem == "unknown"):
        s0 = selected[0]
        if len(s0) >= 6 and isinstance(s0[5], dict):
            image_stem = s0[5].get('image_stem', image_stem)

    gt_frames = np.stack([s[0] for s in selected], axis=0).astype(np.float32)
    s_frames = np.stack([s[1] for s in selected], axis=0).astype(np.float32)
    r_frames = np.stack([s[2] for s in selected], axis=0).astype(np.float32)
    p_frames = np.stack([s[4] for s in selected], axis=0).astype(np.float32)

    r_t = torch.from_numpy(r_frames).to(device)
    s_t = torch.from_numpy(s_frames).to(device)
    p_t = torch.from_numpy(p_frames).to(device)
    fp_t = torch.full((r_t.shape[0], 1), float(flip_prob), dtype=torch.float32, device=device)

    model.eval()
    out_bits = []
    with torch.no_grad():
        for st in range(0, r_t.shape[0], batch_size):
            ed = min(st + batch_size, r_t.shape[0])
            pred, _, _ = model(
                r_t[st:ed], fp_t[st:ed], s_t[st:ed],
                iterations=infer_iter, probs_init=p_t[st:ed]
            )
            pred2 = pred.reshape(-1, pred.shape[-1])
            out_bits.append((pred2 > 0.5).float().cpu().numpy().astype(np.uint8))

    pred_frames = np.concatenate(out_bits, axis=0)
    pred_bits = pred_frames.reshape(-1)

    # 512x512 固定测试图
    h = w = int(np.sqrt(pred_bits.size))
    if h * w != pred_bits.size:
        h, w = 512, pred_bits.size // 512

    rec_u8 = (pred_bits.reshape(h, w).astype(np.uint8) * 255)
    os.makedirs(RECON_OUTPUT_DIR, exist_ok=True)
    out_png = os.path.join(RECON_OUTPUT_DIR, f"{image_stem}_plane{bit_plane}_{model_name}.png")
    Image.fromarray(rec_u8).save(out_png, format="PNG")
    print(f"[Recon] saved: {out_png}")
    return out_png


def experiment_ldpc(args, exp_name_model, bursty_s, test_epoch=None):
    """
    测试 LDPC 模型（始终在单卡上运行）
    Args:
        args: 配置参数
        exp_name_model: 实验名称（用于定位 checkpoint 路径）
        bursty_s: 突发噪声参数
        test_epoch: 指定测试的 epoch，None 则使用最佳模型
    """
    flip_prob_arr = args.flip_prob
    device = args.device

    dataset_test = LDPC(
        partition="test",
        flip_prob=flip_prob_arr,
        n_samples=args.test_samples_test,
        bursty_s=[bursty_s],
        bursty_p=args.bursty_p,
        device=device,
        use_preprocessed=False,
    )
    loader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=args.test_batch_size,
        shuffle=False,
        collate_fn=batch_collate_fn,
    )
    H = dataset_test.H

    bers_dict = {}

    # LDPC baseline
    print(f'\nTesting LDPC:')
    ldpc = HYBRID_MODEL(
        1, dataset_test.edges, H, mode='ldpc',
        bursty_s_training=args.bursty_s_training[1],
        device=device,
    )
    ber_ldpc, _, iters = test(args, ldpc, device, loader_test)
    bers_dict['ldpc']      = ber_ldpc
    bers_dict['ldpc_iters'] = iters
    recon_image_stem = getattr(dataset_test, 'image_stem', 'unknown')
    if (not recon_image_stem) or (recon_image_stem == 'unknown'):
        if len(dataset_test.data) > 0 and len(dataset_test.data[0]) >= 6 and isinstance(dataset_test.data[0][5], dict):
            recon_image_stem = dataset_test.data[0][5].get('image_stem', 'unknown')

    # 重构 LDPC_CTX_2
    if RECONSTRUCT_IMAGES and len(flip_prob_arr) > 0:
        _save_model_reconstruction(
            ldpc,
            dataset_test,
            flip_prob=float(flip_prob_arr[0]),
            model_name="LDPC_CTX_2",
            bit_plane=getattr(dataset_test, 'bit_plane', -1),
            device=device,
            infer_iter=args.inference_iter,
            batch_size=args.test_batch_size,
            image_stem=recon_image_stem,
        )

    recon_image_stem = getattr(dataset_test, 'image_stem', 'unknown')
    # GNN / NEMP
    for mode in ["nemp"]:
        print(f'\nTesting {mode}:')
        grin = HYBRID_MODEL(args.nf, dataset_test.edges, H, mode=mode, device=device)

        if test_epoch is not None:
            model_path = f"outputs/{exp_name_model}/model_{mode}_epoch{test_epoch}"
            print(f"Loading model from epoch {test_epoch}: {model_path}")
        else:
            model_path = f"outputs/{exp_name_model}/model_{mode}"
            print(f"Loading best model: {model_path}")

        grin.load_model(path=model_path)

        berxprob_best, _, _ = test(args, grin, device, loader_test)
        bers_dict[mode] = berxprob_best

        # 重构 NEMP
        if RECONSTRUCT_IMAGES and len(flip_prob_arr) > 0:
            _save_model_reconstruction(
                grin,
                dataset_test,
                flip_prob=float(flip_prob_arr[0]),
                model_name="NEMP",
                bit_plane=getattr(dataset_test, 'bit_plane', -1),
                device=device,
                infer_iter=args.inference_iter,
                batch_size=args.test_batch_size,
                image_stem=recon_image_stem,
            )

    pp.save_ber(args, bers_dict, flip_prob_arr)


def main():
    print("###############\n### Testing ###\n###############")

    # 测试时强制使用单卡（不初始化 DDP）
    # 如果 settings.py 因 LOCAL_RANK 把 device 设到了某张卡，这里保持即可
    # 也可以手动指定：args.device = torch.device('cuda:0')

    utils.create_folders(args)


    exp_name_model = "exp_1536_4096_310"
    # exp_name_model = "exp_1536_4096_310_getHcu"
    # exp_name_model = "exp_1536_4096_4567_unuse"
    # exp_name_model = "exp_1536_4096_4567_unuse_getHcu"
    args.exp_name  = exp_name_model

    test_epoch = None
    if hasattr(args, 'test_epoch') and args.test_epoch is not None:
        test_epoch = args.test_epoch
        print(f"Testing model from epoch {test_epoch}")
    else:
        print("Testing best model")

    experiment_ldpc(args, exp_name_model, bursty_s=0, test_epoch=test_epoch)

    post = pp.Postprocessor(args.exp_name)
    post.generate_plot(args.log_scale)

    args.exp_name = exp_name_model


if __name__ == '__main__':
    main()