"""
a_train.py - 支持DDP多卡训练

启动方式：
  torchrun --nproc_per_node=2 a_train.py   # 2卡
  torchrun --nproc_per_node=4 a_train.py   # 4卡
  python a_train.py                         # 单卡

验证策略：
  - 训练集：DistributedSampler，4卡各拿不同子集，真正并行加速
  - 验证集：普通 DataLoader（不分片），每张卡都跑完整验证集
  - 早停判断：rank0 用自己的完整验证结果决策，无需 AllReduce
  - 日志/保存：只有 rank0 打印和保存，其他进程静默
"""
from __future__ import print_function

import os
import gc

import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ldpc_dataset import LDPC, batch_collate_fn
from model import HYBRID_MODEL, Baseline
from settings import args
import utils
import postprocess as pp
from train_test import train, test


# =========================================================
# DDP 工具函数
# =========================================================

def is_ddp_available():
    return int(os.environ.get('LOCAL_RANK', -1)) >= 0


def setup_ddp():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    args.device = torch.device(f'cuda:{local_rank}')
    return local_rank


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def get_rank():
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size():
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def is_main_process():
    return get_rank() == 0


# =========================================================
# 主训练逻辑
# =========================================================

def experiment_ldpc(flip_prob_arr, local_rank, use_ddp):
    device = args.device

    # --------------------------------------------------
    # 1. 构建数据集
    # --------------------------------------------------
    dataset_train = LDPC(
        partition="train",
        flip_prob=flip_prob_arr,
        n_samples=args.tr_samples,
        infinite_stream=False,
        bursty_s=args.bursty_s_training,
        bursty_p=args.bursty_p,
        device=device,
        use_preprocessed=args.use_preprocessed,
    )
    H = dataset_train.H

    import settings as _settings
    val_samples_config = []
    for fp in flip_prob_arr:
        if fp in _settings.test_samples_dict:
            val_samples_config.append(_settings.test_samples_dict[fp][0])
        else:
            val_samples_config.append(args.val_samples)

    dataset_val = LDPC(
        partition="val",
        flip_prob=flip_prob_arr,
        H=H,
        n_samples=val_samples_config,
        bursty_s=args.bursty_s_training,
        bursty_p=args.bursty_p,
        device=device,
        use_preprocessed=args.use_preprocessed,
    )

    # --------------------------------------------------
    # 2. 构建 DataLoader
    #
    # 训练集：DistributedSampler → 4卡各拿不同数据，真正加速
    # 验证集：普通 DataLoader（完整数据集）→ 每张卡都跑全量，
    #         结果一致，rank0 用于早停决策，其他进程静默
    # --------------------------------------------------
    if use_ddp:
        train_sampler = DistributedSampler(
            dataset_train,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=True,
            drop_last=True,
        )
        loader_train = DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            sampler=train_sampler,
            collate_fn=batch_collate_fn,
            num_workers=0,
            pin_memory=True,
        )
    else:
        loader_train = DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=batch_collate_fn,
        )

    # 验证集：所有进程都用相同的完整验证集（不用 DistributedSampler）
    loader_val = DataLoader(
        dataset_val,
        batch_size=args.test_batch_size,
        shuffle=False,
        collate_fn=batch_collate_fn,
        num_workers=0,
        pin_memory=True if use_ddp else False,
    )

    # --------------------------------------------------
    # 3. 模型构建、DDP 包装
    # --------------------------------------------------
    for mode in ["nemp"]:
        if is_main_process():
            print(f'\n[Rank 0] Building model: {mode}')
        args.mode = mode

        grin = HYBRID_MODEL(
            args.nf,
            dataset_train.edges,
            H,
            mode=args.mode,
            dropout_rate=args.dropout_rate,
            device=device,
        )

        if use_ddp:
            grin_ddp = DDP(
                grin,
                device_ids=[local_rank],
                output_device=local_rank,
                # find_unused_parameters=True,
            )
        else:
            grin_ddp = grin

        # --------------------------------------------------
        # 4. 优化器 & 调度器
        # --------------------------------------------------
        optimizer = optim.Adam(grin_ddp.parameters(), lr=args.lr)

        scheduler = None
        if args.use_scheduler:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=args.scheduler_factor,
                patience=args.scheduler_patience,
                min_lr=args.scheduler_min_lr,
            )
            if is_main_process():
                print(f"学习率调度器: patience={args.scheduler_patience}, "
                      f"factor={args.scheduler_factor}, min_lr={args.scheduler_min_lr}")

        # --------------------------------------------------
        # 5. 恢复 checkpoint
        # --------------------------------------------------
        if not args.fresh_train:
            ckpt_path = None
            if args.resume_from:
                ckpt_path = args.resume_from
            elif args.resume_best:
                ckpt_path = os.path.join("outputs", args.exp_name, f"model_{args.mode}")

            if ckpt_path and os.path.exists(ckpt_path):
                try:
                    state = torch.load(ckpt_path, map_location=device)
                    raw_model = grin_ddp.module if use_ddp else grin_ddp
                    raw_model.load_state_dict(state)
                    if is_main_process():
                        print(f"[Resume] Loaded weights from: {ckpt_path}")
                except Exception as e:
                    if is_main_process():
                        print(f"[Resume] Failed to load checkpoint {ckpt_path}: {e}")
            elif ckpt_path:
                if is_main_process():
                    print(f"[Resume] Checkpoint not found: {ckpt_path}")

        # --------------------------------------------------
        # 6. 训练循环
        # --------------------------------------------------
        raw_model = grin_ddp.module if use_ddp else grin_ddp

        # 初始验证：只在 rank0 打印，但所有进程都参与计算
        # （验证集完整，结果一致，只需 rank0 决策）
        if is_main_process():
            print(f'\n初始验证（基准 loss）:')
        _, val_loss_best, _ = test(args, raw_model, device, loader_val)

        best_epoch      = 0
        patience_counter = 0
        patience        = args.patience

        if is_main_process():
            print(f'\nTraining {mode} | world_size={get_world_size()}')

        for epoch in range(args.epochs):
            # 训练集每个 epoch 必须调用 set_epoch
            if use_ddp and isinstance(loader_train.sampler, DistributedSampler):
                loader_train.sampler.set_epoch(epoch)

            # 训练一个 epoch（所有进程并行）
            train(args, grin_ddp, device, loader_train, optimizer, epoch)

            if epoch % args.test_interval == 0:
                # 验证：所有进程都跑完整验证集，结果一致
                # 只有 rank0 打印、做早停判断、保存模型
                _, avg_val_loss, iters = test(args, raw_model, device, loader_val)

                if is_main_process():
                    if scheduler is not None:
                        scheduler.step(avg_val_loss)
                        current_lr = optimizer.param_groups[0]['lr']
                        print(f'当前学习率: {current_lr:.2e}')

                    if avg_val_loss < val_loss_best:
                        val_loss_best    = avg_val_loss
                        best_epoch       = epoch
                        patience_counter = 0
                        raw_model.save_model(
                            "outputs/%s/model_%s" % (args.exp_name, args.mode)
                        )
                    else:
                        patience_counter += 1

                    print('BEST EPOCH %d \t Best loss %.4f \t Patience: %d/%d' % (
                        best_epoch, val_loss_best, patience_counter, patience))

                # 广播 patience_counter 给所有进程，统一早停
                if use_ddp:
                    patience_tensor = torch.tensor(patience_counter, device=device)
                    dist.broadcast(patience_tensor, src=0)
                    patience_counter = int(patience_tensor.item())

                if patience_counter >= patience:
                    if is_main_process():
                        print(f'Early stopping at epoch {epoch}')
                    break

                if is_main_process() and epoch % 5 == 0:
                    raw_model.save_model(
                        "outputs/%s/model_%s_epoch%s" % (args.exp_name, args.mode, epoch)
                    )

            # 每 epoch 末尾清理内存
            for var in ['iters', 'avg_val_loss']:
                try:
                    del var
                except Exception:
                    pass
            gc.collect()
            torch.cuda.empty_cache()

        del grin_ddp, grin
        gc.collect()
        torch.cuda.empty_cache()


def main():
    use_ddp = is_ddp_available()
    if use_ddp:
        local_rank = setup_ddp()
        if is_main_process():
            print(f"[DDP] 已初始化，world_size={get_world_size()}")
    else:
        local_rank = 0
        if is_main_process():
            print("[Single GPU] 单卡模式，device=%s" % args.device)

    seed = args.seed + get_rank()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    utils.create_folders(args)

    if not isinstance(args.flip_prob, list):
        flip_prob_arr = [float(args.flip_prob)]
    else:
        flip_prob_arr = [float(p) for p in args.flip_prob]

    try:
        experiment_ldpc(flip_prob_arr, local_rank, use_ddp)
    finally:
        cleanup_ddp()


if __name__ == '__main__':
    main()