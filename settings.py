import argparse
import numpy as np
import os

""" Both """
parser = argparse.ArgumentParser(description='PyTorch LDPC DDP Training')
parser.add_argument('--exp_name', type=str, default='exp_1536_4096_4567_unuse_getHcu')
# parser.add_argument('--exp_name', type=str, default='exp_1536_4096_4567_1zuoyou')
parser.add_argument('--batch-size', type=int, default=4, metavar='N',
                    help='每张卡的batch size（总batch = batch_size * world_size）')
parser.add_argument('--test-batch-size', type=int, default=32, metavar='N',
                    help='测试时每张卡的batch size')
parser.add_argument('--tr_samples', type=int, default=1, metavar='N',
                    help='每个flip_prob的训练样本数')
parser.add_argument('--val_samples', type=int, default=1, metavar='N',
                    help='每个flip_prob的验证样本数')
parser.add_argument('--test_samples', type=int, default=1, metavar='N',
                    help='每个flip_prob的测试样本数')
parser.add_argument('--test_samples_test', default=[1, 1, 1, 1, 1], metavar='N',
                    help='测试阶段每个flip_prob的样本数')
parser.add_argument('--epochs', type=int, default=50, metavar='N',
                    help='训练轮数')
parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',
                    help='学习率（建议多卡时乘以卡数）')
parser.add_argument('--nf', type=int, default=32, metavar='LR',
                    help='每个隐藏层的特征数')
parser.add_argument('--momentum', type=float, default=0.5, metavar='M',
                    help='SGD动量')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='禁用CUDA训练')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='随机种子')
parser.add_argument('--mode', type=str, default='nemp', metavar='S',
                    help='nemp | gnn')
parser.add_argument('--log-interval', type=int, default=1, metavar='N')
parser.add_argument('--test_interval', type=int, default=1, metavar='N')
parser.add_argument('--epochs_decay', type=int, default=5, metavar='N')
parser.add_argument('--soft_labels', type=int, default=0, metavar='N',
                    help='标签是软标签还是离散标签')
parser.add_argument('--flip_prob', default=[0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28], metavar='N',
                     help='BSC信道翻转概率范围')
# parser.add_argument('--flip_prob', default=[0.2], metavar='N', help='BSC信道翻转概率范围')

parser.add_argument('--bursty_s_training', default=[0, 5], metavar='N',
                    help='训练时突发噪声区间')
parser.add_argument('--bursty_p', default=0.05, metavar='N',
                    help='突发噪声概率')
parser.add_argument('--bursty_s_arr_test', default=[0, 1, 2, 3, 4, 5], metavar='N',
                    help='测试时突发sigma的值')
parser.add_argument('--saturating_th', default=[3., 5.], metavar='N',
                    help='饱和阈值')
parser.add_argument('--inference_iter', type=int, default=60, metavar='N',
                    help='最大推断迭代次数')
parser.add_argument('--test_precision', type=str, default='good', metavar='N',
                    help='测试精度级别')
parser.add_argument('--log_scale', type=bool, default=True, metavar='N',
                    help='是否使用对数坐标')

# 正则化参数
parser.add_argument('--dropout_rate', type=float, default=0.1, metavar='DR',
                    help='dropout率')
parser.add_argument('--l2_weight', type=float, default=1e-4, metavar='L2',
                    help='L2正则化权重')
parser.add_argument('--patience', type=int, default=5, metavar='P',
                    help='早停patience')

# 学习率调度器
parser.add_argument('--use_scheduler', action='store_true', default=True,
                    help='使用学习率调度器')
parser.add_argument('--scheduler_patience', type=int, default=3, metavar='SP',
                    help='调度器patience')
parser.add_argument('--scheduler_factor', type=float, default=0.5, metavar='SF',
                    help='学习率缩减因子')
parser.add_argument('--scheduler_min_lr', type=float, default=1e-6, metavar='MLR',
                    help='最小学习率')

# context loss 超参数
parser.add_argument('--context_k', type=int, default=2, metavar='K',
                    help='context滑窗半径')
parser.add_argument('--context_loss_weight', type=float, default=0.01, metavar='W',
                    help='context loss权重')

# resume / checkpoint
parser.add_argument('--resume_from', type=str, default='', metavar='PATH',
                    help='从指定checkpoint恢复')
parser.add_argument('--resume_best', action='store_true', default=True,
                    help='从最佳模型恢复')
parser.add_argument('--fresh_train', action='store_true', default=True,
                    help='强制从头训练')

# 测试选项
parser.add_argument('--test_epoch', type=int, default=None, metavar='EPOCH',
                    help='指定测试epoch')

# 预处理数据
parser.add_argument('--use_preprocessed', action='store_true', default=True,
                    help='使用预处理H矩阵和滑窗数据')

# =========================================================
# DDP 多卡参数（由 torchrun 通过环境变量 LOCAL_RANK 自动注入）
# 不需要用户手动传入，保留此参数仅供兼容
# =========================================================
parser.add_argument('--local_rank', type=int, default=-1,
                    help='DDP本地rank（torchrun自动设置）')

args = parser.parse_args()

# =========================================================
# 设备设置
# DDP模式（torchrun启动）：LOCAL_RANK 由环境变量提供
# 单卡模式：直接使用 cuda:0
# =========================================================
import torch

_local_rank_env = int(os.environ.get('LOCAL_RANK', -1))
if _local_rank_env >= 0:
    # DDP 模式
    args.local_rank = _local_rank_env
    args.device = torch.device(f'cuda:{_local_rank_env}')
elif not args.no_cuda and torch.cuda.is_available():
    # 单卡模式
    args.device = torch.device('cuda:0')
else:
    args.device = torch.device('cpu')

# 只在 rank 0（或非DDP）打印信息，避免多进程重复输出
if _local_rank_env <= 0:
    print(f"[Settings] device={args.device}, local_rank={args.local_rank}")
    if torch.cuda.is_available():
        print(f"[Settings] 可用GPU数量: {torch.cuda.device_count()}")

# =========================================================
# test_samples_dict
# =========================================================
precision = args.test_precision

if precision == "best":
    test_samples_dict = {
        0.02: [300, 1000, 1000, 3000, 20000],
        0.03: [200, 1000, 1000, 1000, 2000],
        0.04: [200, 1000, 1000, 1000, 1000],
        0.05: [200, 1000, 1000, 1000, 1000],
        0.06: [200, 1000, 1000, 1000, 1000],
        0.07: [200, 1000, 1000, 1000, 1000],
    }
elif precision == "best_0":
    test_samples_dict = {
        0.02: [300, 400, 1000, 3000, 20000],
        0.03: [1, 1, 1, 1, 1],
        0.04: [1, 1, 1, 1, 1],
        0.05: [1, 1, 1, 1, 1],
        0.06: [1, 1, 1, 1, 1],
        0.07: [1, 1, 1, 1, 1],
    }
elif precision == "best_1_5":
    test_samples_dict = {
        0.02: [1, 1, 1, 1, 1],
        0.03: [200, 300, 500, 1000, 2000],
        0.04: [200, 200, 300, 500, 1000],
        0.05: [200, 200, 500, 500, 600],
        0.06: [200, 200, 500, 500, 600],
        0.07: [200, 200, 500, 500, 600],
    }
elif precision == "best_3_5":
    test_samples_dict = {
        0.02: [1, 1, 1, 1, 1],
        0.03: [1, 1, 1, 1, 1],
        0.04: [1, 1, 1, 1, 1],
        0.05: [200, 200, 500, 500, 600],
        0.06: [200, 200, 500, 500, 600],
        0.07: [200, 200, 500, 500, 600],
    }
elif precision == "good":
    test_samples_dict = {
        0.01: [100, 200, 200, 1000, 10000],
        0.02: [100, 200, 200, 1000, 10000],
        0.03: [100, 100, 200, 1000, 2000],
        0.04: [100, 100, 200, 500, 1000],
        0.05: [100, 100, 200, 500, 500],
        0.06: [100, 100, 100, 500, 500],
        0.07: [100, 100, 100, 500, 500],
        0.08: [100, 100, 100, 500, 500],
        0.09: [100, 100, 100, 500, 500],
        0.10: [100, 100, 100, 500, 500],
    }
elif precision == "small":
    test_samples_dict = {
        0.01: [20, 50, 100, 400, 500],
        0.02: [20, 50, 100, 400, 500],
        0.03: [20, 50, 60, 200, 300],
        0.04: [20, 20, 50, 100, 200],
        0.05: [20, 20, 50, 80, 150],
        0.06: [20, 20, 50, 50, 100],
        0.07: [20, 20, 50, 50, 100],
        0.08: [20, 20, 50, 50, 100],
        0.09: [20, 20, 50, 50, 100],
        0.10: [20, 20, 50, 50, 100],
    }
else:  # debug
    _debug_samples = [1] * 10
    test_samples_dict = {k: _debug_samples for k in
                         [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]}