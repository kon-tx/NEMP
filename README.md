# NEMP 

基于 GNN + LDPC 的图像比特平面纠错实验代码。训练与测试分离，支持单卡和多卡 DDP。

## 环境依赖

```
Python 3.10+
torch (CUDA 版本)
numpy
matplotlib
Pillow
```

```bash
pip install torch numpy matplotlib pillow
```

## 目录约定

```
dataset/
  train/  val/  test/        # 各分区的 512x512 测试图，按文件名引用
  preprocessed/             # 预处理产物（H 矩阵、数据包）
outputs/
  <exp_name>/               # 每个实验一个目录，存权重与结果
```

预处理（首次或更换数据集时执行）：

```bash
python preprocess_data.py
```

`--use_preprocessed`（默认 True）：复用预处理好的 H 矩阵与 train/val 数据包，加快启动；为 False 则现场重算。

注意两处路径不一致：`preprocess_data.py` 默认写到 `dataset/preprocessed`，而 `ldpc_dataset.LDPC` 默认读取 `dataset/preprocessed_40`。缺失时程序会自动回退（`get_H(1536, 4096)` 重算 H、数据包重新生成），只是首次启动较慢；若要复用预处理结果，把 `LDPC(preprocessed_dir=...)` 改成 `dataset/preprocessed` 即可。

## 训练

单卡：

```bash
python a_train.py --exp_name exp_1536_4096_310 --epochs 50 --batch-size 4
```

多卡（DDP，`LOCAL_RANK` 由 torchrun 自动注入）：

```bash
torchrun --nproc_per_node=2 a_train.py --exp_name exp_1536_4096_310
torchrun --nproc_per_node=4 a_train.py --exp_name exp_1536_4096_310
```

### 常用参数（定义见 `settings.py`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--exp_name` | `exp_1536_4096_4567_unuse_getHcu` | 实验名，决定 `outputs/<exp_name>` 目录与权重路径 |
| `--epochs` | 50 | 训练轮数 |
| `--batch-size` | 4 | 每卡 batch size（总 batch = batch_size × 卡数） |
| `--test-batch-size` | 32 | 验证/测试每卡 batch size |
| `--lr` | 1e-4 | 学习率（多卡时建议乘以卡数） |
| `--nf` | 32 | 隐藏层特征数；LDPC baseline 固定用 1 |
| `--flip_prob` | `[0.04 ... 0.28]` | BSC 翻转概率列表 |
| `--tr_samples` / `--val_samples` | 1 / 1 | 每个 flip_prob 的训练/验证样本数 |
| `--test_samples_test` | `[1,1,1,1,1]` | 测试阶段每个 flip_prob 的样本数 |
| `--bursty_s_training` / `--bursty_p` | `[0, 5]` / 0.05 | 训练时突发噪声区间与概率 |
| `--dropout_rate` / `--l2_weight` | 0.1 / 1e-4 | 正则化 |
| `--patience` | 5 | 早停 patience（验证 loss 不降即计数） |
| `--inference_iter` | 60 | 最大推断迭代次数 |
| `--test_precision` | `good` | 测试采样强度：`good` / `best` / `best_0` / `best_1_5` / `best_3_5` / `small` / 其他=`debug` |
| `--resume_from` / `--resume_best` / `--fresh_train` | `''` / True / True | checkpoint 恢复控制；`fresh_train` 默认为 True，即强制从头训练 |
| `--no-cuda` | False | 禁用 CUDA，走 CPU |

训练产物：

- 最优权重：`outputs/<exp_name>/model_<mode>`（验证 loss 创新低时保存）
- 周期权重：`outputs/<exp_name>/model_<mode>_epoch<N>`（每 5 个 epoch 保存一次）

## 预训练权重说明

`outputs/` 下四个目录各存一份约 144 KB 的 `model_nemp`（`torch.save` 的 state_dict），区别在于「模型版本」与「训练所用校验矩阵 H」：

| 目录 | 模型版本 | 训练所用 H | 权重文件 |
|---|---|---|---|
| `outputs/exp_1536_4096_310` | 标准 NEMP | H1 | `model_nemp` |
| `outputs/exp_1536_4096_310_getHcu` | 标准 NEMP | H2 | `model_nemp` |
| `outputs/exp_1536_4096_4567_unuse` | 无增量更新版本 | H1 | `model_nemp` |
| `outputs/exp_1536_4096_4567_unuse_getHcu` | 无增量更新版本 | H2 | `model_nemp` |

命名规律：带 `_getHcu` 后缀的用 H2，不带的用 H1；`_unuse` 表示无增量更新版本。

两个 H 由不同脚本生成：

- H1 → `getH.py` 的 `get_H(m, n, ...)`
- H2 → `getHcu.py` 的 `get_H(...)`（带簇结构设计，当前默认使用）

`ldpc_dataset.py` 顶部通过切换 import 选择用哪一个（当前第 19 行启用 `from getHcu import get_H`，即 H2；第 18 行 `from getH import get_H` 为注释状态）。已生成的矩阵在 `dataset/preprocessed/H1_matrix.npy` 与 `H2_matrix.npy`。

测试时 `b_test.py` 第 191 行的 `exp_name_model` 必须与上面四个目录名之一完全一致，否则报 checkpoint 不存在；四行候选中当前生效的是 `exp_1536_4096_310`（即 H1 + 标准 NEMP），第 192–194 行为注释候选。

## 测试

```bash
python b_test.py
```

测试只用单卡（`b_test.py` 顶部将 `CUDA_VISIBLE_DEVICES` 固定为 `'0'`）。指定某个 epoch 的权重：

```bash
python b_test.py --test_epoch 20
```

注意：`b_test.py` 的 `main()` 里用硬编码的局部变量 `exp_name_model` 覆盖了 `args.exp_name`，**要换实验名请修改该行**（当前为 `exp_1536_4096_310_getHcu`），命令行 `--exp_name` 在测试阶段会被覆盖。

测试结果输出：

| 位置 | 内容 |
|---|---|
| `outputs/<exp_name>/<flip_prob>/<时间戳>.txt` | 每个 flip_prob 一个目录，JSON 格式的 BER（如 `{"ldpc": 0.0123, "nemp": 0.0089}`）及 LDPC 迭代次数 |
| `outputs/<exp_name>/figure.png` | BER 曲线图（x 轴 Flip Probability，y 轴对数刻度） |
| `outputs/reconstructions/` | 仅在 `RECONSTRUCT_IMAGES = True` 时生成的重构图像，文件名 `{图片名}_plane{平面号}_{模型名}.png` |

多次运行会累积多个时间戳 txt，`figure.png` 按目录内全部结果取平均后重绘。

## 训练 + 测试串联

```bash
python main.py
```

等价于先跑 `a_train.main()` 再跑 `b_test.main()`，适合单卡调试。

## mode 可选值

模型分支由 `model.py` 的 `mode` 决定：`ldpc` = 纯 LDPC 置信传播基线，`gnn` = FG-GNN 图神经网络译码，`nemp` = 本实验组模型（GNN 侧引入外部信息 intrinsic_info 与二维 Context 损失），未匹配则抛 `Mode xxx not recognized`。

当前 `a_train.py` 与 `b_test.py` 均硬编码 `for mode in ["nemp"]`，即实际只跑 `nemp`；`settings.py` 的 `--mode` 会在训练循环中被覆盖，仅作默认值保留。

## 常见问题

- **测试报 checkpoint 不存在**：`model_<mode>` 与 `outputs/<exp_name>` 必须对应，检查 `b_test.py` 中 `exp_name_model` 与实际训练目录是否一致。
- **多卡 OOM**：调小 `--batch-size`，`--lr` 相应按卡数放大。
- **早停过早触发**：`--patience` 调大。
- **想接着已有权重继续训练**：`--fresh_train` 与 `--resume_best` 在 `settings.py` 中默认都是 True，即默认从头训练。需把 `--fresh_train` 的 `default` 改为 False（或反注释为 `store_false`），才会走 `outputs/<exp_name>/model_<mode>` 或 `--resume_from` 指定路径的恢复逻辑。
*（内容由AI生成，仅供参考）*
*（内容由AI生成，仅供参考）*
