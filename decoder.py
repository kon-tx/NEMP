import numpy as np
import warnings
import time
import torch
from collections import defaultdict


def bitsandnodes(H):
    """
    构建变量节点和校验节点的邻接关系
    返回格式与pyldpc.utils.bitsandnodes兼容
    """
    m, n = H.shape
    bits = []
    nodes = []

    # 构建bits: 每个校验节点连接的变量节点列表
    for i in range(m):
        connected_vars = [j for j in range(n) if H[i, j] == 1]
        bits.append(connected_vars)

    # 构建nodes: 每个变量节点连接的校验节点列表
    for j in range(n):
        connected_checks = [i for i in range(m) if H[i, j] == 1]
        nodes.append(connected_checks)

    # 直接返回Python列表，避免numpy.object_类型问题
    return bits, nodes


def compute_initial_probs_with_context(r, frame, n, k, flip_prob):
    """
    正确的滑窗概率计算算法
    根据数学推导：P(X_i|Y_i,U) = P(X_i,Y_i,U) / P(Y_i,U)
    其中 P(X_i,Y_i,U) = P(X_i,U) ⊙ Π_{y_i}
    而 P(X_i,U) = (Π^T)^(-1) * P(Y_i,U)

    参数：
    r: 接收比特序列 (0/1)
    frame: 帧数
    n: 每帧比特数
    k: 滑窗半径
    flip_prob: BSC信道翻转概率

    返回：
    probs: shape (frame, n) 的后验概率 P(X_i=1|Y_i,U)
    """
    r = r.astype(int)
    L = len(r)

    # 1. 滑窗统计 P(Y_i,U)
    context_count = defaultdict(lambda: [0, 0])  # u: [y_i=0次数, y_i=1次数]
    for i in range(k, L - k):
        left_context = tuple(r[i - k:i])
        right_context = tuple(r[i + 1:i + k + 1])
        u = left_context + right_context
        y_i = int(r[i])
        context_count[u][y_i] += 1

    # 2. 计算每个上下文的 P(Y_i,U)
    p_y_u = {}
    for u, counts in context_count.items():
        total = counts[0] + counts[1]
        if total == 0:
            p_y_u[u] = [0.5, 0.5]
        else:
            p_y_u[u] = [counts[0] / total, counts[1] / total]

    # 3. BSC信道转移矩阵
    p = flip_prob
    Pi = np.array([[1 - p, p], [p, 1 - p]])  # shape (2,2)
    Pi_T_inv = np.linalg.inv(Pi.T)

    # 4. 计算每个上下文的 P(X_i,U)
    p_x_u = {}
    for u, pyu in p_y_u.items():
        # P(X_i,U) = (Π^T)^(-1) * P(Y_i,U)
        pyu_vec = np.array(pyu).reshape(2, 1)
        pxu_vec = Pi_T_inv @ pyu_vec
        pxu_vec = np.clip(pxu_vec, 0, 1)
        pxu_vec /= pxu_vec.sum()  # 归一化
        p_x_u[u] = pxu_vec.flatten()

    # 5. 计算每个位置的 P(X_i|Y_i,U)
    probs = np.zeros(L)
    for i in range(L):
        if i < k or i >= L - k:
            # 边界位置标记为NaN，便于下游判定“无滑窗概率”
            probs[i] = np.nan
        else:
            # 非边界位置，使用滑窗上下文
            left_context = tuple(r[i - k:i])
            right_context = tuple(r[i + 1:i + k + 1])
            u = left_context + right_context
            y_i = int(r[i])

            if u in p_x_u:
                # P(X_i,U)
                pxu = p_x_u[u]
                # Π_{y_i} - BSC信道转移矩阵的第y_i列
                Pi_yi = Pi[:, y_i]
                # P(X_i,Y_i,U) = P(X_i,U) ⊙ Π_{y_i}
                joint_prob = pxu * Pi_yi
                # 归一化得到 P(X_i|Y_i,U)
                joint_prob /= joint_prob.sum()
                probs[i] = joint_prob[1]  # P(X_i=1|Y_i,U)
            else:
                # 如果上下文未在统计中出现，使用默认值
                probs[i] = 0.5

    # 6. reshape回原始形状
    probs = probs.reshape((frame, n))
    # 处理NaN值
    probs = np.where(np.isnan(probs), 0.5, probs)
    probs = np.clip(probs, 1e-4, 1 - 1e-4)
    return probs


def _compute_p_x_u_from_counts(context_count, Pi_T_inv):
    """
    公共子函数：从统计字典 context_count 计算 p_x_u 字典。
    context_count: { u_tuple: [count_y0, count_y1] }
    Pi_T_inv:      (Pi^T)^{-1}，形状 (2,2)
    返回: { u_tuple: np.array([p(X=0|U), p(X=1|U)]) }
    """
    p_x_u = {}
    for u, counts in context_count.items():
        total = counts[0] + counts[1]
        if total == 0:
            pyu = np.array([0.5, 0.5], dtype=np.float64)
        else:
            pyu = np.array([counts[0] / total, counts[1] / total], dtype=np.float64)
        pxu = Pi_T_inv @ pyu.reshape(2, 1)
        pxu = np.clip(pxu, 0, 1).flatten()
        s = pxu.sum()
        p_x_u[u] = pxu / s if s > 0 else np.array([0.5, 0.5], dtype=np.float64)
    return p_x_u


def _apply_context(probs2d, r2, positions, p_x_u, Pi):
    """
    公共子函数：对 positions 里每个 (i, j, u) 写入 P(X=1|Y,U)。
    positions: list of (row, col, u_tuple)
    """
    for i, j, u in positions:
        y = int(r2[i, j])
        pxu = p_x_u.get(u, np.array([0.5, 0.5], dtype=np.float64))
        Pi_y = Pi[:, y]
        joint = pxu * Pi_y
        js = joint.sum()
        probs2d[i, j] = joint[1] / js if js > 0 else 0.5


def compute_initial_probs_with_cross_context_2d(received_2d, flip_prob):
    """
    二维上下文概率计算，含边界处理。

    位置分类（以 h x w 图为例）：
      inner (1..h-2, 1..w-2) : context = (up, down, left, right)，16种
      top   (0, 1..w-2)      : context = (down, left, right)，       8种
      bot   (h-1, 1..w-2)    : context = (up, left, right)，         8种
      left  (1..h-2, 0)      : context = (up, down, right)，         8种
      right (1..h-2, w-1)    : context = (up, down, left)，          8种
      四角                   : NaN，舍弃（共4个点）

    最终有效点数 = h*w - 4（仅舍去四个角）。
    返回:
      probs2d: shape (h, w)，四角为 NaN，其余均有概率值
    """
    r2 = np.asarray(received_2d).astype(int)
    if r2.ndim != 2:
        raise ValueError(f"received_2d 必须是二维数组，得到 ndim={r2.ndim}")

    h, w = r2.shape
    probs2d = np.full((h, w), np.nan, dtype=np.float64)

    if h < 3 or w < 3:
        return probs2d  # 图太小，无法处理任何边界，全部 NaN

    # ── BSC 矩阵，所有区域共用 ──────────────────────────────────────
    p = float(flip_prob)
    Pi = np.array([[1 - p, p], [p, 1 - p]], dtype=np.float64)
    Pi_T_inv = np.linalg.inv(Pi.T)

    # ══════════════════════════════════════════════════════════════════
    # 1) INNER：(1..h-2, 1..w-2)，context = (up, down, left, right)
    # ══════════════════════════════════════════════════════════════════
    cc = defaultdict(lambda: [0, 0])
    pos = []
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            u = (int(r2[i - 1, j]), int(r2[i + 1, j]),
                 int(r2[i, j - 1]), int(r2[i, j + 1]))
            cc[u][int(r2[i, j])] += 1
            pos.append((i, j, u))
    _apply_context(probs2d, r2, pos, _compute_p_x_u_from_counts(cc, Pi_T_inv), Pi)

    # ══════════════════════════════════════════════════════════════════
    # 2) TOP：行 0，列 1..w-2，context = (down, left, right)
    # ══════════════════════════════════════════════════════════════════
    cc = defaultdict(lambda: [0, 0])
    pos = []
    for j in range(1, w - 1):
        u = (int(r2[1, j]), int(r2[0, j - 1]), int(r2[0, j + 1]))
        cc[u][int(r2[0, j])] += 1
        pos.append((0, j, u))
    _apply_context(probs2d, r2, pos, _compute_p_x_u_from_counts(cc, Pi_T_inv), Pi)

    # ══════════════════════════════════════════════════════════════════
    # 3) BOT：行 h-1，列 1..w-2，context = (up, left, right)
    # ══════════════════════════════════════════════════════════════════
    cc = defaultdict(lambda: [0, 0])
    pos = []
    for j in range(1, w - 1):
        u = (int(r2[h - 2, j]), int(r2[h - 1, j - 1]), int(r2[h - 1, j + 1]))
        cc[u][int(r2[h - 1, j])] += 1
        pos.append((h - 1, j, u))
    _apply_context(probs2d, r2, pos, _compute_p_x_u_from_counts(cc, Pi_T_inv), Pi)

    # ══════════════════════════════════════════════════════════════════
    # 4) LEFT：列 0，行 1..h-2，context = (up, down, right)
    # ══════════════════════════════════════════════════════════════════
    cc = defaultdict(lambda: [0, 0])
    pos = []
    for i in range(1, h - 1):
        u = (int(r2[i - 1, 0]), int(r2[i + 1, 0]), int(r2[i, 1]))
        cc[u][int(r2[i, 0])] += 1
        pos.append((i, 0, u))
    _apply_context(probs2d, r2, pos, _compute_p_x_u_from_counts(cc, Pi_T_inv), Pi)

    # ══════════════════════════════════════════════════════════════════
    # 5) RIGHT：列 w-1，行 1..h-2，context = (up, down, left)
    # ══════════════════════════════════════════════════════════════════
    cc = defaultdict(lambda: [0, 0])
    pos = []
    for i in range(1, h - 1):
        u = (int(r2[i - 1, w - 1]), int(r2[i + 1, w - 1]), int(r2[i, w - 2]))
        cc[u][int(r2[i, w - 1])] += 1
        pos.append((i, w - 1, u))
    _apply_context(probs2d, r2, pos, _compute_p_x_u_from_counts(cc, Pi_T_inv), Pi)

    # 四个角保持 NaN（已在初始化时设置）
    # probs2d[0,0] = probs2d[0,w-1] = probs2d[h-1,0] = probs2d[h-1,w-1] = NaN

    return probs2d


class Decoder_ldpc:
    def __init__(self, H, use_log_domain=False, device=None):
        self.H = H
        self.m, self.n = H.shape
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.p0 = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self.p1 = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self.q0 = torch.zeros((self.m, self.n), dtype=torch.float32, device=self.device)
        self.q1 = torch.zeros((self.m, self.n), dtype=torch.float32, device=self.device)
        self.r0 = torch.ones((self.m, self.n), dtype=torch.float32, device=self.device) * 0.5
        self.r1 = torch.ones((self.m, self.n), dtype=torch.float32, device=self.device) * 0.5
        self.bits, self.nodes = bitsandnodes(H)
        self.Lci = None

        # ── 向量化 BP 所需的稀疏边索引（预计算，避免每次迭代重建）──────────
        # edge_var[e]  : 第 e 条边对应的变量节点索引
        # edge_chk[e]  : 第 e 条边对应的校验节点索引
        # 按 (chk, var) 顺序枚举所有边
        _ri, _ci = np.where(H == 1)           # _ri: 校验节点行, _ci: 变量节点列
        self._edge_chk = torch.from_numpy(_ri.astype(np.int64))  # [E]
        self._edge_var = torch.from_numpy(_ci.astype(np.int64))  # [E]
        self._num_edges = len(_ri)

        # 为变量→校验消息（v2c）和校验→变量消息（c2v）预建 scatter 索引
        # v2c_excl[e]：边 e 的"除自身外"乘积，用 log 域 scatter 实现
        # 这里把每条边的 (chk, var) 作为主键，预存即可
        # ─────────────────────────────────────────────────────────────────
        self.Lrji = None
        self.Lqij = None
        self.vHat = None
        self.iteration_count = 0
        self.max_iter = 70
        self.syndrome = None
        self.yx = None  # 边信息
        self.use_log_domain = use_log_domain  # 新增：对数域/概率域切换

        # 批量处理相关
        self.batch_size = None
        self.batch_p0 = None
        self.batch_p1 = None
        self.batch_q0 = None
        self.batch_q1 = None
        self.batch_r0 = None
        self.batch_r1 = None
        self.batch_vHat = None
        # The legacy batch path materializes four [B, m, n] message tensors.
        # They are unnecessary for the sparse FG-GNN path and are extremely
        # expensive for large LDPC matrices.  Callers may disable them before
        # init_batch(); the edge tensors [B, E] remain the source of truth.
        self.keep_dense_batch_messages = True

    def bsc_llr(self, received, flip_prob):
        """
        BSC信道下的对数似然比计算
        received: 接收比特（0/1）
        flip_prob: BSC翻转概率（可以是连续值）
        """
        # 确保flip_prob在合理范围内
        p = np.clip(flip_prob, 0.001, 0.999)
        llr = np.log((1 - p) / p) * (1 - 2 * received)
        return llr

    def init(self, side_information, flip_prob, syndrome=None, bursty_s_training=0, saturating_th=None,
             probs_init=None):
        self.yx = side_information.to(self.device)  # 含噪信源
        # 这里增加判空，避免 Baseline 模式下 syndrome 为 None 报错
        self.syndrome = syndrome.to(self.device) if syndrome is not None else None

        # LLR - 确保所有计算都在tensor域中
        flip_prob_tensor = flip_prob.detach().clone() if torch.is_tensor(flip_prob) else torch.tensor(flip_prob,
                                                                                                      dtype=torch.float32,
                                                                                                      device=self.yx.device)
        if probs_init is not None:
            if torch.is_tensor(probs_init):
                # probs_init 已是张量（可能在GPU），直接张量化处理
                # 处理批量数据：如果是批量，取第一个样本
                if probs_init.dim() > 1:
                    p1_t = probs_init[0].detach().float().view(-1).to(self.device)
                else:
                    p1_t = probs_init.detach().float().view(-1).to(self.device)
                nan_mask_t = torch.isnan(p1_t)
                # 边界位占位为0.5；真正判决后用 boundary_mask 覆盖观测
                p1_t = torch.where(nan_mask_t, torch.full_like(p1_t, 0.5), p1_t)
                self.p1 = torch.clamp(p1_t, 1e-4, 1 - 1e-4)
                self.p0 = 1 - self.p1
                eps = 1e-4
                self.Lci = torch.log((self.p0 + eps) / (self.p1 + eps))
                self.boundary_mask = nan_mask_t  # 已在device上
            else:
                # 兼容 numpy/list
                p1_np = np.array(probs_init).reshape(-1).copy()
                nan_mask = np.isnan(p1_np)
                p1_np[nan_mask] = 0.5
                self.p1 = torch.from_numpy(p1_np).float().to(self.device)
                self.p1 = torch.clamp(self.p1, 1e-4, 1 - 1e-4)
                self.p0 = 1 - self.p1
                eps = 1e-4
                self.Lci = torch.log((self.p0 + eps) / (self.p1 + eps))
                self.boundary_mask = torch.from_numpy(nan_mask.astype(np.bool_)).to(self.device)
        else:
            Lci = (1 - 2 * self.yx) * torch.log((1 - flip_prob_tensor) / flip_prob_tensor)
            self.Lci = Lci.float()
            # 概率初始化
            self.p1 = 1 / (1 + torch.exp(self.Lci))
            self.p0 = 1 - self.p1
            # 确保概率在[0,1]范围内
            self.p1 = torch.clamp(self.p1, 1e-6, 1 - 1e-6)
            self.p0 = 1 - self.p1
        self.p1_init = self.p1.clone()
        # 消息初始化
        self.Lrji = torch.zeros((self.m, self.n), dtype=torch.float32, device=self.device)
        self.Lqij = torch.from_numpy(self.H).float().to(self.device) * self.Lci.unsqueeze(0)
        self.q1 = 1 / (1 + torch.exp(self.Lqij))
        self.q0 = 1 - self.q1
        self.r1 = 1 / (1 + torch.exp(self.Lrji))
        self.r0 = 1 - self.r1
        self.vHat = torch.zeros(self.n, dtype=torch.int64, device=self.device)
        self.iteration_count = 0

    def init_batch(self, side_information_batch, flip_prob_batch, syndrome_batch=None, bursty_s_training=0,
                   saturating_th=None, probs_init_batch=None):
        """
        批量初始化方法
        side_information_batch: [batch_size, n] 含噪信源
        flip_prob_batch: [batch_size] 翻转概率
        syndrome_batch: [batch_size, m] 伴随式
        probs_init_batch: [batch_size, n] 滑窗概率
        """
        self.yx = side_information_batch.to(self.device)
        self.syndrome = syndrome_batch.to(self.device) if syndrome_batch is not None else None
        self.batch_size = side_information_batch.shape[0]
        self.batch_posterior_r1_e = self.batch_posterior_r0_e = None

        # 批量LLR计算
        # 修复：flip_prob_batch 形状是 [batch_size, 1]，需要先squeeze
        flip_prob_tensor = flip_prob_batch.squeeze(1).detach().clone().to(self.device)  # [batch_size]

        if probs_init_batch is not None:
            # 滑窗概率初始化（支持边界位NaN：边界不译码）
            probs_init_batch = probs_init_batch.to(self.device)
            boundary_mask_batch = torch.isnan(probs_init_batch)  # [batch_size, n]
            probs_init_batch_sanitized = torch.where(
                boundary_mask_batch,
                torch.full_like(probs_init_batch, 0.5),
                probs_init_batch
            )
            self.batch_boundary_mask = boundary_mask_batch
            p1_batch = torch.clamp(probs_init_batch_sanitized, 1e-4, 1 - 1e-4)
            p0_batch = 1 - p1_batch
            eps = 1e-4
            Lci_batch = torch.log((p0_batch + eps) / (p1_batch + eps))
        else:
            # 传统LLR初始化
            Lci_batch = (1 - 2 * self.yx) * torch.log(
                (1 - flip_prob_tensor.unsqueeze(1)) / flip_prob_tensor.unsqueeze(1))
            p1_batch = 1 / (1 + torch.exp(Lci_batch))
            p0_batch = 1 - p1_batch
            self.batch_boundary_mask = None

        # 批量概率初始化
        self.batch_p1 = p1_batch
        self.batch_p0 = p0_batch
        # 确保概率在[0,1]范围内
        self.batch_p1 = torch.clamp(self.batch_p1, 1e-6, 1 - 1e-6)
        self.batch_p0 = 1 - self.batch_p1
        self.batch_p1_init = self.batch_p1.clone()

        # 批量消息初始化
        self.batch_Lci = Lci_batch  # 保存Lci用于对数域算法
        if self.keep_dense_batch_messages:
            self.batch_Lrji = torch.zeros(
                (self.batch_size, self.m, self.n), dtype=torch.float32, device=self.device
            )
            self.batch_Lqij = (
                torch.from_numpy(self.H).float().to(self.device).unsqueeze(0)
                * Lci_batch.unsqueeze(1)
            )
            self.batch_q1 = 1 / (1 + torch.exp(self.batch_Lqij))
            self.batch_q0 = 1 - self.batch_q1
            self.batch_r1 = 1 / (1 + torch.exp(self.batch_Lrji))
            self.batch_r0 = 1 - self.batch_r1
        else:
            self.batch_Lrji = None
            self.batch_Lqij = None
            self.batch_q0 = self.batch_q1 = None
            self.batch_r0 = self.batch_r1 = None
        self.batch_vHat = torch.zeros((self.batch_size, self.n), dtype=torch.int64, device=self.device)
        self.iteration_count = 0

        # ── 向量化 BP：初始化按边存储的消息 ──────────────────────────────
        E = self._num_edges
        self.batch_r1_e = torch.full((self.batch_size, E), 0.5,
                                     dtype=torch.float32, device=self.device)
        self.batch_r0_e = torch.full((self.batch_size, E), 0.5,
                                     dtype=torch.float32, device=self.device)
        self.batch_q1_e = torch.full((self.batch_size, E), 0.5,
                                     dtype=torch.float32, device=self.device)
        self.batch_q0_e = torch.full((self.batch_size, E), 0.5,
                                     dtype=torch.float32, device=self.device)
        # 同步初始化 [B, m, n] 格式（供 model.py 访问）
        self._init_vec_bp_buffers()

    '''
    def init(self, r, flip_prob, bursty_s_training=0, saturating_th=None):
            """
            BSC信道下的初始化
            r: 接收比特（0/1），不需要BPSK调制
            flip_prob: BSC翻转概率
            """
            if bursty_s_training > 0:
                # 突发噪声情况下的翻转概率调整
                flip_prob = 2 * flip_prob

            if saturating_th is not None:
                # 饱和阈值处理（如果需要）
                margin = saturating_th
                #r = r.clamp(-1 - margin, 1 + margin)

            # BSC信道下的LLR计算和概率初始化
            llr = self.bsc_llr(r, flip_prob)
            self.p1 = 1 / (1 + torch.exp(llr))
            self.p0 = 1 - self.p1
            #
            self.p0 = self.p0.float()
            self.p1 = self.p1.float()

            self.p1_init = self.p1.clone()

            self.q0[:] = self.p0
            self.q1[:] = self.p1

            # We also initialize r0 with a vertical pass
            self.horizontal_pass()
    '''

    def iteration_aux(self):
        # step 2: vertical
        for j in range(self.n):
            mj = self.nodes[j]
            for i in mj:
                mji = mj[:]
                if i in mji:
                    mji.remove(i)

                self.q0[i, j] = self.p0[j] * np.prod(self.r0[mji, j])
                self.q1[i, j] = self.p1[j] * np.prod(self.r1[mji, j])

                if self.q0[i, j] + self.q1[i, j] == 0:
                    self.q0[i, j] = 0.5
                    self.q1[i, j] = 0.5

                else:
                    alpha = 1 / (self.q0[i, j] + self.q1[i, j])
                    # normalization cosntant alpha[i, j]

                    self.q0[i, j] *= alpha
                    self.q1[i, j] *= alpha
                    # now q0[i, j] + q1[i, j] = 1

    def vertical_pass(self):
        """
        Vertical in terms of the columns of H matrix,
        In Belief Propagation we know it as computing the variables --> factor message
        :return:
        """
        # step 2: vertical
        for j in range(self.n):
            mj = self.nodes[j]
            q0_prod = self.p0[j] * torch.prod(self.r0[mj, j])
            q1_prod = self.p1[j] * torch.prod(self.r1[mj, j])

            for i in mj:
                self.q0[i, j] = q0_prod / (self.r0[i, j] + 1e-10)
                self.q1[i, j] = q1_prod / (self.r1[i, j] + 1e-10)

            alpha = 1 / (self.q0 + self.q1 + 1e-10)
            self.q0 *= alpha
            self.q1 *= alpha
        # print("time per iteration %.3f s" % (t2 - t1))

    def horizontal_pass(self):
        """
        It horizontal because of the rows of the H matrix
        In belief propagation it is known as computing the factor --> variable messages

        :return:
        """
        # step 1: horizontal
        deltaq = self.q0 - self.q1
        deltar = self.r0 - self.r1

        self.r1_old = self.r1.clone()

        for i in range(self.m):
            ni = self.bits[i]
            prod = torch.prod(deltaq[i, ni])
            for j in ni:
                deltar[i, j] = prod / (deltaq[i, j] + 1e-10)

        self.r0 = 0.5 * (1 + deltar)
        self.r1 = 0.5 * (1 - deltar)

        diff = torch.sum(torch.abs(self.r1 - self.r1_old))
        return diff

    '''
    def iteration(self):
        self.vertical_pass()
        diff = self.horizontal_pass()
        return diff <= 1e-8
    '''

    def iteration(self):
        if self.use_log_domain:
            return self.iteration_log_domain()
        else:
            return self.iteration_prob_domain()

    def iteration_prob_domain(self):
        # 概率域BP算法（完全按照 debug_sliding_window.py 的实现）
        # 步骤1: 变量节点到校验节点消息更新
        for j in range(self.n):
            mj = self.nodes[j]  # 变量节点j连接的校验节点
            for i in mj:
                # 计算q0[i,j]和q1[i,j]
                mji = [ii for ii in mj if ii != i]
                if mji:
                    self.q0[i, j] = self.p0[j] * torch.prod(self.r0[mji, j])
                    self.q1[i, j] = self.p1[j] * torch.prod(self.r1[mji, j])
                else:
                    self.q0[i, j] = self.p0[j]
                    self.q1[i, j] = self.p1[j]

                # 归一化
                norm = self.q0[i, j] + self.q1[i, j] + 1e-10
                self.q0[i, j] /= norm
                self.q1[i, j] /= norm

                # 防止极端值
                self.q0[i, j] = torch.clamp(self.q0[i, j], 1e-4, 1 - 1e-4)
                self.q1[i, j] = torch.clamp(self.q1[i, j], 1e-4, 1 - 1e-4)

        # 步骤2: 校验节点到变量节点消息更新
        for i in range(self.m):
            ni = self.bits[i]  # 校验节点i连接的变量节点
            for j in ni:
                # 计算r0[i,j]和r1[i,j]
                nji = [jj for jj in ni if jj != j]
                if nji:
                    # 计算校验节点消息
                    prod = 1.0
                    for jj in nji:
                        prod *= (self.q0[i, jj] - self.q1[i, jj])

                    # 考虑syndrome
                    if self.syndrome is not None:
                        # 确保syndrome是标量
                        if self.syndrome.dim() > 1:  # 批量syndrome [batch_size, m]
                            s_val = 1 - 2 * self.syndrome[0, i].item()  # 取第一个样本的第i个syndrome
                        elif self.syndrome.dim() == 1:  # 单个syndrome [m]
                            s_val = 1 - 2 * self.syndrome[i].item()
                        else:  # 标量syndrome
                            s_val = 1 - 2 * self.syndrome.item()
                        s_tensor = torch.tensor(s_val, dtype=torch.float32, device=self.yx.device)
                    else:
                        s_tensor = torch.tensor(1.0, dtype=torch.float32, device=self.yx.device)

                    # 转换为概率（关键修正：使用torch.sign）
                    delta = prod * torch.sign(s_tensor)
                    self.r0[i, j] = 0.5 * (1 + delta)
                    self.r1[i, j] = 0.5 * (1 - delta)
                else:
                    self.r0[i, j] = 0.5
                    self.r1[i, j] = 0.5

                # 防止极端值
                self.r0[i, j] = torch.clamp(self.r0[i, j], 1e-4, 1 - 1e-4)
                self.r1[i, j] = torch.clamp(self.r1[i, j], 1e-4, 1 - 1e-4)

        # 步骤3: 计算后验概率并判决
        for j in range(self.n):
            mj = self.nodes[j]
            if len(mj) > 0:
                # 计算后验概率
                q0_post = self.p0[j] * torch.prod(self.r0[mj, j])
                q1_post = self.p1[j] * torch.prod(self.r1[mj, j])

                # 归一化
                norm = q0_post + q1_post + 1e-10
                q0_post /= norm
                q1_post /= norm

                # 判决（与对数域一致：q1_post > q0_post 对应 LQi < 0）
                self.vHat[j] = 1 if q1_post > q0_post else 0
            else:
                # 如果没有连接的校验节点，使用先验概率
                self.vHat[j] = 1 if self.p1[j] > self.p0[j] else 0

        self.iteration_count += 1

        # 边界位不进行译码：直接拷贝观测（无滑窗概率的位置）
        if hasattr(self, 'boundary_mask') and self.boundary_mask is not None and self.boundary_mask.any():
            # 确保yx和boundary_mask的形状匹配
            if self.yx.dim() > 1:
                # 批量数据：yx形状为[batch_size, n]，取第一个样本
                yx_flat = self.yx[0] if self.yx.shape[0] > 0 else self.yx.squeeze(0)
            else:
                # 单样本数据：yx形状为[n]
                yx_flat = self.yx
            self.vHat[self.boundary_mask] = yx_flat[self.boundary_mask].long()

        # syndrome提前终止
        if self.syndrome is not None:
            # 在CPU上进行整数运算，避免CUDA整数矩阵乘法问题
            H_tensor = torch.from_numpy(self.H).int()
            vHat_int = self.vHat.int().cpu()
            syn_check = torch.matmul(H_tensor, vHat_int) % 2
            syn_check = syn_check.to(self.vHat.device)  # 移回GPU用于比较

            # 处理批量syndrome
            if self.syndrome.dim() > 1:  # 批量syndrome [batch_size, m]
                # 对于批量处理，这里应该返回False，让外层循环处理
                return False
            elif self.syndrome.dim() == 1:  # 单个syndrome [m]
                if torch.equal(syn_check, self.syndrome):
                    return True
            else:  # 标量syndrome
                if torch.equal(syn_check, self.syndrome):
                    return True
        return False

    def iteration_log_domain(self):
        # 原有对数域BP算法（可直接用你之前的iteration实现）
        H = self.H
        M, N = self.m, self.n
        Lci = self.Lci
        Lrji = self.Lrji
        Lqij = self.Lqij
        yx = self.yx
        syndrome = self.syndrome
        r, c = np.where(H)
        alphaij = torch.sign(Lqij)
        betaij = torch.abs(Lqij)
        Pibetaij = torch.zeros((M, N), dtype=torch.float32, device=Lqij.device)
        for l in range(len(r)):
            numerator = torch.exp(betaij[r[l], c[l]]) + 1
            denominator = torch.exp(betaij[r[l], c[l]]) - 1 + 1e-10
            Pibetaij[r[l], c[l]] = torch.log(numerator / denominator)
        for i in range(M):
            c1 = np.where(H[i, :])[0]
            for k in range(len(c1)):
                if syndrome is not None:
                    # 确保syndrome是标量
                    if syndrome.dim() > 1:  # 批量syndrome [batch_size, m]
                        s_val = 1 - 2 * syndrome[0, i].item()  # 取第一个样本的第i个syndrome
                    elif syndrome.dim() == 1:  # 单个syndrome [m]
                        s_val = 1 - 2 * syndrome[i].item()
                    else:  # 标量syndrome
                        s_val = 1 - 2 * syndrome.item()
                    s_tensor = torch.tensor(s_val, dtype=torch.float32, device=Lqij.device)
                else:
                    s_tensor = torch.tensor(1.0, dtype=torch.float32, device=Lqij.device)
                sumOfPibetaij = torch.sum(Pibetaij[i, c1]) - Pibetaij[i, c1[k]] - torch.log(torch.abs(s_tensor) + 1e-10)
                if torch.abs(sumOfPibetaij) < 1e-20:
                    sumOfPibetaij = torch.tensor(1e-10, dtype=torch.float32, device=Lqij.device)
                PiSumOfPibetaij = torch.log((torch.exp(sumOfPibetaij) + 1) / (torch.exp(sumOfPibetaij) - 1 + 1e-10))
                prodOfalphaij = torch.prod(alphaij[i, c1]) * alphaij[i, c1[k]] * torch.sign(s_tensor)
                Lrji[i, c1[k]] = prodOfalphaij * PiSumOfPibetaij
        for j in range(N):
            r1 = np.where(H[:, j])[0]
            for k in range(len(r1)):
                Lqij[r1[k], j] = Lci[j] + torch.sum(Lrji[r1, j]) - Lrji[r1[k], j]
            LQi = Lci[j] + torch.sum(Lrji[r1, j])
            if LQi < 0:
                self.vHat[j] = 1
            else:
                self.vHat[j] = 0
        self.Lrji = Lrji
        self.Lqij = Lqij
        self.iteration_count += 1
        self.q1 = 1 / (1 + torch.exp(self.Lqij))
        self.q0 = 1 - self.q1
        self.r1 = 1 / (1 + torch.exp(self.Lrji))
        self.r0 = 1 - self.r1
        if syndrome is not None:
            H_tensor = torch.from_numpy(self.H).to(self.vHat.device)
            syn_check = (H_tensor @ self.vHat) % 2
            # 处理批量syndrome
            if syndrome.dim() > 1:  # 批量syndrome [batch_size, m]
                # 对于批量处理，这里应该返回False，让外层循环处理
                return False
            elif syndrome.dim() == 1:  # 单个syndrome [m]
                if torch.equal(syn_check, syndrome):
                    return True
            else:  # 标量syndrome
                if torch.equal(syn_check, syndrome):
                    return True
        return False

    # ================================================================ #
    #  向量化 BP 迭代（替代原来的 Python 嵌套循环版本）
    #
    #  原来：for j in range(n) × for i in mj  ≈ 28000 次 Python 循环/迭代
    #  现在：纯张量操作，0 次 Python 循环，GPU 完全并行
    #
    #  数学等价于概率域 BP：
    #    v2c[e] = p_v × ∏_{e'∈N(v)\e} r[e']   （变量→校验消息）
    #    c2v[e] = ∏_{e'∈N(c)\e} (q0[e']-q1[e']) （校验→变量消息）
    #  用 log-sum-exp 技巧把"除自身外乘积"转为 (全乘积 / 自身)。
    # ================================================================ #

    def _init_vec_bp_buffers(self):
        """
        初始化向量化 BP 所需的稀疏边索引张量（移到 GPU）。
        只在第一次 init_batch 时调用一次，之后复用。
        """
        if not hasattr(self, '_edge_chk_gpu'):
            self._edge_chk_gpu = self._edge_chk.to(self.device)  # [E]
            self._edge_var_gpu  = self._edge_var.to(self.device)  # [E]

    def iteration_batch(self):
        """向量化批量 BP 迭代入口（概率域，无 Python 循环）"""
        return self._iteration_vec_batch()

    def _iteration_vec_batch(self):
        """
        全向量化概率域批量 BP 迭代。

        状态张量：
          batch_p1 / batch_p0 : [B, n]  先验概率
          batch_r1 / batch_r0 : [B, E]  校验→变量消息（按边存储，不再用 [B,m,n]）
          batch_q1 / batch_q0 : [B, E]  变量→校验消息（按边存储）

        关键思路：
          "除自身外"乘积 = exp(sum_of_log - log_self)
          这样每个边的消息只需一次 scatter_add + 一次减法，无循环。
        """
        self._init_vec_bp_buffers()
        B   = self.batch_size
        E   = self._num_edges
        ev  = self._edge_var_gpu   # [E] 每条边的变量节点
        ec  = self._edge_chk_gpu   # [E] 每条边的校验节点
        eps = 1e-7

        # ── 变量→校验消息（v2c）────────────────────────────────────────
        # r1_e[b,e] = self.batch_r1_e[b,e]（上一轮校验→变量消息，按边）
        # 初始化时 r1_e = 0.5
        r1_e = self.batch_r1_e                              # [B, E]
        r0_e = self.batch_r0_e                              # [B, E]

        # 计算每个变量节点的"所有入边"乘积（log 域）
        # log_r1_e[b, e] = log(r1_e[b, e])
        log_r1 = torch.log(r1_e.clamp(eps, 1 - eps))       # [B, E]
        log_r0 = torch.log(r0_e.clamp(eps, 1 - eps))       # [B, E]

        # sum_log_r1_v[b, v] = sum_{e: ev[e]=v} log_r1[b,e]
        sum_log_r1_v = torch.zeros(B, self.n, device=self.device)
        sum_log_r0_v = torch.zeros(B, self.n, device=self.device)
        ev_exp = ev.unsqueeze(0).expand(B, -1)              # [B, E]
        sum_log_r1_v.scatter_add_(1, ev_exp, log_r1)
        sum_log_r0_v.scatter_add_(1, ev_exp, log_r0)

        # 每条边的"除自身外"乘积
        # excl_log_r1[b,e] = sum_log_r1_v[b, ev[e]] - log_r1[b, e]
        excl_log_r1 = sum_log_r1_v[:, ev] - log_r1         # [B, E]
        excl_log_r0 = sum_log_r0_v[:, ev] - log_r0         # [B, E]

        # v2c 消息：p1_v × ∏_{e'≠e} r1_{e'}
        p1_e = self.batch_p1[:, ev]                         # [B, E]
        p0_e = self.batch_p0[:, ev]                         # [B, E]
        q1_e = p1_e * torch.exp(excl_log_r1)               # [B, E]
        q0_e = p0_e * torch.exp(excl_log_r0)               # [B, E]

        # 归一化
        norm = q0_e + q1_e + eps
        q1_e = q1_e / norm
        q0_e = q0_e / norm
        q1_e = q1_e.clamp(eps, 1 - eps)
        q0_e = 1 - q1_e

        self.batch_q1_e = q1_e
        self.batch_q0_e = q0_e

        # ── 校验→变量消息（c2v）────────────────────────────────────────
        # delta_e[b,e] = q0[b,e] - q1[b,e]   （符号乘积法）
        delta_e = q0_e - q1_e                               # [B, E]

        # 对每个校验节点，计算所有入边 delta 的乘积（log |delta| + sign）
        log_abs_delta = torch.log(delta_e.abs().clamp(eps))  # [B, E]
        sign_delta    = torch.sign(delta_e)                  # [B, E]
        # 用 sign = exp(i*pi*(1-sign)/2) 技巧：把符号编码为 0/1
        # sign = +1 → 0, sign = -1 → 1
        sign_bit = (1 - sign_delta) / 2                      # [B, E]  0 or 1

        # sum over edges per check node
        ec_exp = ec.unsqueeze(0).expand(B, -1)              # [B, E]
        sum_log_abs_c = torch.zeros(B, self.m, device=self.device)
        sum_sign_bit_c = torch.zeros(B, self.m, device=self.device)
        sum_log_abs_c.scatter_add_(1, ec_exp, log_abs_delta)
        sum_sign_bit_c.scatter_add_(1, ec_exp, sign_bit)

        # 排除自身
        excl_log_abs = sum_log_abs_c[:, ec] - log_abs_delta  # [B, E]
        excl_sign_bit = sum_sign_bit_c[:, ec] - sign_bit     # [B, E]

        # 恢复乘积：|prod| = exp(excl_log_abs)，sign = (-1)^excl_sign_bit
        excl_prod_abs  = torch.exp(excl_log_abs.clamp(-30, 30))
        excl_prod_sign = 1 - 2 * (excl_sign_bit % 2)        # +1 or -1

        # 考虑 syndrome：s[b,c] = 1 - 2*syndrome[b,c]
        if self.syndrome is not None:
            s = 1 - 2 * self.syndrome.float()                # [B, m]
            s_e = s[:, ec]                                   # [B, E]
            excl_prod_sign = excl_prod_sign * s_e

        c2v_prod = excl_prod_abs * excl_prod_sign            # [B, E]
        r1_new   = 0.5 * (1 - c2v_prod)
        r0_new   = 0.5 * (1 + c2v_prod)
        r1_new   = r1_new.clamp(eps, 1 - eps)
        r0_new   = 1 - r1_new

        self.batch_posterior_r1_e = self.batch_posterior_r0_e = None
        self.batch_r1_e = r1_new
        self.batch_r0_e = r0_new

        # Only legacy callers need dense [B,m,n] messages.  The optimized
        # FG-GNN path consumes batch_{q,r}{0,1}_e directly and therefore avoids
        # allocating/writing hundreds of MB on every BP iteration.
        if self.keep_dense_batch_messages:
            self.batch_r1 = torch.full((B, self.m, self.n), 0.5, device=self.device)
            self.batch_r0 = torch.full((B, self.m, self.n), 0.5, device=self.device)
            self.batch_r1[:, ec, ev] = r1_new
            self.batch_r0[:, ec, ev] = r0_new

            self.batch_q1 = torch.full((B, self.m, self.n), 0.5, device=self.device)
            self.batch_q0 = torch.full((B, self.m, self.n), 0.5, device=self.device)
            self.batch_q1[:, ec, ev] = q1_e
            self.batch_q0[:, ec, ev] = q0_e

        # ── 后验判决 ──────────────────────────────────────────────────────
        # sum_log_r1_v 已经含所有边，相当于 p1 × ∏_all r1
        post_log_p1 = torch.log(self.batch_p1.clamp(eps, 1-eps)) + sum_log_r1_v
        post_log_p0 = torch.log(self.batch_p0.clamp(eps, 1-eps)) + sum_log_r0_v
        self.batch_vHat = (post_log_p1 > post_log_p0).long()   # [B, n]

        # 边界位还原
        if (hasattr(self, 'batch_boundary_mask')
                and self.batch_boundary_mask is not None
                and self.batch_boundary_mask.any()):
            self.batch_vHat = torch.where(
                self.batch_boundary_mask, self.yx.long(), self.batch_vHat)

        self.iteration_count += 1
        return False


    def posterior_batch(self):
        """Legacy probability-product posterior, vectorized over sparse edges.

        GNN-corrected posterior messages are separate from recurrent BP state.
        Dense callers retain their original write/read contract.
        """
        self._init_vec_bp_buffers()
        if not hasattr(self, '_posterior_edge_index'):
            # Pad each variable's check-ordered edge list with an identity edge.
            # Create persistent indices outside inference mode for later backward.
            degree = np.bincount(self._edge_var.numpy(), minlength=self.n)
            table = np.full((self.n, max(1, int(degree.max()))), self._num_edges,
                            dtype=np.int64)
            offsets = np.zeros(self.n, dtype=np.int64)
            for edge, variable in enumerate(self._edge_var.tolist()):
                table[variable, offsets[variable]] = edge
                offsets[variable] += 1
            with torch.inference_mode(False):
                self._posterior_edge_index = torch.tensor(table, device=self.device)
        if self.keep_dense_batch_messages:
            r1 = self.batch_r1[:, self._edge_chk_gpu, self._edge_var_gpu]
            r0 = self.batch_r0[:, self._edge_chk_gpu, self._edge_var_gpu]
        elif self.batch_posterior_r1_e is not None:
            r1, r0 = self.batch_posterior_r1_e, self.batch_posterior_r0_e
        else:
            r1, r0 = self.batch_r1_e, self.batch_r0_e
        identity = r1.new_ones((self.batch_size, 1))
        prod1 = torch.cat((r1, identity), dim=1)[:, self._posterior_edge_index].prod(dim=2)
        prod0 = torch.cat((r0, identity), dim=1)[:, self._posterior_edge_index].prod(dim=2)
        q1 = self.batch_p1 * prod1
        q0 = self.batch_p0 * prod0
        out = q1 * (1 / (q0 + q1 + 1e-10))
        return torch.where(torch.isnan(out), torch.full_like(out, 0.5), out).clamp(1e-6, 1 - 1e-6)

    def posterior(self):
        """
        返回后验概率，确保输出在[0,1]范围内
        """
        # 计算后验概率
        q0_post = torch.zeros(self.n, device=self.device)
        q1_post = torch.zeros(self.n, device=self.device)
        for j in range(self.n):
            mj = self.nodes[j]
            q0_post[j] = self.p0[j] * torch.prod(self.r0[mj, j])
            q1_post[j] = self.p1[j] * torch.prod(self.r1[mj, j])
            alpha = 1 / (q0_post[j] + q1_post[j] + 1e-10)
            q0_post[j] *= alpha
            q1_post[j] *= alpha
        # 检查NaN
        if torch.isnan(q1_post).any():
            print("NaN detected in posterior! p0:", self.p0)
            print("p1:", self.p1)
            print("r0:", self.r0)
            print("r1:", self.r1)
            print("q0_post:", q0_post)
            print("q1_post:", q1_post)
        q1_post = torch.where(torch.isnan(q1_post), torch.full_like(q1_post, 0.5), q1_post)
        q1_post = torch.clamp(q1_post, 1e-6, 1 - 1e-6)
        return q1_post

    '''
    def posterior(self):
        q0_post = torch.zeros(self.n)
        q1_post = torch.zeros(self.n)

        for j in range(self.n):
            mj = self.nodes[j]
            q0_post[j] = self.p0[j] * torch.prod(self.r0[mj, j])
            q1_post[j] = self.p1[j] * torch.prod(self.r1[mj, j])

            #if q0_post[j] + q1_post[j] == 0:
            #    q0_post[j] = 0.5
            #    q1_post[j] = 0.5

            alpha = 1 / (q0_post[j] + q1_post[j] + 1e-10)

            q0_post[j] *= alpha
            q1_post[j] *= alpha

        x = np.array(q1_post > q0_post).astype(int)
        return q1_post
    '''

    def posterior_grin(self):
        q0 = torch.ones(self.n)
        q1 = torch.ones(self.n)
        p0 = torch.from_numpy(self.p0)
        p1 = torch.from_numpy(self.p1)
        for j in range(self.n):
            q0[j] *= p0[j]
            q1[j] *= p1[j]
            mj = self.nodes[j]
            for i in mj:
                q0[j] *= self.r1[i, j]
                q1[j] *= self.r1[i, j]

        alpha = 1 / (q0[j] + q1[j] + 1e-10)
        return q1 * alpha


def signal2bits(t):
    """
    BSC信道下不需要BPSK调制，直接返回0/1
    :param t: 接收信号（0/1）
    :return: 比特格式（0/1）
    """
    return t


def get_message(H, x, binary=True):
    """
    BSC信道下的消息提取
    H: 校验矩阵
    x: n维接收向量
    binary: 是否返回二进制格式
    """
    m, n = H.shape
    # 在BSC信道下，直接返回解码后的n维向量
    message = x[0:n]
    if binary:
        message = (message > 0.5).astype(int)
    return message

# @njit(int64[:](int64[:, :], float64[:], float64, int64), cache=True)
