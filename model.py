"""
model.py — 实验组版本（使用外部信息 intrinsic_info）

消融实验对照关系：
  本文件（实验组）：g_gcl 调用传入 intrinsic_info，走 gnn_ctx 的外部信息分支
  对照组 model.py ：g_gcl 调用不传 intrinsic_info，走标准 GRU 分支

两组使用完全相同的 gnn_ctx.py（向量化修复版），仅此文件不同。

DDP 注意事项：
  本文件中 g_gcl 的所有参数（含 mlp_ext_prob, mlp_hv_ext）都会被用到，
  不存在"僵尸参数"，DDP 梯度同步正常，无需 _set_static_graph()。
"""
import torch.nn as nn
import torch.nn.functional as F
import torch
from decoder import Decoder_ldpc
import decoder
from gnn_ctx import G_GCL, MLP
# from gnn_1 import G_GCL, MLP
from graph_utils import H2edges
import numpy as np
import os


class HYBRID_MODEL(nn.Module):
    def __init__(self, hidden_dim, edges, H, mode='gnn', bursty_s_training=0,
                 saturating_th=None, ldpc_th=None, dropout_rate=0.1, device=None):
        super(HYBRID_MODEL, self).__init__()
        self.hidden_dim   = hidden_dim
        self.dropout_rate = dropout_rate
        self.device = device if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        self.edges = {}
        for key, (row, col) in edges.items():
            self.edges[key] = [row.to(self.device), col.to(self.device)]

        if isinstance(H, torch.Tensor):
            self.H_torch = H.float().to(self.device)
            self.H_numpy = H.cpu().numpy()
        else:
            self.H_numpy = H
            self.H_torch = torch.from_numpy(H).float().to(self.device)
        self.H = self.H_torch

        self.edges_gnn = H2edges(self.H_numpy, self.device)
        self.m, self.n = H.shape

        self.fc1  = nn.Linear(hidden_dim, hidden_dim)
        self.mode = mode
        self.bursty_s_training = bursty_s_training
        self.saturating_th     = saturating_th
        self.ldpc_th           = ldpc_th

        if 'nemp' in self.mode:
            self.g_gcl = G_GCL(
                self.n, nf=hidden_dim,
                e_attr_nf=[1, 1], h_attr_nf=[3, 0],
                act_fn=nn.SELU(), dropout_rate=dropout_rate,
            )
            self.mlp_scale      = MLP(hidden_dim, hidden_dim, 1, act_fn=nn.SELU(), last_act=False, dropout_rate=dropout_rate)
            self.mlp_trans      = MLP(hidden_dim, hidden_dim, 2, act_fn=nn.SELU(), last_act=False, dropout_rate=dropout_rate)
            self.mlp_scale_node = MLP(hidden_dim, hidden_dim, 1, act_fn=nn.SELU(), last_act=False, dropout_rate=dropout_rate)
            self.mlp_trans_node = MLP(hidden_dim, hidden_dim, 2, act_fn=nn.SELU(), last_act=False, dropout_rate=dropout_rate)

        elif self.mode == "gnn":
            self.g_gcl = G_GCL(
                self.n, nf=hidden_dim,
                e_attr_nf=[0, 0], h_attr_nf=[2, 0],
                act_fn=nn.SELU(), bn=False, dropout_rate=dropout_rate,
            )
            self.mlp_dec_gnn = MLP(hidden_dim, hidden_dim, 1, act_fn=nn.SELU(), last_act=False, dropout_rate=dropout_rate)

        self.decoder = Decoder_ldpc(self.H_numpy, device=self.device)
        self.decoder._init_vec_bp_buffers()
        ec, ev = np.where(self.H_numpy == 1)
        positions = {(int(c), int(v)): i for i, (c, v) in enumerate(zip(ec, ev))}
        for direction in ('f2v', 'v2f'):
            row, col = self.edges[direction]
            checks, variables = (row - self.n, col) if direction == 'f2v' else (col - self.n, row)
            order = [positions[(c, v)] for c, v in zip(checks.tolist(), variables.tolist())]
            self.register_buffer('_order_' + direction, torch.tensor(order, device=self.device), persistent=False)
        self.to(self.device)

    # ------------------------------------------------------------------ #
    #  intrinsic_info 投影辅助函数
    #  P_init: [n, 3] 或 [B, n, 3]，第3列是 flip_prob
    #  简单起见：取 p1_init 列 unsqueeze 后扩展到 [n, nf]，
    #  用一个小 MLP 把标量投影到 hidden_dim 空间
    # ------------------------------------------------------------------ #
    def _make_intrinsic(self, P_init):
        """
        单样本：P_init [n, 3] → intrinsic_info [n, nf]
        用 P_init 的前两列（p1_init, p1_init）线性投影到 hidden_dim。
        """
        # 取 p1_init（第0列），复制 hidden_dim 遍作为初始内在信息
        p1_init = P_init[:, 0:1]                          # [n, 1]
        return p1_init.expand(-1, self.hidden_dim)         # [n, nf]

    def _make_intrinsic_batch(self, P_init):
        """
        批量：P_init [B, n, 3] → intrinsic_info [B, n, nf]
        """
        p1_init = P_init[:, :, 0:1]                       # [B, n, 1]
        return p1_init.expand(-1, -1, self.hidden_dim)     # [B, n, nf]

    # ------------------------------------------------------------------ #
    #  forward（单样本）
    # ------------------------------------------------------------------ #
    def forward(self, r, flip_prob, syndrome, iterations=70, probs_init=None):
        if r.dim() > 1 and r.shape[0] > 1:
            return self.forward_batch(r, flip_prob, syndrome, iterations, probs_init)

        r = r.to(self.device)
        if torch.is_tensor(flip_prob):
            flip_prob = flip_prob.to(self.device)
        if syndrome is not None:
            syndrome = syndrome.to(self.device)
        if probs_init is not None:
            probs_init = probs_init.to(self.device)

        self.decoder.init(r, flip_prob, syndrome, self.bursty_s_training,
                          self.saturating_th, probs_init=probs_init)
        regul = 0.

        if self.mode == "gnn":
            flip_prob_tensor = torch.ones((self.n, 1), device=self.device) * flip_prob
            P = torch.cat([self.decoder.p1.unsqueeze(1), flip_prob_tensor], dim=1)
            edge_attr = {"f2v": None, "v2f": None}
            node_attr = {"var": P, "factor": None}
            h = torch.randn(self.n + self.m, self.hidden_dim, device=self.device)
            for i in range(iterations):
                h, _ = self.g_gcl(h, self.edges, edge_attr, node_attr)
                h, _ = self.g_gcl(h, self.edges, edge_attr, node_attr)
            out = torch.sigmoid(self.mlp_dec_gnn(h[0:self.n]))
            return torch.clamp(out, 1e-6, 1 - 1e-6), i, regul / iterations

        elif self.mode == 'ldpc':
            for i in range(iterations):
                self.decoder.iteration()
            out = self.decoder.posterior().unsqueeze(1).float().to(self.device)
            return torch.clamp(out, 1e-6, 1 - 1e-6), i, regul / iterations

        elif "nemp" in self.mode:
            h = torch.randn(self.n + self.m, self.hidden_dim, device=self.device)
            flip_prob_tensor = torch.ones((self.n, 1), device=self.device) * flip_prob
            P = torch.cat([self.decoder.p1.unsqueeze(1),
                           self.decoder.p1_init.unsqueeze(1),
                           flip_prob_tensor], dim=1)       # [n, 3]
            P_init = torch.cat([self.decoder.p1_init.unsqueeze(1),
                                 self.decoder.p1_init.unsqueeze(1),
                                 flip_prob_tensor], dim=1) # [n, 3]

            # 【实验组】计算 intrinsic_info
            intrinsic_info = self._make_intrinsic(P_init)  # [n, nf]

            for i in range(iterations):
                self.decoder.iteration()
                self.decoder.q0.detach_()
                self.decoder.q1.detach_()
                self.decoder.r0.detach_()
                self.decoder.r1.detach_()
                self.decoder.p0.detach()
                self.decoder.p1.detach()

                r1_attr  = self.r1_to_attr(self.decoder.r1, self.edges["f2v"])
                q1_attr  = self.q1_to_attr(self.decoder.q1, self.edges["v2f"])
                p_n_attr = torch.cat([self.decoder.p0.unsqueeze(1),
                                       self.decoder.p1.unsqueeze(1)], dim=1)
                edge_attr = {"f2v": r1_attr, "v2f": q1_attr}
                node_attr = {"var": P, "factor": None}

                # 【实验组】传入 intrinsic_info
                h, _         = self.g_gcl(h, self.edges, edge_attr, node_attr,
                                          intrinsic_info=intrinsic_info)
                h, edge_feat = self.g_gcl(h, self.edges, edge_attr, node_attr,
                                          intrinsic_info=intrinsic_info)

                r_refined, _ = self.correction_term(edge_feat, r1_attr)
                p_refined, _ = self.correction_term_nodes(h[0:self.n], p_n_attr)
                self.attr_to_r1(r_refined, self.edges["f2v"])
                self.pred_to_p(p_refined)

            out = self.decoder.posterior().unsqueeze(1).float().to(self.device)
            return torch.clamp(out, 1e-6, 1 - 1e-6), iterations, regul / iterations
        else:
            raise Exception('Mode %s not recognized' % self.mode)

    # ------------------------------------------------------------------ #
    #  Batch forward（dispatch）
    # ------------------------------------------------------------------ #
    def forward_batch(self, r, flip_prob, syndrome, iterations=70, probs_init=None):
        r         = r.to(self.device)
        flip_prob = flip_prob.to(self.device)
        if syndrome is not None:
            syndrome = syndrome.to(self.device)
        if probs_init is not None:
            probs_init = probs_init.to(self.device)

        if self.mode == 'ldpc':
            return self._forward_ldpc_batch(r, flip_prob, syndrome, iterations, probs_init)
        elif self.mode == 'gnn':
            return self._forward_gnn_batch(r, flip_prob, syndrome, iterations, probs_init)
        elif 'nemp' in self.mode:
            return self._forward_nemp_batch(r, flip_prob, syndrome, iterations, probs_init)
        else:
            raise Exception('Mode %s not recognized' % self.mode)

    # ------------------------------------------------------------------ #
    #  NEMP helpers
    # ------------------------------------------------------------------ #
    def r1_to_attr(self, r1, f2v_edges):
        row, col = f2v_edges
        return r1[row - self.n, col].unsqueeze(1)

    def r1_to_attr_batch(self, batch_r1, f2v_edges):
        row, col = f2v_edges
        return batch_r1[:, row - self.n, col].unsqueeze(2)

    def q1_to_attr(self, q1, v2f_edges):
        row, col = v2f_edges
        return q1[col - self.n, row].unsqueeze(1)

    def q1_to_attr_batch(self, batch_q1, v2f_edges):
        row, col = v2f_edges
        return batch_q1[:, col - self.n, row].unsqueeze(2)

    def attr_to_r1(self, r_refined, f2v_edges):
        row, col = f2v_edges
        self.decoder.r1[row - self.n, col] = r_refined.squeeze(1)
        self.decoder.r0[row - self.n, col] = 1 - r_refined.squeeze(1)

    def attr_to_r1_batch(self, r_refined, f2v_edges, dec):
        row, col = f2v_edges
        dec.batch_r1[:, row - self.n, col] = r_refined.squeeze(2)
        dec.batch_r0[:, row - self.n, col] = 1 - r_refined.squeeze(2)

    def pred_to_p(self, p_refined):
        self.decoder.p1 = p_refined.squeeze(1)
        self.decoder.p0 = 1 - self.decoder.p1

    def pred_to_p_batch(self, p_refined, dec):
        dec.batch_p1 = p_refined.squeeze(2)
        dec.batch_p0 = 1 - dec.batch_p1

    def correction_term(self, edge_feat, r1_attr):
        scale     = torch.sigmoid(self.mlp_scale(edge_feat['f2v']))
        trans     = torch.tanh(self.mlp_trans(edge_feat['f2v'])) * 0.1
        r_refined = torch.clamp(r1_attr * scale + trans, 0.001, 0.999)
        return r_refined, trans

    def correction_term_batch(self, edge_feat, r1_attr):
        scale     = torch.sigmoid(self.mlp_scale(edge_feat['f2v']))
        trans     = torch.tanh(self.mlp_trans(edge_feat['f2v'])) * 0.1
        r_refined = torch.clamp(r1_attr * scale + trans[:, :, 0:1], 0.001, 0.999)
        return r_refined, trans

    def correction_term_nodes(self, node_feat, p_n_attr):
        scale     = torch.sigmoid(self.mlp_scale_node(node_feat))
        trans     = torch.tanh(self.mlp_trans_node(node_feat)) * 0.1
        p_refined = torch.clamp(p_n_attr[:, 1:2] * scale + trans[:, 0:1], 0.001, 0.999)
        return p_refined, trans

    def correction_term_nodes_batch(self, node_feat, p_n_attr):
        scale     = torch.sigmoid(self.mlp_scale_node(node_feat))
        trans     = torch.tanh(self.mlp_trans_node(node_feat)) * 0.1
        p_refined = torch.clamp(p_n_attr[:, :, 1:2] * scale + trans[:, :, 0:1], 0.001, 0.999)
        return p_refined, trans

    # ------------------------------------------------------------------ #
    #  Batch LDPC
    # ------------------------------------------------------------------ #
    def _forward_ldpc_batch(self, r_batch, flip_prob_batch, syndrome_batch, iterations, probs_init_batch):
        dec = Decoder_ldpc(self.H_numpy, device=self.device)
        dec.init_batch(r_batch, flip_prob_batch, syndrome_batch,
                       self.bursty_s_training, self.saturating_th,
                       probs_init_batch=probs_init_batch)
        for i in range(iterations):
            dec.iteration_batch()
            if syndrome_batch is not None:
                H_t = torch.from_numpy(self.H_numpy).float().to(self.device)
                if torch.all((torch.matmul(H_t, dec.batch_vHat.float().T) % 2).T == syndrome_batch):
                    break
        return torch.clamp(dec.posterior_batch().unsqueeze(1), 1e-6, 1 - 1e-6), i, 0.0

    # ------------------------------------------------------------------ #
    #  Batch GNN
    # ------------------------------------------------------------------ #
    def _forward_gnn_batch(self, r_batch, flip_prob_batch, syndrome_batch, iterations, probs_init_batch):
        B   = r_batch.shape[0]
        dec = Decoder_ldpc(self.H_numpy, device=self.device)
        dec.init_batch(r_batch, flip_prob_batch, syndrome_batch,
                       self.bursty_s_training, self.saturating_th,
                       probs_init_batch=probs_init_batch)
        fp  = flip_prob_batch.squeeze(1).unsqueeze(1).expand(-1, self.n).unsqueeze(2)
        P   = torch.cat([dec.batch_p1.unsqueeze(2), fp], dim=2)
        h   = torch.randn(B, self.n + self.m, self.hidden_dim, device=self.device)
        for i in range(iterations):
            h, _ = self.g_gcl(h, self.edges, {"f2v": None, "v2f": None}, {"var": P, "factor": None})
            h, _ = self.g_gcl(h, self.edges, {"f2v": None, "v2f": None}, {"var": P, "factor": None})
        out = torch.sigmoid(self.mlp_dec_gnn(h[:, 0:self.n, :]))
        return torch.clamp(out.squeeze(2).unsqueeze(1), 1e-6, 1 - 1e-6), iterations, 0.0

    # ------------------------------------------------------------------ #
    #  Batch NEMP（实验组：传入 intrinsic_info）
    # ------------------------------------------------------------------ #
    def _forward_nemp_batch(self, r_batch, flip_prob_batch, syndrome_batch, iterations, probs_init_batch):
        B   = r_batch.shape[0]
        dec = self.decoder
        dec.keep_dense_batch_messages = False
        dec.init_batch(r_batch, flip_prob_batch, syndrome_batch,
                       self.bursty_s_training, self.saturating_th,
                       probs_init_batch=probs_init_batch)

        fp     = flip_prob_batch.squeeze(1).unsqueeze(1).expand(-1, self.n).unsqueeze(2)  # [B, n, 1]
        P      = torch.cat([dec.batch_p1.unsqueeze(2),
                             dec.batch_p1_init.unsqueeze(2),
                             fp], dim=2)                                                   # [B, n, 3]
        P_init = torch.cat([dec.batch_p1_init.unsqueeze(2),
                             dec.batch_p1_init.unsqueeze(2),
                             fp], dim=2)                                                   # [B, n, 3]

        intrinsic_info = self._make_intrinsic_batch(P_init)                                # [B, n, nf]

        h = torch.randn(B, self.n + self.m, self.hidden_dim, device=self.device)

        # 保守性约束累积器初始化（每次 forward 清零）
        self._conservative_loss = torch.tensor(0.0, device=self.device,
                                               requires_grad=False)

        for i in range(iterations):
            dec.iteration_batch()
            dec.batch_p0.detach()
            dec.batch_p1.detach()

            # Legacy dense copies were detached, but sparse BP state was not.
            # Detach only the GNN inputs to preserve the original gradients.
            r1_attr = dec.batch_r1_e[:, self._order_f2v].detach().unsqueeze(2)
            q1_attr = dec.batch_q1_e[:, self._order_v2f].detach().unsqueeze(2)
            p_n_attr = torch.cat([dec.batch_p0.unsqueeze(2),
                                   dec.batch_p1.unsqueeze(2)], dim=2)
            edge_attr = {"f2v": r1_attr, "v2f": q1_attr}
            node_attr = {"var": P, "factor": None}

            # 【实验组】传入 intrinsic_info
            h, _         = self.g_gcl(h, self.edges, edge_attr, node_attr,
                                      intrinsic_info=intrinsic_info)
            h, edge_feat = self.g_gcl(h, self.edges, edge_attr, node_attr,
                                      intrinsic_info=intrinsic_info)

            # 【对照组】不传 intrinsic_info
            # h, _ = self.g_gcl(h, self.edges, edge_attr, node_attr
            #                   )
            # h, edge_feat = self.g_gcl(h, self.edges, edge_attr, node_attr
            #                           )

            r_refined, _ = self.correction_term_batch(edge_feat, r1_attr)
            p_refined, _ = self.correction_term_nodes_batch(h[:, 0:self.n, :], p_n_attr)


            if self.training:
                polar    = (r1_attr - 0.5).abs().mean() * 2          # [0,1]
                corr_mag = (r_refined - r1_attr).abs().mean()         # 修正幅度
                self._conservative_loss = self._conservative_loss + polar * corr_mag

            # Legacy: corrected edges feed the posterior, while the next BP
            # iteration keeps its own uncorrected sparse edge state.
            dec.batch_posterior_r1_e = torch.zeros_like(dec.batch_r1_e).scatter(
                1, self._order_f2v.unsqueeze(0).expand(B, -1), r_refined.squeeze(2))
            dec.batch_posterior_r0_e = 1 - dec.batch_posterior_r1_e
            self.pred_to_p_batch(p_refined, dec)

            del r1_attr, q1_attr, p_n_attr, edge_feat, r_refined, p_refined

        return torch.clamp(dec.posterior_batch().unsqueeze(1), 1e-6, 1 - 1e-6), iterations, 0.0

    # ------------------------------------------------------------------ #
    #  保存 / 加载（DDP 模式下用 model.module.save_model()）
    # ------------------------------------------------------------------ #
    def save_model(self, path):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(self.state_dict(), path)

    def load_model(self, path=None):
        if path is not None and os.path.exists(path):
            self.load_state_dict(torch.load(path, map_location=self.device))
        elif path is not None:
            print(f"[load_model] 文件不存在: {path}")


# ======================================================================== #
class Baseline(nn.Module):
    def __init__(self, H, device=None):
        super(Baseline, self).__init__()
        self.device = device if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.H  = H
        self.fc = nn.Linear(1, 1)
        self.to(self.device)

    def forward(self, r, flip_prob, syndrome=None, iterations=None, probs_init=None):
        if r.dim() > 1 and r.shape[0] > 1:
            return self.forward_batch(r, flip_prob, syndrome, iterations, probs_init)
        dec = Decoder_ldpc(self.H, device=self.device)
        dec.init(r, flip_prob, syndrome)
        return torch.clamp(dec.p1.unsqueeze(1), 1e-6, 1 - 1e-6), 0, 0

    def forward_batch(self, r_batch, flip_prob_batch, syndrome_batch=None,
                      iterations=None, probs_init_batch=None):
        outputs = []
        for b in range(r_batch.shape[0]):
            dec = Decoder_ldpc(self.H, device=self.device)
            dec.init(r_batch[b], flip_prob_batch[b],
                     syndrome_batch[b] if syndrome_batch is not None else None)
            outputs.append(torch.clamp(dec.p1.unsqueeze(0).unsqueeze(1), 1e-6, 1 - 1e-6))
        return torch.cat(outputs, dim=0), 0, 0

    def get_message(self, d, binary=True):
        if not binary:
            d = (d > 0.5).float()
        return decoder.get_message(self.H, d)
