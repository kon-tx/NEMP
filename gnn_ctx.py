"""
gnn_ctx.py — 向量化修复版，消融实验两组共用

修复：原 node_model / node_model_batch 中对 N_var=4096 节点逐个循环计算
全概率权重，产生 4096 个中间 tensor 堆积在 list 里未释放，直接 OOM。
改为全向量化 log-cumsum 实现，零循环，显存从 O(N²) 降到 O(N)。

两组消融实验通过 intrinsic_info 参数区分：
  - 传入 intrinsic_info：使用外部信息（实验组）
  - 不传（默认 None）：标准 GRU 更新（对照组）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Two-layer fully-connected net"""

    def __init__(self, n_in, n_hid, n_out, act_fn=nn.ReLU(), batch_norm=False,
                 last_act=True, dropout_rate=0.1):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(n_in, n_hid)
        self.fc2 = nn.Linear(n_hid, n_out)
        self.act_fn      = act_fn
        self.last_act    = last_act
        self.bn          = batch_norm
        self.dropout_rate = dropout_rate
        if self.bn:
            self.bn1 = nn.BatchNorm1d(n_out)
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)

    def forward(self, inputs):
        x = self.act_fn(self.fc1(inputs))
        if hasattr(self, 'dropout'):
            x = self.dropout(x)
        x = self.fc2(x)
        if self.last_act:
            x = self.act_fn(x)
        if self.bn:
            if x.dim() == 3:
                x = self._batch_norm_3d(x)
            else:
                x = self.bn1(x)
        return x

    def _batch_norm_3d(self, inputs):
        x = inputs.view(inputs.size(0) * inputs.size(1), -1)
        x = self.bn1(x)
        return x.view(inputs.size(0), inputs.size(1), -1)


class G_GCL(nn.Module):

    def __init__(self, N_var, nf, e_attr_nf=[0, 0], h_attr_nf=[0, 0],
                 act_fn=nn.SELU(), bn=False, dropout_rate=0.1, k_neighbors=2):
        super(G_GCL, self).__init__()
        self.N_var        = N_var
        self.e_attr_nf    = e_attr_nf
        self.h_attr_nf    = h_attr_nf
        self.dropout_rate = dropout_rate
        self.k_neighbors  = k_neighbors

        # 基础边 / 节点 MLP
        self.mlp_f2v = MLP(nf*2 + e_attr_nf[0], nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)
        self.mlp_v2f = MLP(nf*2 + e_attr_nf[1], nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)
        self.mlp_hv  = MLP(nf + h_attr_nf[0],   nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)
        self.mlp_hf  = MLP(nf + h_attr_nf[1],   nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)

        # 外部信息分支（intrinsic_info 不为 None 时使用）
        # 变量侧多拼一个 nf 维的 external_info
        self.mlp_hv_ext  = MLP(nf + h_attr_nf[0] + nf, nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)
        self.mlp_ext_prob = MLP(nf, nf // 2, 1,         act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)

        self.gru_v = nn.GRUCell(nf, nf)
        self.gru_f = nn.GRUCell(nf, nf)

        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)

    # ------------------------------------------------------------------ #
    #  边模型
    # ------------------------------------------------------------------ #
    def edge_model(self, source, target, edge_attr, row, edge_type):
        out = torch.cat([source, target, edge_attr], dim=1) if edge_attr is not None \
              else torch.cat([source, target], dim=1)
        return self.mlp_f2v(out) if edge_type == "f2v" else self.mlp_v2f(out)

    def edge_model_batch(self, source, target, edge_attr, row, edge_type):
        out = torch.cat([source, target, edge_attr], dim=2) if edge_attr is not None \
              else torch.cat([source, target], dim=2)
        return self.mlp_f2v(out) if edge_type == "f2v" else self.mlp_v2f(out)

    # ------------------------------------------------------------------ #
    #  外部信息辅助函数
    # ------------------------------------------------------------------ #
    def _ext_info(self, msgs, intrinsic):
        """e_i = m_{f→v_i} - h_i^{init}"""
        return msgs - intrinsic

    def _ext_probs(self, ext_info):
        """P(e_i) = sigmoid(MLP(e_i))"""
        return torch.sigmoid(self.mlp_ext_prob(ext_info))

    # ------------------------------------------------------------------ #
    #  【核心修复】全概率权重向量化计算，替换原来的 for i in range(N_var) 循环
    #
    #  原来：for i in range(4096) → 4096 个中间 tensor 堆在 list，OOM
    #  现在：log-domain cumsum + 滑窗索引，一次性算出所有节点的邻域乘积
    #
    #  数学等价：对每个位置 i，计算
    #    left_weight[i]  = ∏_{j=max(0,i-k)}^{i-1}   p[j]
    #    right_weight[i] = ∏_{j=i+1}^{min(N-1,i+k)} p[j]
    #    weight[i]       = left_weight[i] * right_weight[i]
    # ------------------------------------------------------------------ #
    def _prob_weights_vec(self, ext_probs):
        """
        单样本向量化版本
        ext_probs: [N_var, 1]  → 返回 [N_var, 1]
        """
        k   = self.k_neighbors
        N   = self.N_var
        eps = 1e-8
        p   = ext_probs.squeeze(1).clamp(eps, 1 - eps)   # [N]
        log_p  = torch.log(p)
        cumsum = torch.cumsum(log_p, dim=0)               # cumsum[i] = sum(log_p[0..i])
        # padded[i] = cumsum[i-1]，padded[0] = 0（边界）
        padded = F.pad(cumsum, (1, 0), value=0.0)         # [N+1]

        idx      = torch.arange(N, device=p.device)
        # left:  sum(log_p[max(0,i-k) : i])
        left_sum  = padded[idx] - padded[(idx - k).clamp(min=0)]
        # right: sum(log_p[i+1 : min(N, i+1+k)])
        right_sum = padded[(idx + 1 + k).clamp(max=N)] - padded[idx + 1]

        return torch.exp(left_sum + right_sum).unsqueeze(1)   # [N, 1]

    def _prob_weights_vec_batch(self, ext_probs):
        """
        批量向量化版本
        ext_probs: [B, N_var, 1]  → 返回 [B, N_var, 1]
        """
        k   = self.k_neighbors
        N   = self.N_var
        eps = 1e-8
        p   = ext_probs.squeeze(2).clamp(eps, 1 - eps)   # [B, N]
        log_p  = torch.log(p)
        cumsum = torch.cumsum(log_p, dim=1)               # [B, N]
        padded = F.pad(cumsum, (1, 0), value=0.0)         # [B, N+1]

        idx      = torch.arange(N, device=p.device)       # [N]
        left_sum  = padded[:, idx] - padded[:, (idx - k).clamp(min=0)]
        right_sum = padded[:, (idx + 1 + k).clamp(max=N)] - padded[:, idx + 1]

        return torch.exp(left_sum + right_sum).unsqueeze(2)   # [B, N, 1]

    # ------------------------------------------------------------------ #
    #  节点模型（单样本）
    # ------------------------------------------------------------------ #
    def node_model(self, h, row, edge_feat, node_attr, u, intrinsic_info=None):
        del u
        agg           = unsorted_segment_sum(edge_feat, row, num_segments=h.size(0))
        vars_messages = agg[:self.N_var]                              # [N_var, nf]
        factors       = agg[self.N_var:]

        if intrinsic_info is not None:
            # ── 外部信息分支（实验组）──────────────────────────────
            ext_info     = self._ext_info(vars_messages, intrinsic_info)
            ext_probs    = self._ext_probs(ext_info)
            prob_weights = self._prob_weights_vec(ext_probs)          # [N_var, 1]，无循环
            vars         = torch.cat([vars_messages, node_attr["var"], ext_info], dim=1)
            vars         = self.mlp_hv_ext(vars)
        else:
            # ── 标准分支（对照组）────────────────────────────────────
            prob_weights = torch.ones(self.N_var, 1, device=h.device)
            vars         = torch.cat([vars_messages, node_attr["var"]], dim=1)
            vars         = self.mlp_hv(vars)

        vars_updated = self.gru_v(vars, h[:self.N_var]) * prob_weights

        factors = self.mlp_hf(factors)
        factors = self.gru_f(factors, h[self.N_var:])

        if hasattr(self, 'dropout'):
            vars_updated = self.dropout(vars_updated)
            factors      = self.dropout(factors)

        return torch.cat([vars_updated, factors])

    # ------------------------------------------------------------------ #
    #  节点模型（批量）
    # ------------------------------------------------------------------ #
    def node_model_batch(self, h, row, edge_feat, node_attr, u, intrinsic_info=None):
        del u
        agg           = unsorted_segment_sum_batch(edge_feat, row, num_segments=h.size(1))
        vars_messages = agg[:, :self.N_var, :]                        # [B, N_var, nf]
        factors       = agg[:, self.N_var:, :]

        if intrinsic_info is not None:
            # ── 外部信息分支（实验组）──────────────────────────────
            ext_info     = self._ext_info(vars_messages, intrinsic_info)
            ext_probs    = self._ext_probs(ext_info)
            prob_weights = self._prob_weights_vec_batch(ext_probs)    # [B, N_var, 1]，无循环
            vars         = torch.cat([vars_messages, node_attr["var"], ext_info], dim=2)
            vars_updated = self.mlp_hv_ext(vars)
            vars_updated = self.gru_v(
                vars_updated.view(-1, vars_updated.size(2)),
                h[:, :self.N_var, :].reshape(-1, h.size(2))
            ).view(h.size(0), self.N_var, -1) * prob_weights
        else:
            # ── 标准分支（对照组）────────────────────────────────────
            vars         = torch.cat([vars_messages, node_attr["var"]], dim=2)
            vars_updated = self.mlp_hv(vars)
            vars_updated = self.gru_v(
                vars_updated.view(-1, vars_updated.size(2)),
                h[:, :self.N_var, :].reshape(-1, h.size(2))
            ).view(h.size(0), self.N_var, -1)

        if node_attr["factor"] is not None:
            factors = torch.cat([factors, node_attr["factor"]], dim=2)
        factors = self.mlp_hf(factors)
        factors = self.gru_f(
            factors.view(-1, factors.size(2)),
            h[:, self.N_var:, :].reshape(-1, h.size(2))
        ).view(h.size(0), h.size(1) - self.N_var, -1)

        if hasattr(self, 'dropout') and self.dropout_rate > 0:
            vars_updated = self.dropout(vars_updated)
            factors      = self.dropout(factors)

        return torch.cat([vars_updated, factors], dim=1)

    # ------------------------------------------------------------------ #
    #  forward
    # ------------------------------------------------------------------ #
    def forward(self, h, edge_dict, edge_attr=None, node_attr=None, u=None,
                intrinsic_info=None):
        edge_feat_arr  = []
        edge_feat_dict = {}
        rows           = []
        is_batch       = h.dim() == 3

        for key in edge_dict:
            row, col = edge_dict[key]
            if row.device != h.device:
                row = row.to(h.device)
            if col.device != h.device:
                col = col.to(h.device)

            if is_batch:
                # A one-dimensional node index broadcasts over the batch.
                # This avoids constructing three expanded [B,E] index tensors
                # for every edge direction and every GNN pass.
                h_row     = h[:, row, :]
                h_col     = h[:, col, :]
                ea        = edge_attr[key] if (edge_attr is not None and edge_attr[key] is not None) else None
                edge_feat = self.edge_model_batch(h_row, h_col, ea, row, edge_type=key)
            else:
                ea        = edge_attr[key] if edge_attr is not None else None
                edge_feat = self.edge_model(h[row], h[col], ea, row, edge_type=key)

            edge_feat_arr.append(edge_feat)
            edge_feat_dict[key] = edge_feat
            rows.append(row)

        cat_rows = torch.cat(rows)
        if is_batch:
            h = self.node_model_batch(
                h, cat_rows, torch.cat(edge_feat_arr, dim=1),
                node_attr, u, intrinsic_info
            )
        else:
            h = self.node_model(
                h, cat_rows, torch.cat(edge_feat_arr),
                node_attr, u, intrinsic_info
            )

        return h, edge_feat_dict


# ======================================================================== #
def unsorted_segment_sum(data, segment_ids, num_segments):
    result      = data.new_full((num_segments, data.size(1)), 0)
    segment_ids = segment_ids.to(data.device).unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, segment_ids, data)
    return result


def unsorted_segment_sum_batch(data, segment_ids, num_segments):
    B           = data.size(0)
    result      = data.new_full((B, num_segments, data.size(2)), 0)
    # index_add_ accepts a shared 1-D segment map for the whole batch.  The
    # previous scatter_add_ path expanded it to [B,E,nf], creating a large
    # temporary integer tensor in every GNN layer.
    result.index_add_(1, segment_ids.to(data.device), data)
    return result
