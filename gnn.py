import torch.nn as nn
import torch.nn.functional as F
import torch


class MLP(nn.Module):
    """Three-layer fully-connected RELU net"""

    def __init__(self, n_in, n_hid, n_out, act_fn=nn.ReLU(), batch_norm=False, last_act=True, dropout_rate=0.1):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(n_in, n_hid)
        self.fc2 = nn.Linear(n_hid, n_out)
        self.act_fn = act_fn
        self.last_act = last_act
        self.bn = batch_norm
        self.dropout_rate = dropout_rate
        if self.bn:
            self.bn1 = nn.BatchNorm1d(n_out)
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)

    def forward(self, inputs):
        # Input shape: [num_sims, num_things, num_features]
        x = self.act_fn(self.fc1(inputs))
        if hasattr(self, 'dropout'):
            x = self.dropout(x)
        x = self.fc2(x)

        if self.last_act:
            x = self.act_fn(x)
        if self.bn:
            x = self.bn1(x)
        return x

    def batch_norm(self, inputs):
        x = inputs.view(inputs.size(0) * inputs.size(1), -1)
        x = self.bn1(x)
        return x.view(inputs.size(0), inputs.size(1), -1)


class G_GCL(nn.Module):
    """Graph Neural Net with global state and fixed number of nodes per graph.
    Args:
          hidden_dim: Number of hidden units.
          num_nodes: Maximum number of nodes (for self-attentive pooling).
          global_agg: Global aggregation function ('attn' or 'sum').
          temp: Softmax temperature.
    """

    def __init__(self, N_var, nf, e_attr_nf=[0, 0], h_attr_nf=[0, 0], act_fn=nn.SELU(), bn=False, dropout_rate=0.1):
        super(G_GCL, self).__init__()
        self.N_var = N_var
        self.e_attr_nf = e_attr_nf # [f2v, v2f]
        self.h_attr_nf = h_attr_nf # [v, f]
        self.dropout_rate = dropout_rate

        self.mlp_f2v = MLP(nf*2 + e_attr_nf[0], nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)
        self.mlp_v2f = MLP(nf*2 + e_attr_nf[1], nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)
        self.mlp_hv = MLP(nf + h_attr_nf[0], nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)
        self.mlp_hf = MLP(nf + h_attr_nf[1], nf, nf, act_fn=act_fn, batch_norm=bn, dropout_rate=dropout_rate)

        self.gru_v = nn.GRUCell(nf, nf)
        self.gru_f = nn.GRUCell(nf, nf)
        
        if dropout_rate > 0:
            self.dropout = nn.Dropout(dropout_rate)

    def edge_model(self, source, target, edge_attr, row, edge_type):
        """

        :param source: node that 'sends' the message
        :param target: node that 'receives' the message
        :param edge_attr: edge attributes
        :param row: indexes for each row
        :param batch:
        :param edge_type: 'f2v' or 'v2f'
        :return:
        """
        if edge_attr is not None:
            out = torch.cat([source, target, edge_attr], dim=1)
        else:
            out = torch.cat([source, target], dim=1)

        if edge_type == "f2v":
            out = self.mlp_f2v(out)
        elif edge_type == "v2f":
            out = self.mlp_v2f(out)
        return out

    def node_model(self, h, row, edge_feat, node_attr, u):
        # Sums over column indexes
        del u  # Unused.
        agg = unsorted_segment_sum(edge_feat, row, num_segments=h.size(0))

        vars = agg[:self.N_var]
        vars = torch.cat([vars, node_attr["var"]], dim=1)
        factors = agg[self.N_var:]

        vars = self.mlp_hv(vars)
        vars = self.gru_v(vars, h[:self.N_var])
        factors = self.mlp_hf(factors)
        factors = self.gru_f(factors, h[self.N_var:])
        
        # 添加dropout
        if hasattr(self, 'dropout'):
            vars = self.dropout(vars)
            factors = self.dropout(factors)

        h = torch.cat([vars, factors])
        return h

    def forward(self, h, edge_dict, edge_attr=None, node_attr=None, u=None):
        edge_feat_arr = []
        edge_feat_dict = {}
        rows = []
        for key in edge_dict:
            row, col = edge_dict[key]
            edge_feat = self.edge_model(h[row], h[col], edge_attr[key], row, edge_type=key)
            edge_feat_arr.append(edge_feat)
            edge_feat_dict[key] = edge_feat
            rows.append(row)
        h = self.node_model(h, torch.cat(rows), torch.cat(edge_feat_arr), node_attr, u)
        # x = self.node_model(x, edge_index, x[col], u, batch)  # GCN
        return h, edge_feat_dict


def unsorted_segment_sum(data, segment_ids, num_segments):
    """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`."""
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)  # Init empty result tensor.
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, segment_ids, data)
    return result
