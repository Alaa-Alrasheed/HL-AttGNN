"""Baseline encoders for the revision. All return node embeddings and share the
paper's LinkPredictor decoder, so only the encoder differs between rows.

  MLP    feature-only model, no message passing (a K = 0 reference)
  GCN    2-layer GCN (Kipf & Welling, 2017)
  GAT    2-layer GAT (Velickovic et al., 2018), no layer aggregation
  JKNet  GCN layers combined by jumping knowledge (Xu et al., 2018)
  DAGNN  decoupled propagation with node-adaptive retainment scores (Liu et al., 2020)
  HLGNN  re-implementation of the official HL-GNN (Zhang et al., 2024):
         linear input layer, K-step GCN-normalised propagation without
         transformations or activations, learnable layer weights initialised
         with RWR or Katz. Follows LARS-research/HL-GNN Planetoid/model.py.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.nn.models import JumpingKnowledge
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import scatter


class MLPEncoder(nn.Module):
    def __init__(self, in_ch, hid, num_layers=2, dropout=0.5):
        super().__init__()
        dims = [in_ch] + [hid] * num_layers
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout

    def forward(self, x, edge_index, pe=None):
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i < len(self.lins) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x


class GCNEncoder(nn.Module):
    def __init__(self, in_ch, hid, num_layers=2, dropout=0.5):
        super().__init__()
        dims = [in_ch] + [hid] * num_layers
        self.convs = nn.ModuleList(GCNConv(a, b, cached=False) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout

    def forward(self, x, edge_index, pe=None):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x


class GATEncoder(nn.Module):
    def __init__(self, in_ch, hid, num_layers=2, heads=4, dropout=0.5, att_dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList()
        d = in_ch
        for i in range(num_layers):
            last = i == num_layers - 1
            self.convs.append(GATConv(d, hid if last else hid // heads, heads=1 if last else heads,
                                      concat=not last, dropout=att_dropout))
            d = hid
        self.dropout = dropout

    def forward(self, x, edge_index, pe=None):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.dropout(F.elu(x), self.dropout, self.training)
        return x


class JKNetEncoder(nn.Module):
    def __init__(self, in_ch, hid, num_layers=4, mode='cat', dropout=0.5):
        super().__init__()
        dims = [in_ch] + [hid] * num_layers
        self.convs = nn.ModuleList(GCNConv(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.jk = JumpingKnowledge(mode, channels=hid, num_layers=num_layers)
        self.out = nn.Linear(hid * num_layers if mode == 'cat' else hid, hid)
        self.dropout = dropout

    def forward(self, x, edge_index, pe=None):
        xs = []
        for conv in self.convs:
            x = F.dropout(F.relu(conv(x, edge_index)), self.dropout, self.training)
            xs.append(x)
        return self.out(self.jk(xs))


def _normalized_adj(edge_index, num_nodes, add_self_loops=True):
    ei, w = gcn_norm(edge_index, None, num_nodes, add_self_loops=add_self_loops)
    return ei, w


def _propagate(x, ei, w):
    src, dst = ei
    return scatter(x[src] * w.view(-1, 1), dst, dim=0, dim_size=x.size(0), reduce='sum')


class DAGNNEncoder(nn.Module):
    def __init__(self, in_ch, hid, K=10, dropout=0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_ch, hid)
        self.lin2 = nn.Linear(hid, hid)
        self.proj = nn.Linear(hid, 1)
        self.K = K
        self.dropout = dropout

    def forward(self, x, edge_index, pe=None):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, self.dropout, self.training)
        x = self.lin2(x)
        ei, w = _normalized_adj(edge_index, x.size(0))
        hs = [x]
        for _ in range(self.K):
            x = _propagate(x, ei, w)
            hs.append(x)
        H = torch.stack(hs, dim=1)                       # [N, K+1, hid]
        s = torch.sigmoid(self.proj(H))                  # [N, K+1, 1]
        return (s * H).sum(dim=1)


class HLGNNEncoder(nn.Module):
    """Official HL-GNN encoder. Output dimension = input feature dimension."""

    def __init__(self, in_ch, K=20, alpha=0.2, init='RWR', dropout=0.5):
        super().__init__()
        self.K, self.alpha, self.init, self.dropout = K, alpha, init, dropout
        self.lin1 = nn.Linear(in_ch, in_ch)
        self.temp = nn.Parameter(torch.zeros(K + 1, dtype=torch.float64))
        self.reset_parameters()

    def reset_parameters(self):
        self.lin1.reset_parameters()
        K, a = self.K, self.alpha
        if self.init == 'RWR':
            t = a * (1 - a) ** np.arange(K + 1)
            t[-1] = (1 - a) ** K
            t = t / np.sum(np.abs(t))
        elif self.init == 'KI':
            t = a ** np.arange(K + 1)
        else:
            raise ValueError(self.init)
        self.temp.data = torch.tensor(t, dtype=torch.float64)

    def forward(self, x, edge_index, pe=None):
        x = F.dropout(x, self.dropout, self.training)
        x = self.lin1(x)
        ei, w = _normalized_adj(edge_index, x.size(0))
        temp = self.temp.to(x.dtype)
        hidden = x * temp[0]
        for k in range(self.K):
            x = _propagate(x, ei, w)
            hidden = hidden + temp[k + 1] * x
        return hidden


class HLGNNPredictor(nn.Module):
    """Official HL-GNN decoder (Hadamard product, MLP)."""

    def __init__(self, in_ch, hid, num_layers=3, dropout=0.5):
        super().__init__()
        dims = [in_ch] + [hid] * (num_layers - 1) + [1]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout

    def forward(self, z, edge_pairs):
        u, v = (edge_pairs[0], edge_pairs[1]) if edge_pairs.size(0) == 2 else (edge_pairs[:, 0], edge_pairs[:, 1])
        x = z[u] * z[v]
        for lin in self.lins[:-1]:
            x = F.dropout(F.relu(lin(x)), self.dropout, self.training)
        return self.lins[-1](x).squeeze(-1)   # logits; sigmoid applied in the loss and metrics
