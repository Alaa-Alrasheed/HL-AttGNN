"""SEAL (Zhang & Chen, 2018) on the shared splits, adapted from PyG's
examples/seal_link_pred.py: 2-hop enclosing subgraphs, DRNL node labels and a
DGCNN classifier. Results use the same metrics, selection rule and JSON format
as run.py. Intended for Cora, Citeseer and Pubmed; Amazon is too large for SEAL.

  python seal.py --dataset Cora --seeds 0 1 2
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse.csgraph import shortest_path
from torch.nn import BCEWithLogitsLoss, Conv1d, MaxPool1d, ModuleList
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MLP, GCNConv, SortAggregation
from torch_geometric.utils import k_hop_subgraph, to_scipy_sparse_matrix, to_undirected, negative_sampling

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splits import get_split, load_dataset, PLANETOID, RATIOS  # noqa: E402
from metrics import link_metrics  # noqa: E402


def drnl(adj, src, dst, num_nodes):
    src, dst = (dst, src) if src > dst else (src, dst)
    idx = list(range(src)) + list(range(src + 1, num_nodes))
    adj_wo_src = adj[idx, :][:, idx]
    idx = list(range(dst)) + list(range(dst + 1, num_nodes))
    adj_wo_dst = adj[idx, :][:, idx]
    d_src = shortest_path(adj_wo_dst, directed=False, unweighted=True, indices=src)
    d_src = np.insert(d_src, dst, 0, axis=0)
    d_src = torch.from_numpy(d_src)
    d_dst = shortest_path(adj_wo_src, directed=False, unweighted=True, indices=dst - 1)
    d_dst = np.insert(d_dst, src, 0, axis=0)
    d_dst = torch.from_numpy(d_dst)
    dist = d_src + d_dst
    dist_over_2, dist_mod_2 = dist // 2, dist % 2
    z = 1 + torch.min(d_src, d_dst)
    z += dist_over_2 * (dist_over_2 + dist_mod_2 - 1)
    z[src] = 1.
    z[dst] = 1.
    z[torch.isnan(z)] = 0.
    return z.to(torch.long)


def extract(edge_index, x, pairs, label, num_hops=2):
    out = []
    for src, dst in pairs.tolist():
        sub_nodes, sub_ei, mapping, _ = k_hop_subgraph([src, dst], num_hops, edge_index, relabel_nodes=True)
        s, d = mapping.tolist()
        # remove the target link from the subgraph
        m1 = (sub_ei[0] != s) | (sub_ei[1] != d)
        m2 = (sub_ei[0] != d) | (sub_ei[1] != s)
        sub_ei = sub_ei[:, m1 & m2]
        adj = to_scipy_sparse_matrix(sub_ei, num_nodes=sub_nodes.size(0)).tocsr()
        z = drnl(adj, s, d, sub_nodes.size(0))
        out.append(Data(x=x[sub_nodes], z=z, edge_index=sub_ei, y=label))
    return out


class DGCNN(torch.nn.Module):
    def __init__(self, in_ch, max_z, train_ds, hidden=32, num_layers=3, gnn=GCNConv, k=0.6):
        super().__init__()
        if k < 1:
            nn_ = sorted([d.num_nodes for d in train_ds])
            k = nn_[int(math.ceil(k * len(nn_))) - 1]
            k = int(max(10, k))
        self.z_emb = torch.nn.Embedding(max_z, hidden)
        self.convs = ModuleList([gnn(in_ch + hidden, hidden)] + [gnn(hidden, hidden) for _ in range(num_layers - 1)]
                                + [gnn(hidden, 1)])
        self.pool = SortAggregation(k)
        conv1_ch, conv2_ch = 16, 32
        total = hidden * num_layers + 1
        self.conv1 = Conv1d(1, conv1_ch, total, total)
        self.maxpool1d = MaxPool1d(2, 2)
        self.conv2 = Conv1d(conv1_ch, conv2_ch, 5, 1)
        dense = int((k - 2) / 2 + 1)
        dense = (dense - 5 + 1) * conv2_ch
        self.mlp = MLP([dense, 128, 1], dropout=0.5, norm=None)

    def forward(self, x, z, edge_index, batch):
        x = torch.cat([x, self.z_emb(z)], dim=-1)
        xs = [x]
        for conv in self.convs:
            xs += [conv(xs[-1], edge_index).tanh()]
        x = torch.cat(xs[1:], dim=-1)
        x = self.pool(x, batch)
        x = x.unsqueeze(1)
        x = self.conv1(x).relu()
        x = self.maxpool1d(x)
        x = self.conv2(x).relu()
        x = x.view(x.size(0), -1)
        return self.mlp(x).view(-1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for d in loader:
        d = d.to(device)
        out.append(model(d.x, d.z, d.edge_index, d.batch).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=PLANETOID)
    ap.add_argument('--ratio', default='70_10_20', choices=list(RATIOS))
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--out_dir', default='results')
    ap.add_argument('--split_dir', default='splits')
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    out = os.path.join(args.out_dir, args.ratio, args.dataset, 'SEAL')
    os.makedirs(out, exist_ok=True)
    x = load_dataset(args.dataset, args.data_root, normalize_features=True)[0].x
    print(f'== {args.dataset} | SEAL | split {args.ratio} | device {gpu}')
    for seed in args.seeds:
        path = os.path.join(out, f'seed{seed}.json')
        if os.path.exists(path) and not args.overwrite:
            print(f'  seed {seed}: already done, skipping')
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        sp = get_split(args.dataset, args.ratio, seed, args.split_dir, args.data_root)
        N = sp['meta']['num_nodes']
        ei = to_undirected(sp['train_pos'].t(), num_nodes=N)
        tr_neg = negative_sampling(ei, num_nodes=N, num_neg_samples=sp['train_pos'].size(0)).t()
        sets = {'train': extract(ei, x, sp['train_pos'], 1.) + extract(ei, x, tr_neg, 0.)}
        for part in ['valid', 'test']:
            sets[f'{part}_pos'] = extract(ei, x, sp[f'{part}_pos'], 1.)
            sets[f'{part}_neg'] = extract(ei, x, sp[f'{part}_neg'], 0.)
        max_z = max(int(d.z.max()) for v in sets.values() for d in v) + 1
        print(f'  seed {seed}: subgraphs extracted in {time.time() - t0:.0f}s')
        loaders = {k: DataLoader(v, batch_size=32, shuffle=(k == 'train')) for k, v in sets.items()}
        model = DGCNN(x.size(1), max_z, sets['train']).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        crit = BCEWithLogitsLoss()
        best, best_ep, hist, ep_times = None, None, [], []
        for ep in range(1, args.epochs + 1):
            model.train()
            ts = time.time()
            for d in loaders['train']:
                d = d.to(device)
                opt.zero_grad()
                loss = crit(model(d.x, d.z, d.edge_index, d.batch), d.y.float())
                loss.backward()
                opt.step()
            ep_times.append(time.time() - ts)
            r = {p: link_metrics(predict(model, loaders[f'{p}_pos'], device), predict(model, loaders[f'{p}_neg'], device))
                 for p in ['valid', 'test']}
            hist.append({'epoch': ep, 'val_hits100': r['valid']['Hits@100'], 'val_auc': r['valid']['AUC'],
                         'test_hits100': r['test']['Hits@100'], 'test_auc': r['test']['AUC']})
            if best is None or r['valid']['Hits@100'] > best['valid']['Hits@100']:
                best, best_ep = r, ep
        rec = {'dataset': args.dataset, 'model': 'SEAL', 'run_name': 'SEAL', 'ratio': args.ratio, 'seed': seed,
               'device': gpu, 'valid': best['valid'], 'test': best['test'], 'best_epoch': best_ep, 'history': hist,
               'efficiency': {'params_total': sum(p.numel() for p in model.parameters()),
                              'mean_train_epoch_s': float(np.mean(ep_times)), 'run_time_s': time.time() - t0}}
        with open(path, 'w') as f:
            json.dump(rec, f)
        print(f"  seed {seed}: test Hits@100 {best['test']['Hits@100']:.4f} AUC {best['test']['AUC']:.4f} "
              f"(best epoch {best_ep}, {time.time() - t0:.0f}s)")


if __name__ == '__main__':
    main()
