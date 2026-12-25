"""Shared edge splits for the revision.

Every model (HL variants, HL-GNN, baselines) is trained and evaluated on the
same saved splits, so all rows of the results table see exactly the same
edges and the same negative pairs.

A split file holds, for one dataset, one split ratio and one split seed:
  train_pos  [E_train, 2]  undirected training edges, each stored once (u < v)
  valid_pos  [E_val, 2]    validation edges (u < v)
  valid_neg  [E_val, 2]    one negative pair per validation edge
  test_pos   [E_test, 2]   test edges (u < v)
  test_neg   [E_test, 2]   one negative pair per test edge
Negatives are node pairs that are NOT connected in the full graph. Validation
and test negatives are disjoint. Validation and test edges never enter the
message-passing graph.
"""
import os
import math
import numpy as np
import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, Amazon

RATIOS = {
    '70_10_20': (0.10, 0.20),   # BUDDY protocol (Chamberlain et al., 2023)
    '85_5_10': (0.05, 0.10),    # HL-GNN protocol (Zhang et al., 2024)
}
PLANETOID = ['Cora', 'Citeseer', 'Pubmed']
AMAZON = ['Photo', 'Computers']


def load_dataset(name, root='data', normalize_features=True):
    transform = T.NormalizeFeatures() if normalize_features else None
    if name in PLANETOID:
        return Planetoid(os.path.join(root, 'Planetoid'), name, transform=transform)
    if name in AMAZON:
        return Amazon(os.path.join(root, 'Amazon'), name, transform=transform)
    raise ValueError(name)


def unique_undirected_edges(edge_index):
    """Return each undirected edge once as (u, v) with u < v, self-loops removed."""
    row, col = edge_index
    mask = row != col
    row, col = row[mask], col[mask]
    u = torch.minimum(row, col)
    v = torch.maximum(row, col)
    e = torch.stack([u, v], dim=1)
    e = torch.unique(e, dim=0)
    return e


def _sample_negatives(num_nodes, forbidden, n, rng):
    """Uniformly sample n distinct pairs (u < v) that are not in `forbidden` (a set of u*N+v codes)."""
    out = set()
    while len(out) < n:
        need = (n - len(out)) * 2 + 100
        u = rng.integers(0, num_nodes, need)
        v = rng.integers(0, num_nodes, need)
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        for a, b in zip(lo, hi):
            if a == b:
                continue
            code = int(a) * num_nodes + int(b)
            if code in forbidden or code in out:
                continue
            out.add(code)
            if len(out) == n:
                break
    codes = np.fromiter(out, dtype=np.int64)
    codes.sort()
    rng.shuffle(codes)
    return torch.from_numpy(np.stack([codes // num_nodes, codes % num_nodes], axis=1))


def make_split(data, ratio, seed):
    val_frac, test_frac = RATIOS[ratio]
    edges = unique_undirected_edges(data.edge_index)
    num_nodes = data.num_nodes
    E = edges.size(0)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(E, generator=g)
    edges = edges[perm]
    n_v = int(math.floor(val_frac * E))
    n_t = int(math.floor(test_frac * E))
    valid_pos = edges[:n_v]
    test_pos = edges[n_v:n_v + n_t]
    train_pos = edges[n_v + n_t:]

    forbidden = set((edges[:, 0] * num_nodes + edges[:, 1]).tolist())
    rng = np.random.default_rng(seed)
    neg = _sample_negatives(num_nodes, forbidden, n_v + n_t, rng)
    valid_neg, test_neg = neg[:n_v], neg[n_v:]

    return {
        'train_pos': train_pos, 'valid_pos': valid_pos, 'valid_neg': valid_neg,
        'test_pos': test_pos, 'test_neg': test_neg,
        'meta': {'ratio': ratio, 'seed': seed, 'num_nodes': num_nodes,
                 'num_undirected_edges': E},
    }


def split_path(split_dir, dataset, ratio, seed):
    return os.path.join(split_dir, ratio, f'{dataset}_s{seed}.pt')


def get_split(dataset_name, ratio, seed, split_dir='splits', data_root='data'):
    """Load the saved split, or create and save it the first time."""
    path = split_path(split_dir, dataset_name, ratio, seed)
    if os.path.exists(path):
        return torch.load(path)
    ds = load_dataset(dataset_name, data_root, normalize_features=False)
    split = make_split(ds[0], ratio, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(split, path)
    return split


def check_split(split):
    """Sanity checks: no overlap between parts, negatives are true non-edges."""
    N = split['meta']['num_nodes']
    code = lambda e: set((e[:, 0] * N + e[:, 1]).tolist())
    tr, va, te = code(split['train_pos']), code(split['valid_pos']), code(split['test_pos'])
    vn, tn = code(split['valid_neg']), code(split['test_neg'])
    pos = tr | va | te
    assert not (tr & va) and not (tr & te) and not (va & te), 'positive parts overlap'
    assert not (vn & pos) and not (tn & pos), 'a negative is a real edge'
    assert not (vn & tn), 'validation and test negatives overlap'
    assert len(vn) == len(va) and len(tn) == len(te), 'not one negative per positive'
    return True


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Create and check the shared splits.')
    p.add_argument('--datasets', nargs='+', default=PLANETOID + AMAZON)
    p.add_argument('--ratio', default='70_10_20', choices=list(RATIOS))
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--split_dir', default='splits')
    p.add_argument('--data_root', default='data')
    a = p.parse_args()
    for d in a.datasets:
        for s in a.seeds:
            sp = get_split(d, a.ratio, s, a.split_dir, a.data_root)
            check_split(sp)
            m = sp['meta']
            print(f"{d} {a.ratio} seed {s}: {m['num_undirected_edges']} edges -> "
                  f"train {len(sp['train_pos'])}, valid {len(sp['valid_pos'])}, test {len(sp['test_pos'])}")
