"""Summaries for the revision, read from the per-seed JSON files written by run.py and seal.py.

  python analysis.py table        --ratio 70_10_20             # mean +- std per model and dataset
  python analysis.py significance --ratio 70_10_20 --a Attn_K8_hl_hadamard --b HLGNN_K20 --dataset Cora
  python analysis.py efficiency   --ratio 70_10_20
  python analysis.py homophily
  python analysis.py attention    --ratio 70_10_20 --datasets Cora Pubmed --run Attn_K8_hl_hadamard

Significance tests are paired over seeds, because seed s of every model uses the same split s.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

METRICS = ['Hits@10', 'Hits@50', 'Hits@100', 'MRR', 'AUC']
DATASETS = ['Cora', 'Citeseer', 'Pubmed', 'Photo', 'Computers']


def load_runs(results_dir, ratio):
    runs = {}
    for f in glob.glob(os.path.join(results_dir, ratio, '*', '*', 'seed*.json')):
        if f.endswith('_model.pt'):
            continue
        r = json.load(open(f))
        runs.setdefault((r['dataset'], r['run_name']), {})[r['seed']] = r
    return runs


def table(results_dir, ratio, metrics, csv_path=None):
    import pandas as pd
    runs = load_runs(results_dir, ratio)
    rows = []
    for (ds, name), seeds in sorted(runs.items()):
        row = {'dataset': ds, 'model': name, 'n_seeds': len(seeds)}
        for m in metrics:
            v = np.array([s['test'][m] for s in seeds.values()]) * 100
            row[m] = f'{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}'
        rows.append(row)
    df = pd.DataFrame(rows)
    if csv_path:
        df.to_csv(csv_path, index=False)
    return df


def significance(results_dir, ratio, a, b, dataset, metric):
    from scipy import stats
    runs = load_runs(results_dir, ratio)
    ra, rb = runs.get((dataset, a), {}), runs.get((dataset, b), {})
    seeds = sorted(set(ra) & set(rb))
    if len(seeds) < 2:
        return {'error': f'need at least 2 shared seeds, found {len(seeds)}'}
    x = np.array([ra[s]['test'][metric] for s in seeds]) * 100
    y = np.array([rb[s]['test'][metric] for s in seeds]) * 100
    out = {'dataset': dataset, 'metric': metric, 'a': a, 'b': b, 'n_seeds': len(seeds),
           'mean_a': x.mean(), 'mean_b': y.mean(), 'mean_diff': (x - y).mean(),
           't_test_p': float(stats.ttest_rel(x, y).pvalue)}
    try:
        out['wilcoxon_p'] = float(stats.wilcoxon(x, y).pvalue)
    except ValueError as e:   # e.g. all differences zero
        out['wilcoxon_p'] = None
        out['note'] = str(e)
    return out


def efficiency(results_dir, ratio):
    import pandas as pd
    runs = load_runs(results_dir, ratio)
    rows = []
    for (ds, name), seeds in sorted(runs.items()):
        eff = [s.get('efficiency', {}) for s in seeds.values()]
        mem = [e.get('peak_gpu_mem_mb') for e in eff if e.get('peak_gpu_mem_mb')]
        ept = [e.get('mean_train_epoch_s') for e in eff if e.get('mean_train_epoch_s')]
        devs = sorted({s.get('device') for s in seeds.values()})
        rows.append({'dataset': ds, 'model': name, 'params': eff[0].get('params_total'),
                     'train_s_per_epoch': round(float(np.mean(ept)), 4) if ept else None,
                     'peak_gpu_mem_MB': round(float(np.mean(mem)), 1) if mem else None,
                     'gpus': ', '.join(map(str, devs))})
    return pd.DataFrame(rows)


def homophily(data_root):
    from torch_geometric.utils import homophily as hom
    from splits import load_dataset
    out = {}
    for d in DATASETS:
        g = load_dataset(d, data_root, normalize_features=False)[0]
        out[d] = {'edge_homophily': float(hom(g.edge_index, g.y, method='edge')),
                  'node_homophily': float(hom(g.edge_index, g.y, method='node'))}
    return out


def attention(results_dir, ratio, datasets, run, split_dir, data_root, seeds=None):
    """Normalised attention entropy of the trained HL-AttGNN, per layer and head.

    For each node, entropy of its incoming attention weights divided by log(in-degree):
    1.0 = uniform attention over neighbours (like mean aggregation), lower = more selective.
    Requires models saved with run.py --save_model.
    """
    import torch
    from torch_geometric.utils import to_undirected, scatter
    from splits import get_split, load_dataset
    import run as R
    out = {}
    for ds in datasets:
        files = sorted(glob.glob(os.path.join(results_dir, ratio, ds, run, 'seed*_model.pt')))
        if seeds is not None:
            files = [f for f in files if int(os.path.basename(f)[4:].split('_')[0]) in seeds]
        per_seed = []
        for f in files:
            seed = int(os.path.basename(f)[4:].split('_')[0])
            rec = json.load(open(f.replace('_model.pt', '.json')))
            cfg = rec['config']
            g = load_dataset(ds, data_root, normalize_features=True)[0]
            sp = get_split(ds, ratio, seed, split_dir, data_root)
            ei = to_undirected(sp['train_pos'].t(), num_nodes=g.num_nodes)
            a = argparse.Namespace(model='Attn', original_mpnn=False)
            enc, _ = R.build_model(a, cfg, g.num_features)
            enc.load_state_dict(torch.load(f, map_location='cpu')['enc'])
            enc.eval()
            layers = []
            with torch.no_grad():
                z = enc.input_lin(g.x)
                if enc.use_activation:
                    z = torch.relu(z)
                for l in range(enc.num_layers):
                    zl, (aei, alpha) = enc.gats[l](z, ei, return_attention_weights=True)
                    dst = aei[1]
                    ent = scatter(-(alpha * torch.log(alpha.clamp_min(1e-12))), dst, dim=0,
                                  dim_size=g.num_nodes, reduce='sum')                  # [N, heads]
                    deg = scatter(torch.ones_like(dst, dtype=torch.float), dst, dim=0, dim_size=g.num_nodes)
                    mask = deg > 1
                    norm = ent[mask] / torch.log(deg[mask]).unsqueeze(1)
                    layers.append(norm.mean(0).tolist())                               # per head
                    zl = enc.norms[l](zl)
                    if enc.use_activation:
                        zl = torch.relu(zl)
                    z = zl + z
            per_seed.append(layers)
        if per_seed:
            arr = np.array(per_seed)                    # [seeds, layers, heads]
            out[ds] = {'n_seeds': len(per_seed),
                       'mean_norm_entropy_per_layer': arr.mean(axis=(0, 2)).round(4).tolist(),
                       'per_layer_per_head': arr.mean(axis=0).round(4).tolist(),
                       'overall_mean': float(arr.mean())}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['table', 'significance', 'efficiency', 'homophily', 'attention'])
    ap.add_argument('--results_dir', default='results')
    ap.add_argument('--split_dir', default='splits')
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--ratio', default='70_10_20')
    ap.add_argument('--metrics', nargs='+', default=METRICS)
    ap.add_argument('--a')
    ap.add_argument('--b')
    ap.add_argument('--dataset')
    ap.add_argument('--metric', default=None)
    ap.add_argument('--datasets', nargs='+', default=['Cora', 'Pubmed'])
    ap.add_argument('--run', default=None)
    ap.add_argument('--csv', default=None)
    a = ap.parse_args()
    import pandas as pd
    pd.set_option('display.width', 200)
    pd.set_option('display.max_rows', 500)
    if a.what == 'table':
        print(table(a.results_dir, a.ratio, a.metrics, a.csv).to_string(index=False))
    elif a.what == 'significance':
        m = a.metric or ('AUC' if a.dataset in ('Photo', 'Computers') else 'Hits@100')
        print(json.dumps(significance(a.results_dir, a.ratio, a.a, a.b, a.dataset, m), indent=2))
    elif a.what == 'efficiency':
        print(efficiency(a.results_dir, a.ratio).to_string(index=False))
    elif a.what == 'homophily':
        print(json.dumps(homophily(a.data_root), indent=2))
    elif a.what == 'attention':
        print(json.dumps(attention(a.results_dir, a.ratio, a.datasets, a.run, a.split_dir, a.data_root), indent=2))
