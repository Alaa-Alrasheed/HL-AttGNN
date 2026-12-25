"""Revision runner: train and evaluate one model on one dataset over several seeds.

Seed s uses shared split s (see splits.py) and model initialisation seed s.
The reported epoch is the one with the best VALIDATION score (Hits@100 on
Cora/Citeseer/Pubmed, AUC on Photo/Computers, as in the paper). Test scores are
only read at that epoch. Each seed is saved to its own JSON file as soon as it
finishes; seeds whose file already exists are skipped, so a disconnected Colab
session can simply be re-run.

Examples
  python run.py --dataset Cora --model Attn --seeds 0 1 2
  python run.py --dataset Cora --model Attn --layers 0            # K = 0
  python run.py --dataset Cora --model Attn --readout last        # ablation
  python run.py --dataset Cora --model GT --decoder concat        # stronger decoder
  python run.py --dataset Cora --model HLGNN
  python run.py --dataset Cora --model CN                         # heuristic, no training
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling, degree, to_undirected

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splits import get_split, load_dataset, PLANETOID, AMAZON, RATIOS  # noqa: E402
from metrics import link_metrics  # noqa: E402
import models_rev as M  # noqa: E402
import baselines as B  # noqa: E402

HL_MODELS = ['Attn', 'MPNN', 'GT']
TRAINED_BASELINES = ['MLP', 'GCN', 'GAT', 'JKNet', 'DAGNN', 'HLGNN']
HEURISTICS = ['random', 'feat_cos', 'CN', 'RA']
ALL_MODELS = HL_MODELS + TRAINED_BASELINES + HEURISTICS

# Settings from the HL-AttGNN README (the configurations behind the paper).
# GT on Pubmed has no README command; it uses the Pubmed Attn settings (assumption).
_P = dict(mlp_layers=2, mlp_hidden=256, wd=1e-4, epochs=300)
PRESETS = {
    ('Attn', 'Cora'): dict(_P, layers=8, hidden=256, heads=4, dropout=0.3, att_dropout=0.2, layer_dropout=0.1, lr=1e-3),
    ('Attn', 'Citeseer'): dict(_P, layers=8, hidden=256, heads=4, dropout=0.3, att_dropout=0.2, layer_dropout=0.1, lr=1e-3),
    ('Attn', 'Pubmed'): dict(_P, layers=6, hidden=512, heads=2, dropout=0.5, att_dropout=0.4, layer_dropout=0.1, lr=5e-4),
    ('MPNN', 'Cora'): dict(_P, layers=8, hidden=256, dropout=0.3, lr=1e-3),
    ('MPNN', 'Citeseer'): dict(_P, layers=8, hidden=256, dropout=0.3, lr=1e-3),
    ('MPNN', 'Pubmed'): dict(_P, layers=6, hidden=512, dropout=0.5, lr=5e-4),
    ('GT', 'Cora'): dict(_P, layers=6, hidden=256, heads=2, dropout=0.3, att_dropout=0.2, drop_path=0.2, lr=1e-3),
    ('GT', 'Citeseer'): dict(_P, layers=6, hidden=256, heads=2, dropout=0.3, att_dropout=0.2, drop_path=0.2, lr=1e-3),
    ('GT', 'Pubmed'): dict(_P, layers=6, hidden=512, heads=2, dropout=0.5, att_dropout=0.4, drop_path=0.2, lr=5e-4),
}
for _ds, _ratio in [('Photo', 1.0), ('Computers', 5.0)]:
    _A = dict(_P, layers=6, hidden=512, dropout=0.15, lr=1e-3, neg_ratio=_ratio, epochs=100)
    PRESETS[('Attn', _ds)] = dict(_A, heads=2, att_dropout=0.2, layer_dropout=0.1)
    PRESETS[('MPNN', _ds)] = dict(_A)
    PRESETS[('GT', _ds)] = dict(_A, heads=2, att_dropout=0.2, drop_path=0.2)

# Official HL-GNN commands (LARS-research/HL-GNN README).
HLGNN_PRESETS = {
    'Cora': dict(K=20, alpha=0.2, init='RWR', mlp_layers=3, mlp_hidden=8192, dropout=0.5, epochs=100),
    'Citeseer': dict(K=20, alpha=0.2, init='RWR', mlp_layers=2, mlp_hidden=8192, dropout=0.5, epochs=100),
    'Pubmed': dict(K=20, alpha=0.2, init='KI', mlp_layers=3, mlp_hidden=512, dropout=0.6, epochs=300),
    'Photo': dict(K=20, alpha=0.2, init='RWR', mlp_layers=3, mlp_hidden=512, dropout=0.6, epochs=200),
    'Computers': dict(K=20, alpha=0.2, init='RWR', mlp_layers=3, mlp_hidden=512, dropout=0.6, epochs=200),
}
# Generic baselines: fixed, common settings (not tuned).
BASE_PRESET = dict(hidden=256, dropout=0.5, lr=1e-3, wd=0.0, mlp_layers=2, mlp_hidden=256, epochs=300)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(*mods):
    return sum(p.numel() for m in mods for p in m.parameters() if p.requires_grad)


def degree_pe(edge_index, num_nodes):
    deg = degree(edge_index[0], num_nodes=num_nodes).float()
    pe = torch.log1p(deg).unsqueeze(-1)
    return (pe - pe.mean()) / (pe.std() + 1e-12)


def hard_negative_sampling(edge_index, num_nodes, num_neg, device):
    """Degree-biased negatives used by the original HL-AttGNN training on Planetoid."""
    deg = degree(edge_index[1], num_nodes=num_nodes).to(device)
    prob = deg / deg.sum()
    neg_v = torch.multinomial(prob, num_neg, replacement=True)
    neg_u = torch.randint(0, num_nodes, (num_neg,), device=device)
    return torch.stack([neg_u, neg_v], dim=0)


def build_config(args):
    ds, mdl = args.dataset, args.model
    if mdl in HL_MODELS:
        cfg = dict(PRESETS[(mdl, ds)])
    elif mdl == 'HLGNN':
        cfg = dict(HLGNN_PRESETS[ds], lr=1e-3, wd=0.0)
    elif mdl in TRAINED_BASELINES:
        cfg = dict(BASE_PRESET)
        if ds in AMAZON:
            cfg['epochs'] = 100   # same budget as the HL variants on Amazon
    else:
        cfg = {}
    cfg.setdefault('neg_ratio', 1.0)
    for k in ['layers', 'epochs', 'hidden', 'mlp_hidden', 'lr', 'dropout']:
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    if mdl == 'HLGNN' and args.layers is not None:
        cfg['K'] = args.layers
    # Training loss: the original HL-AttGNN uses a margin loss with degree-biased
    # negatives on Planetoid, and BCE with uniform negatives on Amazon. Everything
    # else uses BCE with uniform negatives.
    cfg['loss'] = 'attn_hinge' if (mdl == 'Attn' and ds in PLANETOID and not args.attn_bce) else 'bce'
    # Batch over supervision edges: the original Planetoid code takes one step per
    # epoch with all training edges; HL-GNN uses batches of 65,536.
    if args.batch_size:
        cfg['batch_size'] = args.batch_size
    elif mdl == 'HLGNN':
        cfg['batch_size'] = 65536
    elif ds in AMAZON:
        cfg['batch_size'] = 65536
    else:
        cfg['batch_size'] = 0   # 0 = all training edges in one step
    cfg['select'] = 'Hits@100' if ds in PLANETOID else 'AUC'
    cfg['readout'] = args.readout
    cfg['decoder'] = args.decoder
    cfg['pe'] = args.pe if mdl == 'GT' else 'none'
    return cfg


def build_model(args, cfg, in_ch):
    m = args.model
    if m == 'Attn':
        enc = M.HLAttention(in_ch, cfg['hidden'], cfg['layers'], heads=cfg['heads'], att_dropout=cfg['att_dropout'],
                            layer_dropout=cfg['layer_dropout'], use_activation=True, readout=cfg['readout'])
    elif m == 'MPNN':
        enc = M.HLMPNN(in_ch, cfg['hidden'], cfg['layers'], msg_hidden=128, use_activation=False,
                       readout=cfg['readout'], fix_mpnn_selfloops=not args.original_mpnn)
    elif m == 'GT':
        enc = M.HLGT(in_ch, cfg['hidden'], cfg['layers'], heads=cfg['heads'], att_dropout=cfg['att_dropout'],
                     drop_path=cfg['drop_path'], pe_dim=1 if cfg['pe'] == 'degree' else 0,
                     use_activation=True, readout=cfg['readout'])
    elif m == 'MLP':
        enc = B.MLPEncoder(in_ch, cfg['hidden'], 2, cfg['dropout'])
    elif m == 'GCN':
        enc = B.GCNEncoder(in_ch, cfg['hidden'], 2, cfg['dropout'])
    elif m == 'GAT':
        enc = B.GATEncoder(in_ch, cfg['hidden'], 2, heads=4, dropout=cfg['dropout'])
    elif m == 'JKNet':
        enc = B.JKNetEncoder(in_ch, cfg['hidden'], 4, 'cat', cfg['dropout'])
    elif m == 'DAGNN':
        enc = B.DAGNNEncoder(in_ch, cfg['hidden'], K=10, dropout=cfg['dropout'])
    elif m == 'HLGNN':
        enc = B.HLGNNEncoder(in_ch, cfg['K'], cfg['alpha'], cfg['init'], cfg['dropout'])
        dec = B.HLGNNPredictor(in_ch, cfg['mlp_hidden'], cfg['mlp_layers'], cfg['dropout'])
        return enc, dec
    else:
        raise ValueError(m)
    dec = M.LinkPredictor(cfg['hidden'], cfg['mlp_layers'], cfg['mlp_hidden'],
                          cfg['dropout'] if m in HL_MODELS else 0.0, decoder=cfg['decoder'])
    return enc, dec


def make_optimizer(enc, dec, cfg, model_name):
    if model_name in HL_MODELS:   # same scheme as the original main.py
        beta = [p for n, p in enc.named_parameters() if 'beta' in n]
        other = [p for n, p in enc.named_parameters() if 'beta' not in n] + list(dec.parameters())
        groups = [{'params': other, 'lr': cfg['lr'], 'weight_decay': cfg['wd']}]
        if beta:
            groups.append({'params': beta, 'lr': 0.05, 'weight_decay': 0.0})
        return torch.optim.AdamW(groups) if cfg['wd'] > 0 else torch.optim.Adam(groups)
    return torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=cfg['lr'], weight_decay=cfg['wd'])


def embed(enc, data, cfg, train):
    h = enc(data.x, data.edge_index, pe=getattr(data, 'pe', None))
    if cfg['loss'] == 'attn_hinge':
        h = F.normalize(h, p=2, dim=1)
        if train:
            h = F.dropout(h, p=0.2, training=True)
    return h


def score(dec, h, pairs, cfg, chunk=200000):
    out = []
    for i in range(0, pairs.size(0), chunk):
        p = pairs[i:i + chunk].t()
        s = dec(h, p)
        if cfg['loss'] == 'attn_hinge':
            s = s / 0.5
        out.append(s)
    return torch.cat(out)


def train_epoch(enc, dec, data, sup, opt, cfg):
    enc.train()
    dec.train()
    n = sup.size(0)
    bs = cfg['batch_size'] or n
    perm = torch.randperm(n, device=sup.device)
    total, steps = 0.0, 0
    for i in range(0, n, bs):
        pos = sup[perm[i:i + bs]].t()
        opt.zero_grad()
        h = embed(enc, data, cfg, train=True)
        if cfg['loss'] == 'attn_hinge':
            neg = hard_negative_sampling(data.edge_index, data.num_nodes, pos.size(1), pos.device)
            pl = dec(h, pos) / 0.5
            nl = dec(h, neg) / 0.5
            loss = torch.mean(F.relu(1.0 - pl + nl))
        else:
            num_neg = int(round(cfg['neg_ratio'] * pos.size(1)))
            neg = negative_sampling(data.edge_index, num_nodes=data.num_nodes, num_neg_samples=num_neg)
            pl, nl = dec(h, pos), dec(h, neg)
            loss = F.binary_cross_entropy_with_logits(pl, torch.ones_like(pl)) + \
                F.binary_cross_entropy_with_logits(nl, torch.zeros_like(nl))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        opt.step()
        total += loss.item()
        steps += 1
    return total / steps


@torch.no_grad()
def evaluate(enc, dec, data, split, cfg):
    enc.eval()
    dec.eval()
    h = embed(enc, data, cfg, train=False)
    res = {}
    for part in ['valid', 'test']:
        pos = score(dec, h, split[f'{part}_pos'], cfg).float().cpu()
        neg = score(dec, h, split[f'{part}_neg'], cfg).float().cpu()
        res[part] = link_metrics(pos, neg)
    return res


def heuristic_scores(name, data, pairs, seed):
    N = data.num_nodes
    if name == 'random':
        g = torch.Generator().manual_seed(seed)
        return torch.rand(pairs.size(0), generator=g)
    if name == 'feat_cos':
        x = F.normalize(data.x_raw, p=2, dim=1)
        return (x[pairs[:, 0]] * x[pairs[:, 1]]).sum(1)
    import scipy.sparse as sp
    ei = data.edge_index.cpu().numpy()
    A = sp.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(N, N))
    A.data[:] = 1.0
    u, v = pairs[:, 0].numpy(), pairs[:, 1].numpy()
    if name == 'CN':
        s = np.asarray(A[u].multiply(A[v]).sum(1)).flatten()
    elif name == 'RA':
        d = np.asarray(A.sum(1)).flatten()
        inv = np.where(d > 0, 1.0 / np.maximum(d, 1), 0.0)
        s = np.asarray(A[u].multiply(A[v]).multiply(inv[None, :]).sum(1)).flatten()
    else:
        raise ValueError(name)
    return torch.from_numpy(s).float()


def run_name(args, cfg):
    if args.model in HEURISTICS:
        return args.model
    if args.model == 'HLGNN':
        name = f"HLGNN_K{cfg['K']}"
    elif args.model in HL_MODELS:
        name = f"{args.model}_K{cfg['layers']}_{cfg['readout']}_{cfg['decoder']}"
        if args.model == 'GT' and cfg['pe'] == 'none':
            name += '_nope'
        if args.model == 'Attn' and args.attn_bce:
            name += '_bce'
        if args.model == 'MPNN' and args.original_mpnn:
            name += '_origmpnn'
    else:
        name = args.model
    if args.hidden is not None:
        name += f"_h{cfg['hidden']}"
    if args.mlp_hidden is not None:
        name += f"_m{cfg['mlp_hidden']}"
    if args.epochs is not None:
        name += f"_ep{cfg['epochs']}"
    if args.patience:
        name += f"_pat{args.patience}"
    return name + (f'_{args.tag}' if args.tag else '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=PLANETOID + AMAZON)
    ap.add_argument('--model', required=True, choices=ALL_MODELS)
    ap.add_argument('--ratio', default='70_10_20', choices=list(RATIOS))
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--out_dir', default='results')
    ap.add_argument('--split_dir', default='splits')
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--layers', type=int, default=None, help='propagation depth K (0 = no message passing)')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--hidden', type=int, default=None)
    ap.add_argument('--mlp_hidden', type=int, default=None, help='width of the prediction MLP (HL-GNN: its 8192/512)')
    ap.add_argument('--patience', type=int, default=0,
                    help='early stopping: stop after this many epochs without a better validation score (0 = off)')
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--dropout', type=float, default=None)
    ap.add_argument('--batch_size', type=int, default=None)
    ap.add_argument('--readout', default='hl', choices=['hl', 'last'])
    ap.add_argument('--decoder', default='hadamard', choices=['hadamard', 'concat'])
    ap.add_argument('--pe', default='degree', choices=['degree', 'none'], help='GT only; use none for K = 0')
    ap.add_argument('--attn_bce', action='store_true', help='train Attn with BCE on Planetoid too')
    ap.add_argument('--original_mpnn', action='store_true', help='keep the original MPNN self-loop mismatch')
    ap.add_argument('--checkpoint', default='auto', choices=['auto', 'on', 'off'],
                    help='per-layer gradient checkpointing; auto = on for Photo/Computers')
    ap.add_argument('--save_model', action='store_true', help='save best-epoch weights (for attention analysis)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = build_config(args)
    cfg['patience'] = args.patience
    name = run_name(args, cfg)
    out = os.path.join(args.out_dir, args.ratio, args.dataset, name)
    os.makedirs(out, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    print(f'== {args.dataset} | {name} | split {args.ratio} | device {gpu}')

    normalize = args.model != 'HLGNN'   # the official HL-GNN uses raw features
    ds = load_dataset(args.dataset, args.data_root, normalize_features=normalize)
    base = ds[0]
    x_raw = load_dataset(args.dataset, args.data_root, normalize_features=False)[0].x

    for seed in args.seeds:
        path = os.path.join(out, f'seed{seed}.json')
        if os.path.exists(path) and not args.overwrite:
            print(f'  seed {seed}: already done, skipping')
            continue
        split = get_split(args.dataset, args.ratio, seed, args.split_dir, args.data_root)
        data = base.clone()
        data.x_raw = x_raw
        data.edge_index = to_undirected(split['train_pos'].t(), num_nodes=data.num_nodes)
        data.pe = degree_pe(data.edge_index, data.num_nodes) if cfg['pe'] == 'degree' else None
        t0 = time.time()
        rec = {'dataset': args.dataset, 'model': args.model, 'run_name': name, 'ratio': args.ratio,
               'seed': seed, 'config': dict(cfg, checkpoint=args.checkpoint), 'device': gpu,
               'num_valid': len(split['valid_pos']), 'num_test': len(split['test_pos'])}

        if args.model in HEURISTICS:
            res = {}
            for part in ['valid', 'test']:
                ps = heuristic_scores(args.model, data, split[f'{part}_pos'], seed)
                ns = heuristic_scores(args.model, data, split[f'{part}_neg'], seed + 1000)
                res[part] = link_metrics(ps, ns)
            rec.update(valid=res['valid'], test=res['test'], best_epoch=None, history=[],
                       efficiency={'run_time_s': time.time() - t0, 'params_total': 0})
        else:
            set_seed(seed)
            data = data.to(device)
            sup = torch.cat([split['train_pos'], split['train_pos'].flip(1)]).to(device)  # both directions
            split_dev = {k: v.to(device) for k, v in split.items() if k != 'meta' and k != 'train_pos'}
            enc, dec = build_model(args, cfg, data.num_features)
            enc, dec = enc.to(device), dec.to(device)
            enc.use_checkpoint = (args.checkpoint == 'on') or (args.checkpoint == 'auto' and args.dataset in AMAZON)
            opt = make_optimizer(enc, dec, cfg, args.model)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            best, best_ep, best_state, hist, ep_times = None, None, None, [], []
            for ep in range(1, cfg['epochs'] + 1):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                ts = time.time()
                loss = train_epoch(enc, dec, data, sup, opt, cfg)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                ep_times.append(time.time() - ts)
                r = evaluate(enc, dec, data, split_dev, cfg)
                sel = r['valid'][cfg['select']]
                hist.append({'epoch': ep, 'loss': loss,
                             'val_hits100': r['valid']['Hits@100'], 'val_auc': r['valid']['AUC'],
                             'test_hits100': r['test']['Hits@100'], 'test_auc': r['test']['AUC']})
                if best is None or sel > best['valid'][cfg['select']]:
                    best, best_ep = r, ep
                    if args.save_model:
                        best_state = {'enc': copy.deepcopy(enc.state_dict()), 'dec': copy.deepcopy(dec.state_dict())}
                if not args.quiet and (ep % 25 == 0 or ep == 1):
                    print(f"    seed {seed} ep {ep:3d} loss {loss:.4f} val {cfg['select']} {sel:.4f} "
                          f"(best {best['valid'][cfg['select']]:.4f} @ {best_ep})")
                if args.patience and ep - best_ep >= args.patience:
                    break
            betas = None
            if hasattr(enc, 'beta') and isinstance(getattr(enc, 'beta'), torch.nn.Parameter):
                betas = F.softmax(enc.beta.detach().cpu(), 0).tolist()
            elif args.model == 'HLGNN':
                betas = enc.temp.detach().cpu().tolist()
            rec.update(valid=best['valid'], test=best['test'], best_epoch=best_ep, epochs_run=len(hist), history=hist,
                       layer_weights_final=betas,
                       efficiency={'params_total': count_params(enc, dec), 'params_encoder': count_params(enc),
                                   'mean_train_epoch_s': float(np.mean(ep_times)),
                                   'peak_gpu_mem_mb': (torch.cuda.max_memory_allocated() / 2 ** 20)
                                   if device.type == 'cuda' else None,
                                   'run_time_s': time.time() - t0})
            if args.save_model and best_state is not None:
                torch.save(best_state, os.path.join(out, f'seed{seed}_model.pt'))
        with open(path, 'w') as f:
            json.dump(rec, f)
        t = rec['test']
        print(f"  seed {seed}: test Hits@100 {t['Hits@100']:.4f}  AUC {t['AUC']:.4f}  MRR {t['MRR']:.4f}"
              f"  (best epoch {rec['best_epoch']}, {time.time() - t0:.1f}s)")


if __name__ == '__main__':
    main()
