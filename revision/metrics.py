"""Link prediction metrics, all computed from the same positive and negative scores.

Hits@K follows the OGB definition used by HL-GNN and BUDDY: a positive edge is a
hit if its score is higher than the K-th highest negative score.
MRR here ranks each positive edge against the whole shared negative pool of the
same split (rank = 1 + number of negatives scored higher; ties take the average of
the optimistic and pessimistic rank). It is NOT the
per-edge-negatives MRR of HeaRT; state this definition in the paper.
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

HITS_K = (10, 20, 50, 100)


def link_metrics(pos, neg):
    pos = torch.as_tensor(pos, dtype=torch.float64).flatten().cpu()
    neg = torch.as_tensor(neg, dtype=torch.float64).flatten().cpu()
    out = {}
    neg_sorted, _ = torch.sort(neg, descending=True)
    for k in HITS_K:
        if neg.numel() < k:
            out[f'Hits@{k}'] = 1.0
            continue
        thr = neg_sorted[k - 1]
        out[f'Hits@{k}'] = float((pos > thr).double().mean())
    # Rank of each positive among all negatives. Ties (common for heuristics such as
    # CN, where many pairs score 0) get the average of the optimistic and pessimistic
    # rank, as in OGB, instead of counting a tied positive as ranked first.
    neg_asc = torch.sort(neg).values
    n_higher = neg.numel() - torch.searchsorted(neg_asc, pos, right=True)        # strictly higher
    n_higher_eq = neg.numel() - torch.searchsorted(neg_asc, pos, right=False)    # higher or equal
    rank = 1.0 + 0.5 * (n_higher.double() + n_higher_eq.double())
    out['MRR'] = float((1.0 / rank).mean())
    y = np.concatenate([np.ones(pos.numel()), np.zeros(neg.numel())])
    s = np.concatenate([pos.numpy(), neg.numpy()])
    out['AUC'] = float(roc_auc_score(y, s))
    out['AP'] = float(average_precision_score(y, s))
    return out


def random_hits_expectation(num_neg, k):
    """Expected Hits@K of a random scorer with num_neg negatives (no ties)."""
    return min(1.0, k / (num_neg + 1))
