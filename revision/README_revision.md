# HL-AttGNN revision experiments

Code for the Cluster Computing major revision. It is self-contained: it does not
import Alaa's original `main.py` or `utils.py`, and `models_rev.py` is a copy of
`models.py` with switches added.

## Protocol
- **Splits:** 10 shared random splits per dataset (seeds 0–9), 70/10/20 by default
  (`--ratio 85_5_10` for the supplementary table). Each undirected edge appears once.
  One negative pair per validation/test edge, sampled uniformly from node pairs that are
  not connected in the full graph; validation and test negatives are disjoint.
  Saved once to `splits/` and reused by every model.
- **Message passing:** training edges only. Validation and test edges are never in the graph.
- **Model selection:** best validation Hits@100 (Cora, Citeseer, Pubmed) or validation AUC
  (Photo, Computers). Test scores are read only at that epoch.
- **Metrics:** Hits@10/20/50/100, MRR (each positive ranked against the split's whole
  negative pool), AUC and AP, all from the same scores.
- **Seeds:** seed s = split s and model initialisation s, so all models are paired by
  seed and the significance tests are paired.

## Differences from the submitted paper (state them in Section 4.1)
1. Epoch selection uses validation, not test (the original bug).
2. 70/10/20 split instead of 85/5/10, 10 seeds instead of 3.
3. Amazon datasets are trained full-batch (embeddings of the whole graph, batches of
   65,536 supervision edges, 100 epochs for all models except HL-GNN, which keeps its
   official 200) instead of neighbour-sampled mini-batches.
   Per-layer gradient checkpointing is used to fit GPU memory; it does not change results.
4. HL-MPNN: the original applied `gcn_norm` in training only, so training saw duplicate
   self-loops and evaluation did not. Fixed by default (`--original_mpnn` restores it).
5. HL-AttGNN on Planetoid keeps the original training: margin loss on L2-normalised
   embeddings with degree-biased negatives. **The paper's Section 3.7 says all models use
   BCE with uniform negatives, which is not true for HL-AttGNN on Planetoid. Fix the text**
   (or run with `--attn_bce` and report that instead).
6. HL-GT on Pubmed has no README command; the Pubmed HL-AttGNN settings are used.

## Not the same as BUDDY's published protocol
BUDDY's code (melifluos/subgraph-sketching) keeps only the largest connected component
and adds validation edges to the graph at test time. Our protocol does neither. Rows taken
from the BUDDY paper must therefore be marked as literature results, not identical-split
comparisons.

## Files
| File | What it does |
|---|---|
| `splits.py` | creates, saves and checks the shared splits |
| `metrics.py` | Hits@K, MRR, AUC, AP |
| `models_rev.py` | HL-AttGNN, HL-MPNN, HL-GT with `readout` (hl/last), `decoder` (hadamard/concat), checkpointing |
| `baselines.py` | MLP, GCN, GAT, JKNet, DAGNN, HL-GNN (re-implementation of the official code) |
| `run.py` | trains one model on one dataset over seeds; one JSON per seed; skips finished seeds |
| `seal.py` | SEAL (from PyG's example) on the same splits; citation datasets only |
| `analysis.py` | results tables, paired significance tests, efficiency, homophily, attention entropy |

## Experiments and the comments they answer
| Experiment | Command pattern | Comment |
|---|---|---|
| Main results | `run.py --model {Attn,MPNN,GT}` | R2 W3, W4 |
| HL-GNN | `run.py --model HLGNN` | R2 W4 |
| K = 0 | `run.py --model X --layers 0` (GT with `--pe none`), and `--model MLP` | R2 W4 |
| Without hierarchical aggregation | `run.py --model X --readout last` | R1.1, R2 W1 |
| Layer-aggregation baselines | `run.py --model {JKNet,DAGNN}` | R2 W1 |
| Other baselines | `run.py --model {random,feat_cos,CN,RA,GCN,GAT}`, `seal.py` | R2 W4 |
| Stronger decoder | `run.py --model {GT,Attn} --decoder concat` | R1.4 |
| Efficiency | logged in every run (`analysis.py efficiency`) | R1.5, R2 W3 |
| Significance | `analysis.py significance` | R1.2 |
| Pubmed analysis | `analysis.py homophily`, `analysis.py attention` (needs `--save_model`) | R1.3 |
| Supplementary 85/5/10 | `run.py --ratio 85_5_10` | robustness |

## Folder layout
| Path | What it is |
|---|---|
| `splits.py`, `metrics.py`, `run.py`, `models_rev.py`, `baselines.py`, `seal.py`, `analysis.py` | Experiment code |
| `runpod/run_plan.py` | Runs every experiment group in order and skips finished seeds (`--groups MAIN ABLATION BASELINES CAPACITY ...`, `--dry_run` to list jobs) |
| `runpod/setup.sh` | One-time setup on a GPU machine (packages, folders, self-test) |
| `notebooks/` | The Colab notebooks used for the first runs (they embed an older copy of this code, without `--patience`/`--mlp_hidden`) |
| `results_summary/` | Results of the December 2026 runs: `results_summary.md` (tables), `main_table.csv`, `all_runs_per_seed.csv` (every seed, valid + test metrics, parameters, time, memory) |

`data/`, `splits/` and `results/` are created at run time and are not committed. Use the same
`splits/` files for every new experiment so new results stay paired with the existing ones.

## Quick start
```
cd revision
python run.py --dataset Cora --model Attn --seeds 0 1 2            # one model, 3 seeds
python run.py --dataset Cora --model HLGNN --mlp_hidden 1024 --epochs 1000 --patience 200
python runpod/run_plan.py --project /path/to/project --datasets Cora --groups CAPACITY
python analysis.py table --results_dir results --metrics Hits@100 AUC MRR
python analysis.py significance --results_dir results --dataset Cora --a HLGNN_K20 --b Attn_K8_hl_hadamard --metric Hits@100
```
Useful flags: `--layers K`, `--hidden`, `--mlp_hidden`, `--epochs`, `--patience` (early stopping,
0 = off), `--readout hl|last`, `--decoder hadamard|concat`, `--attn_bce`, `--tag` (adds a suffix to
the run name so variants do not overwrite each other).

## Open issues found after the main runs
- Many models peak in the last few epochs on Pubmed (300) and Photo/Computers (100), so those
  numbers are underestimates. Re-run with `--epochs 1000 --patience 200` (400 on Amazon).
- Patience 50 is too short for this code: several models go 60–160 epochs between validation
  improvements. Use 200.
