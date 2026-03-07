# HL-AttGNN: Attention-Enhanced Hierarchical Layer Graph Neural Networks for Link Prediction

This repository contains the official implementation of **HL-AttGNN** and its variants (HL-MPNN, HL-Graph Transformer), as presented in the paper:

> **"HL-AttGNN: Attention-Enhanced Hierarchical Layer Graph Neural Networks for Link Prediction"**  
> Alaa Alrasheed, Hafsa Alzubaidi, Ayad Turky — *November 2025*  
> [Paper (coming soon)]()

---

## Overview

HL-AttGNN extends the Hierarchical Layer Graph Neural Network (HL-GNN) framework by integrating three expressive propagation backbones — an **attention-based GNN (Attn)**, a **message passing neural network (MPNN)**, and a **graph transformer (GT)** — while preserving the core hierarchical layer aggregation strategy.

Rather than relying solely on the final-layer embedding, all variants compute a **learnable weighted combination of representations across all propagation layers**:

$$Z = \sum_{k=0}^{K} \beta_k Z^{(k)}$$

where the weights $\beta_k$ are normalized via softmax, allowing the model to adaptively balance local and global structural information. This design effectively mitigates oversmoothing, enabling deep architectures without sacrificing performance or interpretability.

All variants share the same hierarchical aggregation mechanism and MLP-based link prediction head, differing only in their propagation operator — enabling a controlled and fair comparison of expressive graph architectures under a unified framework.

![Framework Overview](framework.png)

For full details, please refer to the [paper]().

---

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/<your-username>/HL-AttGNN.git
cd HL-AttGNN
pip install -r requirements.txt
```

### Requirements

```
torch>=2.0.0
torch-geometric>=2.3.0
torch-scatter
torch-sparse
torch-cluster
numpy>=1.24.0
scikit-learn>=1.2.2
```

---

## Project Structure

```
HL-AttGNN/
├── main.py           # Training and evaluation entry point
├── models.py         # HLMPNN, HLAttention, HLGT, LinkPredictor
├── utils.py          # Data splits, training loops, evaluation, logging
├── requirements.txt
└── logs/             # Auto-generated JSON result files
```

---

## Usage

All experiments are run via `main.py`. The `--model` argument selects the backbone (`MPNN`, `Attn`, or `GT`), and `--dataset` selects the dataset.

**Planetoid datasets** (Cora, Citeseer, Pubmed) run in **full-batch** mode.  
**Amazon datasets** (Computers, Photo) run in **mini-batch** mode with neighbor sampling.

---

### Planetoid Datasets

#### HL-AttGNN (Attn)

```bash
# Cora
python main.py --dataset Cora --model Attn --layers 8 --hidden_channels 256 \
  --heads 4 --dropout 0.3 --att_dropout 0.2 --layer_dropout 0.1 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256

# Citeseer
python main.py --dataset Citeseer --model Attn --layers 8 --hidden_channels 256 \
  --heads 4 --dropout 0.3 --att_dropout 0.2 --layer_dropout 0.1 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256

# Pubmed
python main.py --dataset Pubmed --model Attn --layers 6 --hidden_channels 512 \
  --heads 2 --dropout 0.5 --att_dropout 0.4 --layer_dropout 0.1 \
  --lr 0.0005 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256
```

#### HL-MPNN

```bash
# Cora
python main.py --dataset Cora --model MPNN --layers 8 --hidden_channels 256 \
  --dropout 0.3 --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256

# Citeseer
python main.py --dataset Citeseer --model MPNN --layers 8 --hidden_channels 256 \
  --dropout 0.3 --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256

# Pubmed
python main.py --dataset Pubmed --model MPNN --layers 6 --hidden_channels 512 \
  --dropout 0.5 --lr 0.0005 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256
```

#### HL-Graph Transformer (GT)

```bash
# Cora
python main.py --dataset Cora --model GT --layers 6 --hidden_channels 256 \
  --heads 2 --dropout 0.3 --att_dropout 0.2 --drop_path 0.2 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256

# Citeseer
python main.py --dataset Citeseer --model GT --layers 6 --hidden_channels 256 \
  --heads 2 --dropout 0.3 --att_dropout 0.2 --drop_path 0.2 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --mlp_layers 2 --mlp_hidden 256
```

---

### Amazon Datasets

#### HL-AttGNN (Attn)

```bash
# Photo
python main.py --dataset Photo --model Attn --layers 6 --hidden_channels 512 \
  --heads 2 --dropout 0.15 --att_dropout 0.2 --layer_dropout 0.1 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --batch_size 4096 --num_neighbors 40 30 --neg_sampling_ratio 1.0 \
  --mlp_layers 2 --mlp_hidden 256

# Computers
python main.py --dataset Computers --model Attn --layers 6 --hidden_channels 512 \
  --heads 2 --dropout 0.15 --att_dropout 0.2 --layer_dropout 0.1 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --batch_size 4096 --num_neighbors 20 20 10 10 5 5 --neg_sampling_ratio 5.0 \
  --mlp_layers 2 --mlp_hidden 256
```

#### HL-MPNN

```bash
# Photo
python main.py --dataset Photo --model MPNN --layers 6 --hidden_channels 512 \
  --dropout 0.15 --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --batch_size 4096 --num_neighbors 20 10 --neg_sampling_ratio 1.0 \
  --mlp_layers 2 --mlp_hidden 256

# Computers
python main.py --dataset Computers --model MPNN --layers 6 --hidden_channels 512 \
  --dropout 0.15 --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --batch_size 4096 --num_neighbors 20 10 --neg_sampling_ratio 5.0 \
  --mlp_layers 2 --mlp_hidden 256
```

#### HL-Graph Transformer (GT)

```bash
# Photo
python main.py --dataset Photo --model GT --layers 6 --hidden_channels 512 \
  --heads 2 --dropout 0.15 --att_dropout 0.2 --drop_path 0.2 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --batch_size 4096 --num_neighbors 20 10 --neg_sampling_ratio 1.0 \
  --mlp_layers 2 --mlp_hidden 256

# Computers
python main.py --dataset Computers --model GT --layers 6 --hidden_channels 512 \
  --heads 2 --dropout 0.15 --att_dropout 0.2 --drop_path 0.2 \
  --lr 0.001 --wd 0.0001 --epochs 300 --runs 3 \
  --batch_size 4096 --num_neighbors 20 10 --neg_sampling_ratio 5.0 \
  --mlp_layers 2 --mlp_hidden 256
```

---

## Beta Aggregation Modes

All models support three hierarchical aggregation strategies via `--beta_mode`:

| Mode | Description |
|---|---|
| `learnable` *(default)* | $\beta_k$ are trained parameters, normalized via softmax |
| `uniform` | Equal weight assigned to all layers |
| `exponential` | Exponentially decaying weights: $\beta_k = 0.5^k$ |

Example ablation:

```bash
python main.py --dataset Cora --model Attn --beta_mode uniform --layers 6 --runs 3
python main.py --dataset Cora --model MPNN --beta_mode exponential --layers 6 --runs 3
```

---

## Arguments Reference

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `Computers` | Dataset: `Cora`, `Citeseer`, `Pubmed`, `Photo`, `Computers` |
| `--model` | `GT` | Model backbone: `MPNN`, `Attn`, `GT` |
| `--layers` | `6` | Number of propagation layers (K) |
| `--hidden_channels` | `128` | Node embedding dimension |
| `--heads` | `2` | Attention heads (Attn and GT only) |
| `--mlp_layers` | `2` | Link predictor MLP depth |
| `--mlp_hidden` | `256` | Link predictor MLP hidden dimension |
| `--lr` | `0.0005` | Learning rate |
| `--wd` | `0.0001` | Weight decay |
| `--dropout` | `0.4` | General dropout rate |
| `--att_dropout` | `0.2` | Attention dropout (Attn and GT only) |
| `--layer_dropout` | `0.1` | Stochastic layer dropout (Attn only) |
| `--drop_path` | `0.2` | DropPath / stochastic depth rate (GT only) |
| `--epochs` | `300` | Number of training epochs |
| `--runs` | `3` | Number of random seed repetitions |
| `--batch_size` | `4096` | Mini-batch size (Amazon only) |
| `--num_neighbors` | `20 10` | Neighbor samples per layer (Amazon only) |
| `--neg_sampling_ratio` | `1.0` | Negative edge sampling ratio (Amazon only) |
| `--beta_mode` | `learnable` | Aggregation weight mode: `learnable`, `uniform`, `exponential` |

---

## Results

Performance on benchmark datasets. Hits@100 is reported for citation networks; AUC is reported for Amazon datasets.

| Method | Cora Hits@100 | Citeseer Hits@100 | Pubmed Hits@100 | Photo AUC | Computers AUC |
|--------|:---:|:---:|:---:|:---:|:---:|
| CN | 33.92±0.46 | 29.79±0.90 | 23.13±0.15 | 96.73 | 96.15 |
| RA | 41.07±0.48 | 33.56±0.17 | 27.03±0.35 | 97.20 | 96.82 |
| Node2vec | 68.43±2.65 | 69.34±3.04 | 51.88±1.55 | 98.37±0.33 | 98.21±0.39 |
| GCN | 66.79±1.65 | 67.08±2.94 | 53.02±1.39 | 98.61±0.15 | 98.55±0.27 |
| GAT | 60.78±3.17 | 62.94±2.45 | 46.29±1.73 | 98.42±0.19 | 98.47±0.32 |
| SEAL | 81.71±1.30 | 83.89±2.15 | 75.54±1.32 | 98.85±0.04 | 98.70±0.18 |
| BUDDY | 88.00±0.44 | 92.93±0.27 | 74.10±0.78 | 99.05±0.21 | 98.69±0.34 |
| HL-GNN | 94.22±1.64 | 94.31±1.51 | **88.15±0.38** | 99.11±0.07 | 98.82±0.21 |
| HL-MPNN *(ours)* | 91.02±0.11 | 92.23±1.00 | 80.76±0.18 | 99.02±0.04 | 98.90±0.02 |
| HL-GT *(ours)* | 73.18±1.08 | 63.59±1.11 | 55.49±2.46 | 99.03±0.02 | 98.84±0.04 |
| **HL-AttGNN** *(ours)* | **95.26±0.24** | **97.29±0.29** | 76.22±0.04 | **99.24±0.03** | **98.97±0.01** |

---

## Logging

Results are automatically saved to the `logs/` directory as JSON files after each run, including per-epoch metrics, best AUC / Hits@100, learned beta weights, and the full configuration. Example:

```
logs/Cora_Attn_learnable_K8_20251101-143022.json
```

---

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{alrasheed2025hlattgnn,
  title     = {HL-AttGNN: Attention-Enhanced Hierarchical Layer Graph Neural Networks for Link Prediction},
  author    = {Alrasheed, Alaa and Alzubaidi, Hafsa and Turky, Ayad},
  year      = {2025}
}
```

---

## Acknowledgements

This work builds upon the [HL-GNN framework](https://github.com/LARS-research/HL-GNN) (Zhang et al., KDD 2024). We thank the authors for their excellent foundation and open-source implementation.

---

Feel free to open an issue or reach out if you have any questions!
