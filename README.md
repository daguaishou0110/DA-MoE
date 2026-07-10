# DA-MoE: Descriptor-Attention Mixture-of-Experts for GI Disease Classification

Official code repository for **DA-MoE: Descriptor-Attention Mixture-of-Experts for Multi-Class Gastrointestinal Disease Classification** (Kvasir benchmark).

## Repository contents

| Path | Description |
|------|-------------|
| `exp*.py` | Baseline and ablation experiment scripts |
| `train_damoe_full.py` | Train the full DA-MoE model ($K=4$, $d=64$) |
| `exp17_ablation_moe_attention.py` | Attention-only / MoE-only / full ablations |
| `exp18_param_analysis_moe.py` | Hyperparameter sweep ($K$, $d$) |
| `analyze_clustering.py` | t-SNE and clustering analysis |
| `feature_data_utils.py` | Data loading and train/val/test split |
| `metrics_utils.py` | Metric computation and logging |
| `metrics/` | Saved experiment metrics (txt) |
| `figures/` | Generated figures |
| `checkpoints/` | Saved model weights |
| `splits/` | Fixed split indices (`seed=42`, 70/15/15) |
| `dataset/kvasir-dataset-v2-features.zip` | Kvasir handcrafted descriptors (~9 MB) |

Raw endoscopic images are **not** included (too large). Download from the [Kvasir dataset page](https://datasets.simula.no/kvasir/) if needed.

## Setup

```bash
pip install -r requirements.txt
```

## Data preparation

1. Unzip descriptors (if not already extracted):

```bash
mkdir -p dataset
unzip dataset/kvasir-dataset-v2-features.zip -d dataset/
```

Expected layout:

```
dataset/kvasir-dataset-v2-features/
  dyed-lifted-polyps/*.features
  dyed-resection-margins/*.features
  ...
```

2. Export or verify splits:

```bash
python export_splits.py
```

## Quick start

Train the full DA-MoE model:

```bash
python train_damoe_full.py
```

Run all experiments (long-running):

```bash
python run_all_experiments.py
```

Run ablations and hyperparameter analysis:

```bash
python exp17_ablation_moe_attention.py
python exp18_param_analysis_moe.py
```

Clustering / t-SNE visualization:

```bash
python analyze_clustering.py
```

## Split protocol

- Random shuffle with `seed=42`
- Train / validation / test = **70% / 15% / 15%**
- Indices saved under `splits/train_val_test_seed42.json`

## Citation

If you use this code, please cite our paper (Frontiers in Oncology, under review).

## License

Research use only. Kvasir data are subject to the original dataset license.
