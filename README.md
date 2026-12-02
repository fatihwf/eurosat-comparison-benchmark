# EuroSAT Land-Use Classification: Scratch vs. ImageNet-1K vs. SimCLR

Controlled empirical benchmark on the **EuroSAT (RGB)** satellite land-use dataset (27,000 images, 10 classes) comparing:
1. **Scratch** (`ResNet-18`, random Kaiming init)
2. **Supervised Transfer (`IMAGENET1K_V1`)** across 3 fine-tuning depths (`Linear Probe`, `Partial FT: layer4+fc`, `Full FT`)
3. **Self-Supervised In-Domain Pretraining (`SimCLR`)** with an augmentation ablation (`Standard` Chen et al. 2020 vs. `Domain-Aware` satellite-physics recipe)

All models share the exact same `torchvision.models.resnet18` architecture (`7×7 conv1` preserved) at `128×128` resolution, evaluated on a locked **4,050-image Test set** across 4 nested stratified label regimes (`1%`, `5%`, `20%`, `100%`) × 3 seeds (`42, 123, 999`).

---

## Key Results (4,050 Test Images, Mean ± Std across 3 Seeds)

| Model / Strategy | Trainable Params | `1pct` (189) | `5pct` (945) | `20pct` (3,780) | `100pct` (18,900) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scratch** | 11.18M (100%) | 74.91 ± 1.27 / 73.81 ± 1.30 | 89.19 ± 0.71 / 88.81 ± 0.77 | 95.23 ± 0.46 / 95.10 ± 0.46 | 97.98 ± 0.11 / 97.93 ± 0.11 |
| **ImageNet Linear Probe** | 5,130 (0.05%) | 85.15 ± 0.78 / 84.64 ± 0.69 | 90.53 ± 0.22 / 90.15 ± 0.23 | 92.30 ± 0.34 / 91.98 ± 0.37 | 93.68 ± 0.13 / 93.38 ± 0.12 |
| **ImageNet Partial FT** (`layer4+fc`) | 8.40M (75.1%) | 90.01 ± 0.78 / 89.59 ± 0.69 | 95.05 ± 0.26 / 94.86 ± 0.28 | 96.58 ± 0.36 / 96.46 ± 0.35 | 97.84 ± 0.06 / 97.74 ± 0.06 |
| **ImageNet Full FT** | 11.18M (100%) | **90.81 ± 0.56 / 90.42 ± 0.63** | **96.14 ± 0.19 / 96.02 ± 0.21** | **97.45 ± 0.15 / 97.37 ± 0.16** | **98.70 ± 0.06 / 98.67 ± 0.07** |
| **SimCLR Standard LP** | 5,130 (0.05%) | 89.95 ± 0.24 / 89.64 ± 0.21 | 92.63 ± 0.35 / 92.42 ± 0.36 | 93.43 ± 0.13 / 93.28 ± 0.12 | 94.37 ± 0.13 / 94.23 ± 0.13 |
| **SimCLR Domain LP** | 5,130 (0.05%) | 88.81 ± 0.44 / 88.53 ± 0.41 | 92.74 ± 0.50 / 92.54 ± 0.50 | 93.88 ± 0.11 / 93.72 ± 0.11 | 95.09 ± 0.22 / 94.92 ± 0.23 |
| **SimCLR Domain Partial FT** | 8.40M (75.1%) | 88.21 ± 0.46 / 87.98 ± 0.44 | 92.74 ± 0.11 / 92.54 ± 0.16 | 94.49 ± 0.25 / 94.36 ± 0.27 | 96.58 ± 0.08 / 96.45 ± 0.09 |
| **SimCLR Domain Full FT** | 11.18M (100%) | 89.94 ± 0.82 / 89.65 ± 0.90 | 94.12 ± 0.45 / 93.96 ± 0.46 | 96.14 ± 0.16 / 96.01 ± 0.17 | 97.89 ± 0.10 / 97.83 ± 0.10 |

*(Values shown as `Accuracy (%) / Macro-F1 (%)`.)*

### Frozen Representation Quality (Zero Labels During Pretraining)

| Representation | Test k-NN (`k=20, τ=0.1`) Acc / F1 | K-Means (`k=10`) Silhouette | K-Means ARI | K-Means NMI |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Pixels** *(Train PCA-50)* | — | `0.1335` | `0.1296` | `0.2500` |
| **ImageNet-1K Raw** *(frozen)* | — | `0.0990` | `0.4925` | `0.5859` |
| **SimCLR Standard (ep200)** *(unlabeled)* | `93.56% / 93.31%` | **`0.1739`** | **`0.7526`** | **`0.7848`** |
| **SimCLR Domain-Aware (ep200)** *(unlabeled)* | **`94.49% / 94.33%`** | `0.1329` | `0.5582` | `0.6668` |

---

## Visual Summary

### Label Efficiency Scaling
![Benchmark Scaling Curves](outputs/english/final_benchmark_curves.png)

### SimCLR Pretraining Convergence (200 Epochs)
![SimCLR Pretraining](outputs/english/simclr_pretrain_curves.png)

### Test Set Representation Spaces (t-SNE & K-Means)
![Test t-SNE Comparison](outputs/english/final_embedding_tsne_comparison.png)

---

## Repository Structure

```text
├── src/
│   ├── inspect_eurosat.py           # Dataset download & integrity inspection
│   ├── prepare_splits.py            # Stratified 70/15/15 split, nested subsets, train mean/std
│   ├── eda_and_quality.py           # Corrupt/missing/duplicate checks, train stats, PCA/t-SNE/K-Means
│   ├── pretrain_simclr.py           # GPU-accelerated SimCLR pretraining (Standard vs. Domain-Aware)
│   ├── train_downstream.py          # Unified Scratch / Linear Probe / Partial FT / Full FT trainer
│   ├── analyze_ssl_reps.py          # SimCLR convergence plots & K-Means representation evaluation
│   ├── plot_learning_curves.py      # Retroactive Train/Val Loss vs. Epoch curve plotting
│   └── generate_final_comparison.py # Consolidated CSV, scaling curves & 6-panel t-SNE comparison
├── splits/
│   ├── eurosat_splits.json          # Exact indices, nested seed subsets, train-only RGB mean/std
│   └── summary.json                 # Split & leakage verification summary
├── runs/                            # Tracked JSON metrics & CSV summaries (checkpoints gitignored)
├── outputs/                         # Turkish figures, summary CSV, and JSON reports
│   └── english/                     # English figures, summary CSV, and JSON reports
├── logs/                            # Execution logs for all experimental runs
├── requirements.txt
└── .gitignore
```

---

## Reproduction

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download EuroSAT & prepare zero-leakage splits:**
   ```bash
   python src/inspect_eurosat.py
   python src/prepare_splits.py
   python src/eda_and_quality.py
   ```

3. **Run Scratch baseline (12 runs):**
   ```bash
   python src/train_downstream.py --mode scratch --run_name scratch --img_size 128
   ```

4. **Run ImageNet-1K transfer suite (36 runs + raw embeddings):**
   ```bash
   python src/train_downstream.py --mode linear_probe --weights_source imagenet --run_name imagenet_linear_probe --img_size 128 --extract_raw_embeddings
   python src/train_downstream.py --mode partial_ft --weights_source imagenet --run_name imagenet_partial_ft --img_size 128
   python src/train_downstream.py --mode full_ft --weights_source imagenet --run_name imagenet_full_ft --img_size 128
   ```

5. **Run SimCLR pretraining (2 variants × 200 epochs) & downstream evaluation:**
   ```bash
   python src/pretrain_simclr.py --variant simclr_standard --epochs 200 --batch_size 256 --seed 42
   python src/pretrain_simclr.py --variant simclr_domain --epochs 200 --batch_size 256 --seed 42

   python src/train_downstream.py --mode linear_probe --weights_source checkpoint --checkpoint_path ./runs/simclr_standard/simclr_standard_ep200.pt --run_name simclr_standard_lp --norm_stats train --img_size 128
   python src/train_downstream.py --mode linear_probe --weights_source checkpoint --checkpoint_path ./runs/simclr_domain/simclr_domain_ep200.pt --run_name simclr_domain_lp --norm_stats train --img_size 128
   python src/train_downstream.py --mode partial_ft --weights_source checkpoint --checkpoint_path ./runs/simclr_domain/simclr_domain_ep200.pt --run_name simclr_domain_partial_ft --norm_stats train --img_size 128 --epochs_per_regime 100 80 60 60
   python src/train_downstream.py --mode full_ft --weights_source checkpoint --checkpoint_path ./runs/simclr_domain/simclr_domain_ep200.pt --run_name simclr_domain_full_ft --norm_stats train --img_size 128 --epochs_per_regime 100 80 60 60
   ```

6. **Generate English plots & final summary:**
   ```bash
   python src/eda_and_quality.py --lang en --outputs_dir ./outputs/english --plots_only
   python src/analyze_ssl_reps.py --lang en --outputs_dir ./outputs/english
   python src/plot_learning_curves.py --lang en --outputs_dir ./outputs/english --run_names scratch imagenet_linear_probe imagenet_partial_ft imagenet_full_ft simclr_standard_lp simclr_domain_lp simclr_domain_partial_ft simclr_domain_full_ft
   python src/generate_final_comparison.py --lang en --outputs_dir ./outputs/english
   ```
