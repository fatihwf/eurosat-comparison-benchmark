# Who Understands EuroSAT Better? Scratch, ImageNet, and SimCLR

**Author:** Fatih Gazi Göç — Computer Engineering, Hacettepe University, Ankara, Türkiye (`fatihgazigoc26@hacettepe.edu.tr`)  
**Full Report:** [SimCLR.pdf](SimCLR.pdf)

---

## Overview

This repository contains the complete code, zero-leakage splits, training logs, metrics, and figures for a controlled empirical study comparing three visual representation paradigms on **EuroSAT RGB** (27,000 Sentinel-2 satellite tiles, 10 land-cover classes, `64×64` px at 10 m GSD):

1. **Training from Scratch** (`ResNet-18`, Kaiming initialization)
2. **Supervised Transfer Learning (`IMAGENET1K_V1`)** across three adaptation depths (`Linear Probe`, `Partial FT: layer4+fc`, `Full FT`)
3. **In-Domain Self-Supervised Pre-Training (`SimCLR`)** on unlabeled EuroSAT images (`18,900` Train tiles), comparing standard natural-image augmentations (`simclr_standard`) against a satellite-aware augmentation pipeline (`simclr_domain`)

To ensure a strictly controlled comparison, all **96 downstream runs** share the exact same `torchvision.models.resnet18` backbone (`7×7 conv1` preserved), `128×128` bilinear input resolution, nested stratified training subsets (`1% = 189`, `5% = 945`, `20% = 3,780`, `100% = 18,900`) across 3 seeds (`42, 123, 999`), and a locked **4,050-image Test set**.

### Core Research Questions
1. How well do raw pixels, frozen ImageNet features, and unlabeled SimCLR features separate satellite classes before fine-tuning?
2. How do standard natural-image augmentations compare with satellite-specific augmentations inside SimCLR?
3. How do training from scratch, ImageNet transfer, and SimCLR compare when training size varies from `1%` to `100%` and when adaptation ranges from linear probing to full fine-tuning?

---

## SimCLR Augmentation Ablation (Table I)

Raw-pixel PCA/K-Means analysis on the 18,900 training images showed that `PC1` explains **62.61%** of total variance along global brightness (`Silhouette = 0.1335`, `ARI = 0.1296`, `NMI = 0.2500`), mixing dark vegetation (`Forest`) with dark water (`SeaLake`). This motivated `simclr_domain`:

| Transform | `simclr_standard` *(Chen et al., 2020)* | `simclr_domain` *(Satellite-Aware)* |
| :--- | :--- | :--- |
| **Crop Scale** | `(0.2, 1.0)` | `(0.2, 1.0)` |
| **Crop Ratio** | `(0.75, 1.333)` | `(1.0, 1.0)` *(isotropic)* |
| **Geometry** | `HFlip (p = 0.5)` | $D_4$ (`HFlip + VFlip + 90° rot.`) |
| **ColorJitter (`p = 0.8`)** | `(0.8, 0.8, 0.8, 0.2)` | `(0.4, 0.4, 0.2, 0.05)` |
| **Grayscale** | `p = 0.2` | Disabled (`p = 0.0`) |
| **GaussianBlur (`k = 13`)** | `p = 0.5` | `p = 0.5` |

---

## Main Results

### Locked EuroSAT Test Set Results (4,050 Images, 3 Seeds — Table II)

*(Top value: Mean ± Std Top-1 Accuracy %; bottom value in parentheses: Mean Macro-F1 %.)*

| Model / Strategy | Trainable Params | `1%` (189) | `5%` (945) | `20%` (3,780) | `100%` (18,900) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scratch** | 11.18M (100%) | 74.91±1.27 (73.81) | 89.19±0.71 (88.81) | 95.23±0.46 (95.10) | 97.98±0.11 (97.93) |
| **ImageNet LP** | 5,130 (0.05%) | 85.15±0.78 (84.64) | 90.53±0.22 (90.15) | 92.30±0.34 (91.98) | 93.68±0.13 (93.38) |
| **ImageNet Partial FT** (`layer4+fc`) | 8.40M (75.1%) | 90.01±0.78 (89.59) | 95.05±0.26 (94.86) | 96.58±0.36 (96.46) | 97.84±0.06 (97.74) |
| **ImageNet Full FT** | 11.18M (100%) | **90.81±0.56 (90.42)** | **96.14±0.19 (96.02)** | **97.45±0.15 (97.37)** | **98.70±0.06 (98.67)** |
| **SimCLR Standard LP** | 5,130 (0.05%) | **89.95±0.24 (89.64)** | 92.63±0.35 (92.42) | 93.43±0.13 (93.28) | 94.37±0.13 (94.23) |
| **SimCLR Domain LP** | 5,130 (0.05%) | 88.81±0.44 (88.53) | **92.74±0.50 (92.54)** | **93.88±0.11 (93.72)** | **95.09±0.22 (94.92)** |
| **SimCLR Domain Partial FT** | 8.40M (75.1%) | 88.21±0.46 (87.98) | 92.74±0.11 (92.54) | 94.49±0.25 (94.36) | 96.58±0.08 (96.45) |
| **SimCLR Domain Full FT** | 11.18M (100%) | 89.94±0.82 (89.65) | 94.12±0.45 (93.96) | 96.14±0.16 (96.01) | 97.89±0.10 (97.83) |

### Frozen / Unlabeled Representation Geometry (4,050 Test Images)

| Representation | Test k-NN (`k=20, τ=0.1`) Acc / Macro-F1 | K-Means (`k=10`) Silhouette | K-Means ARI | K-Means NMI |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Pixels** *(Train PCA-50)* | — | `0.1335` | `0.1296` | `0.2500` |
| **IMAGENET1K_V1 Raw** *(frozen)* | — | `0.0990` | `0.4925` | `0.5859` |
| **SimCLR Standard (ep200)** *(unlabeled)* | `93.56% / 93.31%` | **`0.1739`** | **`0.7526`** | **`0.7848`** |
| **SimCLR Domain (ep200)** *(unlabeled)* | **`94.49% / 94.33%`** | `0.1329` | `0.5582` | `0.6668` |
| **Scratch 100% (`seed=42`)** *(supervised ref.)* | — | `0.4079` | `0.9381` | `0.9308` |
| **ImageNet Full FT 100% (`seed=42`)** *(supervised ref.)* | — | `0.4319` | `0.9686` | `0.9628` |
| **SimCLR Domain Full FT 100% (`seed=42`)** *(supervised ref.)* | — | `0.2244` | `0.9294` | `0.9255` |

---

## Key Findings

1. **Overall Leader (`ImageNet Full FT`):** Achieves the highest Accuracy and Macro-F1 in every data regime (`90.81%` at `1%` to `98.70%` at `100%`), cutting 100% test error by **38.3%** relative to SimCLR Full FT (`2.11% → 1.30%`). With only `5%` of labels (`945` images), ImageNet Full FT (`96.14%`) already surpasses `20%` Scratch (`95.23%`).
2. **Frozen Feature Extraction (`SimCLR` > `ImageNet`):** Without fine-tuning the backbone, both SimCLR models beat ImageNet Linear Probe across all regimes (`95.09%` vs. `93.68%` at `100%`; `89.95%` vs. `85.15%` at `1%`). Zero-label `simclr_domain` k-NN (`94.49%`) already surpasses supervised ImageNet Linear Probe trained on all `18,900` labels (`93.68%`).
3. **Scratch vs. SimCLR:** At `1%` data (`189` images), `SimCLR Domain Full FT` improves over Scratch by **+15.03 pp** (`89.94%` vs. `74.91%`). At `100%` data, both reach the same plateau (`97.89 ± 0.10%` vs. `97.98 ± 0.11%`), confirming that in-domain SSL primarily improves label efficiency and low-data stability rather than raising the full-data ceiling.
4. **Augmentation Trade-Off in Satellite SSL:** Heavy color distortion in `simclr_standard` collapses intra-class appearance variations into compact single-mode clusters (`ARI = 0.7526`), aiding `1%` Linear Probe (`89.95%` vs. `88.81%`), whereas spectral-preserving `simclr_domain` retains finer local neighborhoods (`k-NN = 94.49%`) and leads Linear Probe from `5%` to `100%` (`95.09%` vs. `94.37%`).

### Limitations
- Uses the 3-band RGB version of EuroSAT rather than all 13 Sentinel-2 spectral bands (where ImageNet RGB weights cannot be directly applied without architectural changes).
- EuroSAT RGB lacks tile GPS coordinates, so random stratified splitting is used rather than geographic splitting.
- SimCLR pre-training used a moderate compute budget (`200` epochs, `batch_size = 256` on the `18,900` Train split).

---

## Figures from the Report

### Fig. 1 — Raw Pixel Analysis (18,900 Train Images)
![Raw Pixel Analysis](outputs/english/kmeans_clustering_train.png)

### Fig. 2 — Accuracy & Macro-F1 Scaling Across Data Regimes
![Benchmark Scaling Curves](outputs/english/final_benchmark_curves.png)

### Fig. 3 — SimCLR Pre-Training Dynamics (200 Epochs)
![SimCLR Pretraining](outputs/english/simclr_pretrain_curves.png)

### Fig. 4 — Validation Loss Curves Across Strategies
![Validation Loss Comparison](outputs/english/loss_curves_comparison.png)

### Fig. 5 — Test Set Representation Spaces (t-SNE & K-Means)
![Test t-SNE Comparison](outputs/english/final_embedding_tsne_comparison.png)

---

## Repository Structure

```text
├── SimCLR.pdf                       # Full IEEE-format project report
├── src/
│   ├── inspect_eurosat.py           # Dataset download & integrity inspection
│   ├── prepare_splits.py            # Stratified 70/15/15 split, nested subsets, train mean/std
│   ├── eda_and_quality.py           # Corrupt/missing/duplicate checks, train stats, PCA/t-SNE/K-Means
│   ├── pretrain_simclr.py           # GPU-accelerated SimCLR pre-training (Standard vs. Domain-Aware)
│   ├── train_downstream.py          # Unified Scratch / Linear Probe / Partial FT / Full FT trainer
│   ├── analyze_ssl_reps.py          # SimCLR convergence plots & K-Means representation evaluation
│   ├── plot_learning_curves.py      # Retroactive Train/Val Loss vs. Epoch curve plotting
│   └── generate_final_comparison.py # Consolidated CSV, scaling curves & 6-panel t-SNE comparison
├── splits/
│   ├── eurosat_splits.json          # Exact indices, nested seed subsets, train-only RGB mean/std
│   └── summary.json                 # Split & leakage verification summary
├── runs/                            # Tracked JSON metrics & CSV summaries (checkpoints gitignored)
├── outputs/
│   ├── english/                     # English figures, summary CSV, and JSON reports (used in report & README)
│   └── ...                          # Turkish figures and reports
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
   python src/eda_and_quality.py --lang en --outputs_dir ./outputs/english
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

5. **Run SimCLR pre-training (2 variants × 200 epochs) & downstream evaluation (48 runs):**
   ```bash
   python src/pretrain_simclr.py --variant simclr_standard --epochs 200 --batch_size 256 --seed 42
   python src/pretrain_simclr.py --variant simclr_domain --epochs 200 --batch_size 256 --seed 42

   python src/train_downstream.py --mode linear_probe --weights_source checkpoint --checkpoint_path ./runs/simclr_standard/simclr_standard_ep200.pt --run_name simclr_standard_lp --norm_stats train --img_size 128
   python src/train_downstream.py --mode linear_probe --weights_source checkpoint --checkpoint_path ./runs/simclr_domain/simclr_domain_ep200.pt --run_name simclr_domain_lp --norm_stats train --img_size 128
   python src/train_downstream.py --mode partial_ft --weights_source checkpoint --checkpoint_path ./runs/simclr_domain/simclr_domain_ep200.pt --run_name simclr_domain_partial_ft --norm_stats train --img_size 128 --epochs_per_regime 100 80 60 60
   python src/train_downstream.py --mode full_ft --weights_source checkpoint --checkpoint_path ./runs/simclr_domain/simclr_domain_ep200.pt --run_name simclr_domain_full_ft --norm_stats train --img_size 128 --epochs_per_regime 100 80 60 60
   ```

6. **Regenerate all English figures & summary tables:**
   ```bash
   python src/analyze_ssl_reps.py --lang en --outputs_dir ./outputs/english
   python src/plot_learning_curves.py --lang en --outputs_dir ./outputs/english --run_names scratch imagenet_linear_probe imagenet_partial_ft imagenet_full_ft simclr_standard_lp simclr_domain_lp simclr_domain_partial_ft simclr_domain_full_ft
   python src/generate_final_comparison.py --lang en --outputs_dir ./outputs/english
   ```
