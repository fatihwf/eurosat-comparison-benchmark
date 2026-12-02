"""Generate final benchmark curves, consolidated summary CSV, and 6-way Test t-SNE/K-Means comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


REGIMES = ["1pct", "5pct", "20pct", "100pct"]
X_LABELS = ["%1 (189)", "%5 (945)", "%20 (3.780)", "%100 (18.900)"]

MODELS_SPEC = [
    ("scratch", "Scratch (ResNet-18)", "#4c566a", "--", "o"),
    ("imagenet_linear_probe", "ImageNet Linear Probe", "#1f77b4", ":", "s"),
    ("imagenet_partial_ft", "ImageNet Partial FT (layer4+fc)", "#17becf", "-.", "^"),
    ("imagenet_full_ft", "ImageNet Full FT", "#2ca02c", "-", "D"),
    ("simclr_standard_lp", "SimCLR Standard LP", "#9467bd", ":", "P"),
    ("simclr_domain_lp", "SimCLR Domain LP", "#ff7f0e", "--", "v"),
    ("simclr_domain_partial_ft", "SimCLR Domain Partial FT", "#e377c2", "-.", "<"),
    ("simclr_domain_full_ft", "SimCLR Domain Full FT", "#d62728", "-", "*"),
]


def load_all_summaries(runs_root: Path) -> List[Dict]:
    """Read summary_*.csv for every model in MODELS_SPEC."""
    all_rows = []
    for run_name, display_name, _, _, _ in MODELS_SPEC:
        csv_path = runs_root / run_name / f"summary_{run_name}.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["run_name"] = run_name
                row["display_name"] = display_name
                all_rows.append(row)
    return all_rows


def plot_benchmark_curves(rows: List[Dict], out_path: Path, lang: str = "tr") -> None:
    """Plot Test Accuracy and Macro-F1 scaling across label regimes."""
    by_model: Dict[str, Dict[str, Dict]] = {}
    for r in rows:
        by_model.setdefault(r["run_name"], {})[r["regime"]] = r

    x = np.arange(len(REGIMES))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=160)

    for run_name, display_name, color, ls, marker in MODELS_SPEC:
        if run_name not in by_model:
            continue
        reg_map = by_model[run_name]
        acc_m = [float(reg_map[rg]["test_acc_mean_pct"]) for rg in REGIMES]
        acc_s = [float(reg_map[rg]["test_acc_std_pct"]) for rg in REGIMES]
        f1_m = [float(reg_map[rg]["test_macro_f1_mean_pct"]) for rg in REGIMES]
        f1_s = [float(reg_map[rg]["test_macro_f1_std_pct"]) for rg in REGIMES]

        axes[0].errorbar(
            x, acc_m, yerr=acc_s, label=display_name, color=color,
            linestyle=ls, marker=marker, markersize=7, lw=2.0, capsize=3,
        )
        axes[1].errorbar(
            x, f1_m, yerr=f1_s, label=display_name, color=color,
            linestyle=ls, marker=marker, markersize=7, lw=2.0, capsize=3,
        )

    x_ticks = ["1% (189)", "5% (945)", "20% (3,780)", "100% (18,900)"] if lang == "en" else X_LABELS
    panel_specs = (
        [
            (axes[0], "Test Top-1 Accuracy (%) vs. Label Regime", "Test Accuracy (%)"),
            (axes[1], "Test Macro-F1 (%) vs. Label Regime", "Test Macro-F1 (%)"),
        ]
        if lang == "en"
        else [
            (axes[0], "Test Top-1 Accuracy (%) vs. Etiket Orani", "Test Accuracy (%)"),
            (axes[1], "Test Macro-F1 (%) vs. Etiket Orani", "Test Macro-F1 (%)"),
        ]
    )
    xlabel = "Labeled Training Data" if lang == "en" else "Etiketli Train Verisi"

    for ax, title, ylabel in panel_specs:
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(x_ticks, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_ylim(72.0, 100.0)
        ax.grid(True, linestyle="--", alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.06),
        frameon=True,
        fontsize=9.5,
    )
    suptitle = (
        "EuroSAT (4,050 Test) — Scratch vs. ImageNet-1K vs. SimCLR (3-Seed Mean ± Std)"
        if lang == "en"
        else "EuroSAT (4.050 Test) — Scratch vs. ImageNet-1K vs. SimCLR (3 Seed Ort. ± Std)"
    )
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_tsne_and_kmeans(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, float]]:
    """Compute 2D t-SNE and K-Means (k=10) metrics on L2-normalized 512-D Test embeddings."""
    data = np.load(npz_path)
    emb = data["embeddings"].astype(np.float64)
    targets = data["targets"].astype(np.int64)
    classes = [str(c) for c in data["classes"]]

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_l2 = emb / np.maximum(norms, 1e-12)

    km = KMeans(n_clusters=10, n_init=10, random_state=42)
    cids = km.fit_predict(emb_l2)
    metrics = {
        "silhouette": round(float(silhouette_score(emb_l2, cids)), 4),
        "ari": round(float(adjusted_rand_score(targets, cids)), 4),
        "nmi": round(float(normalized_mutual_info_score(targets, cids)), 4),
    }

    pca_50 = PCA(n_components=50, random_state=42).fit_transform(emb_l2)
    tsne_2d = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(pca_50)
    return tsne_2d, targets, classes, metrics


def plot_embedding_comparison(runs_root: Path, out_path: Path, lang: str = "tr") -> Dict[str, Dict[str, float]]:
    """Plot 2x3 Test embedding t-SNE grid across raw and fine-tuned representations."""
    panels = (
        [
            ("IMAGENET1K_V1 Raw (Frozen)", runs_root / "imagenet_raw" / "test_embeddings.npz"),
            ("SimCLR Standard ep200 (Unlabeled)", runs_root / "simclr_standard" / "test_embeddings.npz"),
            ("SimCLR Domain ep200 (Unlabeled)", runs_root / "simclr_domain" / "test_embeddings.npz"),
            ("Scratch (100pct, seed=42)", runs_root / "scratch" / "100pct" / "seed_42" / "test_embeddings.npz"),
            ("ImageNet Full FT (100pct, seed=42)", runs_root / "imagenet_full_ft" / "100pct" / "seed_42" / "test_embeddings.npz"),
            ("SimCLR Domain Full FT (100pct, seed=42)", runs_root / "simclr_domain_full_ft" / "100pct" / "seed_42" / "test_embeddings.npz"),
        ]
        if lang == "en"
        else [
            ("IMAGENET1K_V1 Ham (Donmus)", runs_root / "imagenet_raw" / "test_embeddings.npz"),
            ("SimCLR Standard ep200 (Etiketsiz)", runs_root / "simclr_standard" / "test_embeddings.npz"),
            ("SimCLR Domain ep200 (Etiketsiz)", runs_root / "simclr_domain" / "test_embeddings.npz"),
            ("Scratch (100pct, seed=42)", runs_root / "scratch" / "100pct" / "seed_42" / "test_embeddings.npz"),
            ("ImageNet Full FT (100pct, seed=42)", runs_root / "imagenet_full_ft" / "100pct" / "seed_42" / "test_embeddings.npz"),
            ("SimCLR Domain Full FT (100pct, seed=42)", runs_root / "simclr_domain_full_ft" / "100pct" / "seed_42" / "test_embeddings.npz"),
        ]
    )

    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 3, figsize=(19, 12), dpi=160)
    all_metrics: Dict[str, Dict[str, float]] = {}
    legend_classes: List[str] = []

    for ax, (title, npz_p) in zip(axes.ravel(), panels):
        tsne_2d, targets, classes, metrics = compute_tsne_and_kmeans(npz_p)
        all_metrics[title] = metrics
        legend_classes = classes
        for k, cls_name in enumerate(classes):
            mask = targets == k
            ax.scatter(
                tsne_2d[mask, 0],
                tsne_2d[mask, 1],
                s=6,
                alpha=0.6,
                color=cmap(k),
                label=cls_name,
                edgecolors="none",
            )
        ax.set_title(
            f"{title}\nSil={metrics['silhouette']:.3f} | ARI={metrics['ari']:.3f} | NMI={metrics['nmi']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_classes,
        loc="lower center",
        ncol=5,
        markerscale=2.5,
        bbox_to_anchor=(0.5, -0.02),
        frameon=True,
        fontsize=10,
    )
    suptitle = (
        "4,050 Test Images Representation Spaces — t-SNE & K-Means (k=10, L2-Normalized)"
        if lang == "en"
        else "4.050 Test Goruntusu Temsil Uzaylari — t-SNE ve K-Means (k=10, L2-Normalize)"
    )
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark and t-SNE comparison plots")
    parser.add_argument("--outputs_dir", type=str, default="./outputs")
    parser.add_argument("--lang", type=str, default="tr", choices=["tr", "en"])
    args = parser.parse_args()

    runs_root = Path("./runs")
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    rows = load_all_summaries(runs_root)
    all_csv_path = outputs_dir / "final_summary_all.csv"
    fieldnames = [
        "run_name", "display_name", "regime", "num_train_samples", "num_seeds",
        "test_acc_mean_pct", "test_acc_std_pct", "test_macro_f1_mean_pct",
        "test_macro_f1_std_pct", "acc_mean_std", "macro_f1_mean_std",
    ]
    with all_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    bench_path = outputs_dir / "final_benchmark_curves.png"
    plot_benchmark_curves(rows, bench_path, lang=args.lang)

    tsne_path = outputs_dir / "final_embedding_tsne_comparison.png"
    emb_metrics = plot_embedding_comparison(runs_root, tsne_path, lang=args.lang)

    with (outputs_dir / "final_embedding_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(emb_metrics, f, indent=2)

    print("=== Tum Modeller Nihai Test K-Means (k=10, 4.050 Goruntu) ===")
    for name, m in emb_metrics.items():
        print(f"  {name:<42} -> Sil={m['silhouette']:.4f} | ARI={m['ari']:.4f} | NMI={m['nmi']:.4f}")
    print(f"\nKaydedildi:\n  - {all_csv_path.resolve()}\n  - {bench_path.resolve()}\n  - {tsne_path.resolve()}")


if __name__ == "__main__":
    main()
