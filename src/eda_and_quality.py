"""EuroSAT data quality checks, Train-only Mean/Median, and PCA/t-SNE/K-Means visualizations.

All statistics, dimensionality reductions, and clustering are computed strictly on
the 18,900 Train images (without modifying any dataset or split files).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.datasets import EuroSAT


def histogram_median(hist: np.ndarray, total_count: int) -> float:
    """Compute exact median from a 256-bin uint8 histogram."""
    cumsum = np.cumsum(hist)
    if total_count % 2 == 1:
        mid = total_count // 2
        return float(np.searchsorted(cumsum, mid, side="right"))
    mid1 = total_count // 2 - 1
    mid2 = total_count // 2
    v1 = int(np.searchsorted(cumsum, mid1, side="right"))
    v2 = int(np.searchsorted(cumsum, mid2, side="right"))
    return 0.5 * (v1 + v2)


def run_quality_and_duplicate_checks(
    dataset: EuroSAT,
    split_membership: Dict[int, str],
) -> Dict:
    """Check corrupted files, missing labels, and raw/pixel duplicates across all 27,000 images."""
    data_2750 = Path(dataset.root) / "eurosat" / "2750"
    disk_files = sorted(p.resolve() for p in data_2750.rglob("*") if p.is_file())
    indexed_files = sorted(Path(p).resolve() for p, _ in dataset.samples)

    unindexed_files = sorted(str(p) for p in (set(disk_files) - set(indexed_files)))
    missing_from_disk = sorted(str(p) for p in (set(indexed_files) - set(disk_files)))

    corrupted_files: List[Dict[str, str]] = []
    invalid_labels: List[Dict[str, str]] = []
    unexpected_shapes: List[Dict[str, str]] = []

    raw_hashes: Dict[str, List[int]] = defaultdict(list)
    pixel_hashes: Dict[str, List[int]] = defaultdict(list)

    num_classes = len(dataset.classes)

    for idx, (path_str, target) in enumerate(dataset.samples):
        p = Path(path_str)
        expected_class = p.parent.name
        if (
            target is None
            or not isinstance(target, int)
            or not (0 <= target < num_classes)
            or dataset.classes[target] != expected_class
        ):
            invalid_labels.append({"path": str(p), "target": str(target)})

        try:
            raw_bytes = p.read_bytes()
            raw_hashes[hashlib.sha256(raw_bytes).hexdigest()].append(idx)

            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im2:
                rgb = im2.convert("RGB")
                arr = np.asarray(rgb, dtype=np.uint8)
                if arr.shape != (64, 64, 3):
                    unexpected_shapes.append({"path": str(p), "shape": str(arr.shape)})
                pixel_hashes[hashlib.sha256(arr.tobytes()).hexdigest()].append(idx)
        except Exception as exc:
            corrupted_files.append({"path": str(p), "error": repr(exc)})

    raw_dup_groups = [idxs for idxs in raw_hashes.values() if len(idxs) > 1]
    pixel_dup_groups = [idxs for idxs in pixel_hashes.values() if len(idxs) > 1]

    def summarize_dup_groups(groups: List[List[int]]) -> List[Dict]:
        summary = []
        for g in groups:
            summary.append(
                {
                    "count": len(g),
                    "splits": [split_membership.get(i, "unknown") for i in g],
                    "classes": [dataset.classes[dataset.targets[i]] for i in g],
                    "paths": [dataset.samples[i][0] for i in g],
                }
            )
        return summary

    return {
        "total_disk_files": len(disk_files),
        "total_indexed_samples": len(dataset.samples),
        "unindexed_files_count": len(unindexed_files),
        "missing_from_disk_count": len(missing_from_disk),
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "invalid_labels_count": len(invalid_labels),
        "invalid_labels": invalid_labels,
        "unexpected_shapes_count": len(unexpected_shapes),
        "unexpected_shapes": unexpected_shapes,
        "raw_duplicate_groups_count": len(raw_dup_groups),
        "raw_duplicate_extra_files": sum(len(g) - 1 for g in raw_dup_groups),
        "pixel_duplicate_groups_count": len(pixel_dup_groups),
        "pixel_duplicate_extra_files": sum(len(g) - 1 for g in pixel_dup_groups),
        "pixel_duplicate_examples": summarize_dup_groups(pixel_dup_groups[:10]),
    }


def load_train_images_and_stats(
    dataset: EuroSAT,
    train_indices: List[int],
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load Train images into memory (read-only) and compute exact Train Mean & Median."""
    n = len(train_indices)
    train_uint8 = np.empty((n, 64, 64, 3), dtype=np.uint8)
    train_labels = np.empty(n, dtype=np.int64)

    for pos, ds_idx in enumerate(train_indices):
        path_str, target = dataset.samples[ds_idx]
        with Image.open(path_str) as im:
            train_uint8[pos] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        train_labels[pos] = target

    # Channel-wise Mean & Median strictly on Train (18,900 x 64 x 64 pixels per channel)
    pixels_per_channel = n * 64 * 64
    mean_255 = train_uint8.mean(axis=(0, 1, 2), dtype=np.float64)
    mean_01 = mean_255 / 255.0

    median_255 = []
    hist_all = np.zeros(256, dtype=np.int64)
    for ch in range(3):
        hist = np.bincount(train_uint8[:, :, :, ch].ravel(), minlength=256)
        hist_all += hist
        median_255.append(histogram_median(hist, pixels_per_channel))
    median_01 = [m / 255.0 for m in median_255]

    global_mean_255 = float(train_uint8.mean(dtype=np.float64))
    global_median_255 = histogram_median(hist_all, pixels_per_channel * 3)

    stats = {
        "num_train_images": n,
        "train_mean_0_255": [round(float(x), 4) for x in mean_255],
        "train_mean_0_1": [round(float(x), 6) for x in mean_01],
        "train_median_0_255": [round(float(x), 4) for x in median_255],
        "train_median_0_1": [round(float(x), 6) for x in median_01],
        "train_global_mean_0_255": round(global_mean_255, 4),
        "train_global_mean_0_1": round(global_mean_255 / 255.0, 6),
        "train_global_median_0_255": round(global_median_255, 4),
        "train_global_median_0_1": round(global_median_255 / 255.0, 6),
    }

    # Standardize flattened Train images in-memory for PCA/t-SNE/K-Means (does not alter disk data)
    std_01 = train_uint8.std(axis=(0, 1, 2), dtype=np.float64) / 255.0
    train_flat = (train_uint8.astype(np.float32) / 255.0 - mean_01.astype(np.float32)) / std_01.astype(np.float32)
    train_flat = train_flat.reshape(n, -1)
    return train_flat, train_labels, stats


def plot_scatter_by_label(
    coords: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    centroids: np.ndarray | None = None,
    centroids_label: str = "K-Means Centroids",
) -> None:
    """Save a crisp 2D scatter plot colored by discrete labels."""
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=160)
    for k, name in enumerate(label_names):
        mask = labels == k
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=8,
            alpha=0.55,
            color=cmap(k),
            label=f"{name} ({int(mask.sum())})",
            edgecolors="none",
        )
    if centroids is not None:
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            s=180,
            marker="*",
            c="black",
            edgecolors="white",
            linewidths=0.8,
            label=centroids_label,
            zorder=5,
        )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        markerscale=2.2,
        frameon=True,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_kmeans_summary(
    pca_2d: np.ndarray,
    pca_centroids_2d: np.ndarray,
    kmeans_labels_full: np.ndarray,
    tsne_2d: np.ndarray,
    kmeans_labels_tsne: np.ndarray,
    true_labels_full: np.ndarray,
    classes: List[str],
    metrics: Dict[str, float],
    out_path: Path,
    lang: str = "tr",
) -> None:
    """Save 3-panel K-Means clustering visualization (PCA, t-SNE, Cluster-vs-Class Heatmap)."""
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), dpi=160)

    # Panel 1: K-Means on PCA 2D (all 18,900 Train samples)
    ax0 = axes[0]
    for k in range(10):
        mask = kmeans_labels_full == k
        ax0.scatter(
            pca_2d[mask, 0],
            pca_2d[mask, 1],
            s=5,
            alpha=0.45,
            color=cmap(k),
            label=f"C{k} ({int(mask.sum())})",
            edgecolors="none",
        )
    ax0.scatter(
        pca_centroids_2d[:, 0],
        pca_centroids_2d[:, 1],
        s=170,
        marker="*",
        c="black",
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
    )
    ax0.set_title(
        "K-Means (k=10) - PCA 2D (Train: 18,900)" if lang == "en" else "K-Means (k=10) - PCA 2D (Train: 18.900)",
        fontsize=11,
        fontweight="bold",
    )
    ax0.set_xlabel("PC1")
    ax0.set_ylabel("PC2")
    ax0.grid(True, linestyle="--", alpha=0.25)
    ax0.legend(loc="upper right", fontsize=7.5, markerscale=2.0, ncol=2)

    # Panel 2: K-Means on t-SNE 2D (5,000 stratified Train samples)
    ax1 = axes[1]
    for k in range(10):
        mask = kmeans_labels_tsne == k
        ax1.scatter(
            tsne_2d[mask, 0],
            tsne_2d[mask, 1],
            s=8,
            alpha=0.55,
            color=cmap(k),
            label=f"C{k}",
            edgecolors="none",
        )
    ax1.set_title(
        "K-Means (k=10) - t-SNE 2D (Train sample: 5,000)" if lang == "en" else "K-Means (k=10) - t-SNE 2D (Train orneklem: 5.000)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("t-SNE 1")
    ax1.set_ylabel("t-SNE 2")
    ax1.grid(True, linestyle="--", alpha=0.25)

    # Panel 3: Cluster vs True Class row-normalized contingency matrix
    ax2 = axes[2]
    contingency = np.zeros((10, 10), dtype=np.int64)
    for cl, tr in zip(kmeans_labels_full, true_labels_full):
        contingency[cl, tr] += 1
    row_sums = np.maximum(contingency.sum(axis=1, keepdims=True), 1)
    norm_mat = contingency / row_sums

    im = ax2.imshow(norm_mat, cmap="Blues", aspect="auto", vmin=0.0, vmax=1.0)
    ax2.set_title(
        "Cluster vs. True Class Proportion (Row-Normalized)" if lang == "en" else "Kume vs Gercek Sinif Orani (Satir Normalize)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xticks(range(10))
    ax2.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(10))
    ax2.set_yticklabels([f"C{k}" for k in range(10)], fontsize=9)
    for r in range(10):
        for c in range(10):
            val = norm_mat[r, c]
            if val >= 0.12:
                color = "white" if val > 0.55 else "black"
                ax2.text(c, r, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    suptitle_prefix = (
        "EuroSAT Train K-Means Clustering (k=10, on PCA-50)"
        if lang == "en"
        else "EuroSAT Train K-Means Clustering (k=10, PCA-50 uzerinde)"
    )
    fig.suptitle(
        f"{suptitle_prefix} | "
        f"Silhouette: {metrics['silhouette']:.4f} | ARI: {metrics['ari']:.4f} | NMI: {metrics['nmi']:.4f}",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="EuroSAT EDA, quality checks, and clustering plots")
    parser.add_argument("--outputs_dir", type=str, default="./outputs")
    parser.add_argument("--lang", type=str, default="tr", choices=["tr", "en"])
    parser.add_argument("--plots_only", action="store_true")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    with Path("./splits/eurosat_splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)

    train_indices: List[int] = splits["train_indices"]
    val_indices: List[int] = splits["val_indices"]
    test_indices: List[int] = splits["test_indices"]

    split_membership: Dict[int, str] = {}
    for i in train_indices:
        split_membership[i] = "train"
    for i in val_indices:
        split_membership[i] = "val"
    for i in test_indices:
        split_membership[i] = "test"

    dataset = EuroSAT(root="./data", download=False)
    classes = dataset.classes

    quality_report = {}
    if not args.plots_only:
        print("=== 1. Veri Kalite ve Duplicate Kontrolleri (27.000 goruntu) ===")
        quality_report = run_quality_and_duplicate_checks(dataset, split_membership)
        print(f"Diskteki dosya sayisi       : {quality_report['total_disk_files']}")
        print(f"Dataset indeks sayisi       : {quality_report['total_indexed_samples']}")
        print(f"Indekslenmemis dosya        : {quality_report['unindexed_files_count']}")
        print(f"Bozuk / okunamayan dosya    : {quality_report['corrupted_files_count']}")
        print(f"Eksik / hatali etiket       : {quality_report['invalid_labels_count']}")
        print(f"Beklenmeyen boyut           : {quality_report['unexpected_shapes_count']}")
        print(
            f"Ham dosya duplicate grubu   : {quality_report['raw_duplicate_groups_count']} "
            f"(fazla kopya: {quality_report['raw_duplicate_extra_files']})"
        )
        print(
            f"Piksel-birebir duplicate    : {quality_report['pixel_duplicate_groups_count']} "
            f"(fazla kopya: {quality_report['pixel_duplicate_extra_files']})"
        )
        if quality_report["pixel_duplicate_examples"]:
            print("Ornek pixel-duplicate gruplari:")
            for ex in quality_report["pixel_duplicate_examples"][:5]:
                print(f"  - count={ex['count']}, splits={ex['splits']}, classes={ex['classes']}")

    print("\n=== 2. Train-Only Piksel Mean & Median (18.900 Train goruntusu) ===")
    train_flat, train_labels, stats = load_train_images_and_stats(dataset, train_indices)
    print(f"Train Mean [0, 1]   (R, G, B): {stats['train_mean_0_1']}")
    print(f"Train Mean [0, 255] (R, G, B): {stats['train_mean_0_255']}")
    print(f"Train Median [0, 1]   (R, G, B): {stats['train_median_0_1']}")
    print(f"Train Median [0, 255] (R, G, B): {stats['train_median_0_255']}")
    print(
        f"Genel Train Mean: {stats['train_global_mean_0_1']} ({stats['train_global_mean_0_255']}/255) | "
        f"Genel Train Median: {stats['train_global_median_0_1']} ({stats['train_global_median_0_255']}/255)"
    )

    print("\n=== 3. PCA, t-SNE ve K-Means (Sadece Train, Sadece Gorsellestirme) ===")
    pca = PCA(n_components=50, random_state=42)
    pca_50 = pca.fit_transform(train_flat)
    pca_2d = pca_50[:, :2]
    var_pc1 = float(pca.explained_variance_ratio_[0] * 100.0)
    var_pc2 = float(pca.explained_variance_ratio_[1] * 100.0)
    var_50 = float(pca.explained_variance_ratio_.sum() * 100.0)
    print(f"PCA aciklanan varyans -> PC1: {var_pc1:.2f}%, PC2: {var_pc2:.2f}%, Ilk 50 PC: {var_50:.2f}%")

    # K-Means (k=10) on PCA-50 Train features
    kmeans = KMeans(n_clusters=10, n_init=10, random_state=42)
    kmeans_labels = kmeans.fit_predict(pca_50)
    kmeans_centroids_2d = kmeans.cluster_centers_[:, :2]

    sil = float(silhouette_score(pca_50, kmeans_labels, sample_size=5000, random_state=42))
    ari = float(adjusted_rand_score(train_labels, kmeans_labels))
    nmi = float(normalized_mutual_info_score(train_labels, kmeans_labels))
    print(f"K-Means (k=10) metrikleri -> Silhouette(n=5000): {sil:.4f} | ARI: {ari:.4f} | NMI: {nmi:.4f}")

    # Stratified 5,000-sample subset of Train for crisp, non-overplotted t-SNE visualization
    sss = StratifiedShuffleSplit(n_splits=1, train_size=5000, random_state=42)
    tsne_idx, _ = next(sss.split(pca_50, train_labels))
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    tsne_2d = tsne.fit_transform(pca_50[tsne_idx])
    print("t-SNE tamamlandi (Train icinden stratified 5.000 ornek).")

    pca_path = outputs_dir / "pca_train.png"
    tsne_path = outputs_dir / "tsne_train.png"
    kmeans_path = outputs_dir / "kmeans_clustering_train.png"

    plot_scatter_by_label(
        coords=pca_2d,
        labels=train_labels,
        label_names=classes,
        title="EuroSAT Train PCA Visualization (18,900 Images)" if args.lang == "en" else "EuroSAT Train PCA Gorsellestirmesi (18.900 Goruntu)",
        xlabel=f"PC1 ({var_pc1:.2f}% variance)" if args.lang == "en" else f"PC1 ({var_pc1:.2f}% varyans)",
        ylabel=f"PC2 ({var_pc2:.2f}% variance)" if args.lang == "en" else f"PC2 ({var_pc2:.2f}% varyans)",
        out_path=pca_path,
    )

    plot_scatter_by_label(
        coords=tsne_2d,
        labels=train_labels[tsne_idx],
        label_names=classes,
        title="EuroSAT Train t-SNE Visualization (Stratified 5,000 Train Samples)" if args.lang == "en" else "EuroSAT Train t-SNE Gorsellestirmesi (Stratified 5.000 Train Ornegi)",
        xlabel="t-SNE Dimension 1" if args.lang == "en" else "t-SNE Boyut 1",
        ylabel="t-SNE Dimension 2" if args.lang == "en" else "t-SNE Boyut 2",
        out_path=tsne_path,
    )

    plot_kmeans_summary(
        pca_2d=pca_2d,
        pca_centroids_2d=kmeans_centroids_2d,
        kmeans_labels_full=kmeans_labels,
        tsne_2d=tsne_2d,
        kmeans_labels_tsne=kmeans_labels[tsne_idx],
        true_labels_full=train_labels,
        classes=classes,
        metrics={"silhouette": sil, "ari": ari, "nmi": nmi},
        out_path=kmeans_path,
        lang=args.lang,
    )

    if not args.plots_only:
        full_report = {
            "quality_and_duplicates": quality_report,
            "train_stats": stats,
            "pca": {
                "pc1_explained_variance_pct": round(var_pc1, 4),
                "pc2_explained_variance_pct": round(var_pc2, 4),
                "top50_explained_variance_pct": round(var_50, 4),
            },
            "kmeans": {
                "n_clusters": 10,
                "silhouette_score_5000": round(sil, 4),
                "adjusted_rand_index": round(ari, 4),
                "normalized_mutual_info": round(nmi, 4),
            },
            "tsne": {
                "train_stratified_samples": 5000,
                "perplexity": 30,
            },
            "outputs": {
                "pca_plot": str(pca_path.resolve()),
                "tsne_plot": str(tsne_path.resolve()),
                "kmeans_plot": str(kmeans_path.resolve()),
            },
        }
        with (outputs_dir / "eda_quality_report.json").open("w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)

    print("\nKaydedilen ciktilar:")
    print(f"  - {pca_path.resolve()}")
    print(f"  - {tsne_path.resolve()}")
    print(f"  - {kmeans_path.resolve()}")
    print(f"  - {(outputs_dir / 'eda_quality_report.json').resolve()}")


if __name__ == "__main__":
    main()
