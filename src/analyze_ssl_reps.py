"""Analyze SimCLR pretraining curves and compare frozen Test representations via K-Means."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def eval_kmeans_l2(npz_path: Path) -> Dict[str, float]:
    """Compute K-Means (k=10) metrics on L2-normalized Test embeddings."""
    data = np.load(npz_path)
    emb = data["embeddings"].astype(np.float64)
    targets = data["targets"]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_l2 = emb / np.maximum(norms, 1e-12)

    km = KMeans(n_clusters=10, n_init=10, random_state=42)
    cids = km.fit_predict(emb_l2)
    return {
        "silhouette": round(float(silhouette_score(emb_l2, cids)), 4),
        "ari": round(float(adjusted_rand_score(targets, cids)), 4),
        "nmi": round(float(normalized_mutual_info_score(targets, cids)), 4),
        "feature_std": round(float(emb_l2.std(axis=0).mean()), 4),
    }


def plot_simclr_curves(
    std_metrics: Dict,
    dom_metrics: Dict,
    out_path: Path,
    lang: str = "tr",
) -> None:
    """Plot NT-Xent loss, Val k-NN Acc, and L2 feature std over 200 pretraining epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), dpi=160)

    for label, m, color in [
        ("simclr_standard", std_metrics, "#1f77b4"),
        ("simclr_domain", dom_metrics, "#ff7f0e"),
    ]:
        hist = m["history"]
        ep_all = [h["epoch"] for h in hist]
        loss_all = [h["nt_xent_loss"] for h in hist]
        axes[0].plot(ep_all, loss_all, color=color, lw=2.0, label=label)

        eval_pts = [h for h in hist if "val_knn_acc" in h]
        ep_ev = [h["epoch"] for h in eval_pts]
        knn_acc = [h["val_knn_acc"] * 100.0 for h in eval_pts]
        fstd = [h["feature_std"] for h in eval_pts]
        axes[1].plot(ep_ev, knn_acc, marker="o", ms=4, color=color, lw=2.0, label=label)
        axes[2].plot(ep_ev, fstd, marker="s", ms=4, color=color, lw=2.0, label=label)

    axes[0].set_title("NT-Xent Loss vs. Epoch", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("NT-Xent Loss (tau=0.2)")
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend()

    lp_label = "ImageNet Linear Probe (93.68%)" if lang == "en" else "ImageNet Linear Probe (%93.68)"
    axes[1].axhline(93.68, color="#2ca02c", linestyle="--", lw=1.4, label=lp_label)
    axes[1].set_title("Val k-NN Accuracy (k=20, tau=0.1)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="lower right")

    theo_label = "Theoretical 1/sqrt(512) = 0.0442" if lang == "en" else "Teorik 1/sqrt(512) = 0.0442"
    axes[2].axhline(1.0 / np.sqrt(512), color="gray", linestyle="--", lw=1.4, label=theo_label)
    axes[2].set_title(
        "Representation Collapse Check (L2 Std)" if lang == "en" else "Temsil Cokmesi Kontrolu (L2 Std)",
        fontsize=11,
        fontweight="bold",
    )
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Mean Dimension Std" if lang == "en" else "Ortalama Boyut Std")
    axes[2].grid(True, linestyle="--", alpha=0.3)
    axes[2].legend(loc="lower right")

    suptitle = (
        "SimCLR Pretraining Convergence (200 Epochs, 18,900 Unlabeled Train Images)"
        if lang == "en"
        else "SimCLR On Egitim Yakinsamasi (200 Epoch, 18.900 Etiketsiz Train)"
    )
    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SimCLR representations and plot curves")
    parser.add_argument("--outputs_dir", type=str, default="./outputs")
    parser.add_argument("--lang", type=str, default="tr", choices=["tr", "en"])
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    with Path("./runs/simclr_standard/pretrain_metrics.json").open("r", encoding="utf-8") as f:
        std_m = json.load(f)
    with Path("./runs/simclr_domain/pretrain_metrics.json").open("r", encoding="utf-8") as f:
        dom_m = json.load(f)

    plot_path = outputs_dir / "simclr_pretrain_curves.png"
    plot_simclr_curves(std_m, dom_m, plot_path, lang=args.lang)

    targets_to_eval = {
        "imagenet_raw": Path("./runs/imagenet_raw/test_embeddings.npz"),
        "simclr_standard_ep200": Path("./runs/simclr_standard/test_embeddings.npz"),
        "simclr_domain_ep200": Path("./runs/simclr_domain/test_embeddings.npz"),
        "scratch_100pct_seed42": Path("./runs/scratch/100pct/seed_42/test_embeddings.npz"),
    }

    rep_results = {}
    print("=== Test Seti (4.050 Goruntu) L2-Normalize K-Means (k=10) Karsilastirmasi ===")
    print(f"{'Temsil':<24} {'Silhouette':>11} {'ARI':>9} {'NMI':>9} {'Feat Std':>10}")
    print("-" * 66)
    for name, npz_p in targets_to_eval.items():
        if not npz_p.exists():
            continue
        res = eval_kmeans_l2(npz_p)
        rep_results[name] = res
        print(
            f"{name:<24} {res['silhouette']:>11.4f} {res['ari']:>9.4f} "
            f"{res['nmi']:>9.4f} {res['feature_std']:>10.4f}"
        )

    with (outputs_dir / "ssl_representation_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(rep_results, f, indent=2)
    print(f"\nGrafik kaydedildi: {plot_path.resolve()}")


if __name__ == "__main__":
    main()
