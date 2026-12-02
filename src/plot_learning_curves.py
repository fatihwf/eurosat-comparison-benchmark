"""Plot Train Loss & Val Loss vs. Epoch curves from saved metrics.json histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REGIMES = ["1pct", "5pct", "20pct", "100pct"]
SEEDS = [42, 123, 999]


def load_run_histories(runs_root: Path, run_name: str) -> Dict[str, List[Dict]]:
    """Load metrics.json histories grouped by regime for a given run_name."""
    grouped: Dict[str, List[Dict]] = {}
    for regime in REGIMES:
        items = []
        for seed in SEEDS:
            mpath = runs_root / run_name / regime / f"seed_{seed}" / "metrics.json"
            if mpath.exists():
                with mpath.open("r", encoding="utf-8") as f:
                    items.append(json.load(f))
        if items:
            grouped[regime] = items
    return grouped


def plot_single_run_curves(
    run_name: str,
    grouped: Dict[str, List[Dict]],
    out_path: Path,
) -> None:
    """Plot 2x2 Train/Val Loss vs. Epoch curves (mean ± std across seeds) for one strategy."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    axes_flat = axes.ravel()

    for ax, regime in zip(axes_flat, REGIMES):
        items = grouped.get(regime, [])
        if not items:
            ax.set_title(f"{regime} (veri yok)")
            ax.axis("off")
            continue

        epochs = np.array([h["epoch"] for h in items[0]["history"]], dtype=np.int32)
        tr_losses = np.array([[h["train_loss"] for h in it["history"]] for it in items], dtype=np.float64)
        va_losses = np.array([[h["val_loss"] for h in it["history"]] for it in items], dtype=np.float64)
        best_eps = [it["best_epoch"] for it in items]

        tr_mean, tr_std = tr_losses.mean(axis=0), tr_losses.std(axis=0, ddof=1 if len(items) > 1 else 0)
        va_mean, va_std = va_losses.mean(axis=0), va_losses.std(axis=0, ddof=1 if len(items) > 1 else 0)

        ax.plot(epochs, tr_mean, color="#1f77b4", lw=2.0, label="Train Loss (ort.)")
        ax.fill_between(epochs, tr_mean - tr_std, tr_mean + tr_std, color="#1f77b4", alpha=0.18)

        ax.plot(epochs, va_mean, color="#d62728", lw=2.0, label="Val Loss (ort.)")
        ax.fill_between(epochs, va_mean - va_std, va_mean + va_std, color="#d62728", alpha=0.18)

        mean_best_ep = float(np.mean(best_eps))
        ax.axvline(mean_best_ep, color="#2ca02c", linestyle="--", lw=1.2, alpha=0.8, label=f"Ort. Best Ep ({mean_best_ep:.0f})")

        n_samples = items[0]["config"]["num_train_samples"]
        test_acc_mean = np.mean([it["test_top1_acc"] * 100.0 for it in items])
        ax.set_title(
            f"{regime} (n={n_samples}) | Test Acc: {test_acc_mean:.2f}%",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"{run_name} — Train Loss & Val Loss vs. Epoch (3 Seed Ort. ± Std)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_val_loss_comparison(
    all_runs: Dict[str, Dict[str, List[Dict]]],
    out_path: Path,
) -> None:
    """Compare Val Loss curves across all completed strategies per regime."""
    colors = {
        "scratch": "#4c566a",
        "imagenet_linear_probe": "#1f77b4",
        "imagenet_partial_ft": "#ff7f0e",
        "imagenet_full_ft": "#2ca02c",
    }
    labels = {
        "scratch": "Scratch",
        "imagenet_linear_probe": "ImageNet Linear Probe",
        "imagenet_partial_ft": "ImageNet Partial FT (layer4+fc)",
        "imagenet_full_ft": "ImageNet Full FT",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    for ax, regime in zip(axes.ravel(), REGIMES):
        for run_name, grouped in all_runs.items():
            items = grouped.get(regime, [])
            if not items:
                continue
            epochs = np.array([h["epoch"] for h in items[0]["history"]], dtype=np.int32)
            va_losses = np.array([[h["val_loss"] for h in it["history"]] for it in items], dtype=np.float64)
            va_mean = va_losses.mean(axis=0)
            ax.plot(
                epochs,
                va_mean,
                color=colors.get(run_name, None),
                lw=2.0,
                label=labels.get(run_name, run_name),
            )
        ax.set_title(f"Val Loss Karsilastirmasi — {regime}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val Loss")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Strateji Bazli Val Loss vs. Epoch Karsilastirmasi", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot saved Train/Val loss curves")
    parser.add_argument(
        "--run_names",
        nargs="+",
        default=["scratch", "imagenet_linear_probe", "imagenet_partial_ft", "imagenet_full_ft"],
    )
    parser.add_argument("--runs_root", type=str, default="./runs")
    parser.add_argument("--outputs_dir", type=str, default="./outputs")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    loaded_runs: Dict[str, Dict[str, List[Dict]]] = {}
    for run_name in args.run_names:
        grouped = load_run_histories(runs_root, run_name)
        if not grouped:
            print(f"[Skip] No completed runs found for '{run_name}'")
            continue
        loaded_runs[run_name] = grouped
        out_path = outputs_dir / f"loss_curves_{run_name}.png"
        plot_single_run_curves(run_name, grouped, out_path)
        print(f"[Saved] {out_path.resolve()} (regimes: {list(grouped.keys())})")

    if len(loaded_runs) >= 2:
        comp_path = outputs_dir / "loss_curves_comparison.png"
        plot_val_loss_comparison(loaded_runs, comp_path)
        print(f"[Saved] {comp_path.resolve()}")


if __name__ == "__main__":
    main()
