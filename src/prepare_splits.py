"""EuroSAT stratified split generator and train-only channel statistics calculator.

Produces:
- Main stratified split: 70% Train (18,900) / 15% Val (4,050) / 15% Test (4,050)
- Nested stratified low-label subsets from Train: 1% (189) ⊂ 5% (945) ⊂ 20% (3,780) ⊂ 100% (18,900)
  for seeds [42, 123, 999]
- Train-only RGB channel mean and std (computed strictly on the 18,900 Train images)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import EuroSAT


MAIN_SPLIT_SEED = 42
SUBSET_SEEDS = [42, 123, 999]
SUBSET_FRACTIONS = {
    "1pct": 0.01,
    "5pct": 0.05,
    "20pct": 0.20,
}


def stratified_split_indices(
    indices: Sequence[int],
    targets: Sequence[int],
    train_size: int,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Split `indices` into `(selected, remainder)` stratified by `targets`."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    y_arr = np.asarray([targets[i] for i in idx_arr], dtype=np.int64)
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=train_size,
        random_state=seed,
    )
    sel_pos, rem_pos = next(splitter.split(idx_arr, y_arr))
    return sorted(idx_arr[sel_pos].tolist()), sorted(idx_arr[rem_pos].tolist())


def count_by_class(
    indices: Sequence[int],
    targets: Sequence[int],
    classes: Sequence[str],
) -> Dict[str, int]:
    """Return class-name -> sample-count dictionary preserving class order."""
    counts = Counter(targets[i] for i in indices)
    return {cls_name: int(counts.get(idx, 0)) for idx, cls_name in enumerate(classes)}


def compute_train_channel_stats(
    dataset: EuroSAT,
    train_indices: Sequence[int],
    batch_size: int = 512,
) -> Tuple[List[float], List[float]]:
    """Compute RGB channel mean and std strictly over `train_indices` in float64."""
    subset = Subset(dataset, list(train_indices))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for images, _ in loader:
        b, c, h, w = images.shape
        pixels = images.to(torch.float64).permute(1, 0, 2, 3).reshape(c, -1)
        channel_sum += pixels.sum(dim=1)
        channel_sq_sum += (pixels * pixels).sum(dim=1)
        total_pixels += b * h * w

    mean = channel_sum / total_pixels
    var = (channel_sq_sum / total_pixels) - (mean * mean)
    std = torch.sqrt(var)
    return [round(float(x), 6) for x in mean], [round(float(x), 6) for x in std]


def build_nested_subsets(
    train_indices: Sequence[int],
    targets: Sequence[int],
    seeds: Sequence[int],
) -> Dict[str, Dict[str, List[int]]]:
    """Build nested stratified subsets (1% ⊂ 5% ⊂ 20% ⊂ 100%) for each seed."""
    n_train = len(train_indices)
    n_20 = int(round(n_train * SUBSET_FRACTIONS["20pct"]))
    n_5 = int(round(n_train * SUBSET_FRACTIONS["5pct"]))
    n_1 = int(round(n_train * SUBSET_FRACTIONS["1pct"]))

    nested: Dict[str, Dict[str, List[int]]] = {}
    for seed in seeds:
        sub_20, _ = stratified_split_indices(train_indices, targets, n_20, seed)
        sub_5, _ = stratified_split_indices(sub_20, targets, n_5, seed)
        sub_1, _ = stratified_split_indices(sub_5, targets, n_1, seed)

        s1, s5, s20, s100 = set(sub_1), set(sub_5), set(sub_20), set(train_indices)
        assert len(sub_1) == n_1 == 189, f"Expected 189, got {len(sub_1)}"
        assert len(sub_5) == n_5 == 945, f"Expected 945, got {len(sub_5)}"
        assert len(sub_20) == n_20 == 3780, f"Expected 3780, got {len(sub_20)}"
        assert s1.issubset(s5) and s5.issubset(s20) and s20.issubset(s100), (
            f"Nesting check failed for seed={seed}"
        )

        nested[str(seed)] = {
            "1pct": sub_1,
            "5pct": sub_5,
            "20pct": sub_20,
        }
    return nested


def verify_main_splits(
    dataset: EuroSAT,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
) -> None:
    """Assert exact counts, disjointness, and zero path overlap across splits."""
    assert len(train_idx) == 18900, f"Train len {len(train_idx)} != 18900"
    assert len(val_idx) == 4050, f"Val len {len(val_idx)} != 4050"
    assert len(test_idx) == 4050, f"Test len {len(test_idx)} != 4050"

    s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_idx)
    assert s_tr.isdisjoint(s_va)
    assert s_tr.isdisjoint(s_te)
    assert s_va.isdisjoint(s_te)
    assert len(s_tr | s_va | s_te) == len(dataset) == 27000

    p_tr = {dataset.samples[i][0] for i in train_idx}
    p_va = {dataset.samples[i][0] for i in val_idx}
    p_te = {dataset.samples[i][0] for i in test_idx}
    assert p_tr.isdisjoint(p_va) and p_tr.isdisjoint(p_te) and p_va.isdisjoint(p_te)


def main() -> None:
    data_root = Path("./data")
    splits_dir = Path("./splits")
    splits_dir.mkdir(parents=True, exist_ok=True)

    dataset = EuroSAT(
        root=str(data_root),
        transform=transforms.ToTensor(),
        download=False,
    )
    all_indices = list(range(len(dataset)))
    targets = dataset.targets
    classes = dataset.classes

    # 70% Train (18,900), 30% Temp (8,100) -> 15% Val (4,050) + 15% Test (4,050)
    train_idx, temp_idx = stratified_split_indices(
        all_indices, targets, train_size=18900, seed=MAIN_SPLIT_SEED
    )
    val_idx, test_idx = stratified_split_indices(
        temp_idx, targets, train_size=4050, seed=MAIN_SPLIT_SEED
    )

    verify_main_splits(dataset, train_idx, val_idx, test_idx)
    nested_subsets = build_nested_subsets(train_idx, targets, SUBSET_SEEDS)
    train_mean, train_std = compute_train_channel_stats(dataset, train_idx)

    main_counts = {
        "train": count_by_class(train_idx, targets, classes),
        "val": count_by_class(val_idx, targets, classes),
        "test": count_by_class(test_idx, targets, classes),
    }

    subset_counts = {
        seed_str: {
            pct: count_by_class(idxs, targets, classes)
            for pct, idxs in pct_map.items()
        }
        for seed_str, pct_map in nested_subsets.items()
    }

    splits_payload = {
        "dataset": "EuroSAT",
        "data_root": str(data_root),
        "num_samples": len(dataset),
        "num_classes": len(classes),
        "classes": classes,
        "class_to_idx": dataset.class_to_idx,
        "main_split_seed": MAIN_SPLIT_SEED,
        "subset_seeds": SUBSET_SEEDS,
        "train_channel_mean": train_mean,
        "train_channel_std": train_std,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "subsets": nested_subsets,
    }

    summary_payload = {
        "dataset": "EuroSAT",
        "num_samples": len(dataset),
        "split_sizes": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "main_split_seed": MAIN_SPLIT_SEED,
        "subset_seeds": SUBSET_SEEDS,
        "train_channel_mean": train_mean,
        "train_channel_std": train_std,
        "main_class_counts": main_counts,
        "subset_sizes": {
            seed_str: {pct: len(idxs) for pct, idxs in pct_map.items()}
            for seed_str, pct_map in nested_subsets.items()
        },
        "subset_class_counts": subset_counts,
        "leakage_checks": {
            "train_val_disjoint": True,
            "train_test_disjoint": True,
            "val_test_disjoint": True,
            "stats_computed_on": "train_only (18,900)",
            "nested_subsets_verified": True,
        },
    }

    with (splits_dir / "eurosat_splits.json").open("w", encoding="utf-8") as f:
        json.dump(splits_payload, f, indent=2)

    with (splits_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("=== Ana Veri Bolme Ozeti (Seed = 42) ===")
    print(f"Toplam: {len(dataset)} | Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
    print("\nSinif Bazli Dagilim:")
    print(f"{'Sinif':<24} {'Toplam':>7} {'Train':>7} {'Val':>7} {'Test':>7}")
    print("-" * 56)
    for cls_name in classes:
        tr_c = main_counts["train"][cls_name]
        va_c = main_counts["val"][cls_name]
        te_c = main_counts["test"][cls_name]
        tot_c = tr_c + va_c + te_c
        print(f"{cls_name:<24} {tot_c:>7} {tr_c:>7} {va_c:>7} {te_c:>7}")
    print("-" * 56)
    print(f"{'TOPLAM':<24} {len(dataset):>7} {len(train_idx):>7} {len(val_idx):>7} {len(test_idx):>7}")

    print("\n=== Sizinti Korumasi ve Train Kanal Istatistikleri ===")
    print("Disjoint kontrolu (Train/Val/Test index ve dosya yolu cakismasi): 0 (BASARILI)")
    print(f"Train-only RGB Mean (18,900 goruntu): {train_mean}")
    print(f"Train-only RGB Std  (18,900 goruntu): {train_std}")

    print("\n=== Ic Ice Az Etiketli Alt Kumeler (%1 ⊂ %5 ⊂ %20 ⊂ %100) ===")
    for seed_str in [str(s) for s in SUBSET_SEEDS]:
        s_map = nested_subsets[seed_str]
        print(
            f"\nSeed {seed_str}: 1%={len(s_map['1pct'])}, 5%={len(s_map['5pct'])}, "
            f"20%={len(s_map['20pct'])}, 100%={len(train_idx)} | Ic ice dogrulama: OK"
        )
        print(f"  {'Sinif':<24} {'1%':>6} {'5%':>6} {'20%':>6} {'100%':>7}")
        for cls_name in classes:
            c1 = subset_counts[seed_str]["1pct"][cls_name]
            c5 = subset_counts[seed_str]["5pct"][cls_name]
            c20 = subset_counts[seed_str]["20pct"][cls_name]
            c100 = main_counts["train"][cls_name]
            print(f"  {cls_name:<24} {c1:>6} {c5:>6} {c20:>6} {c100:>7}")

    print(f"\nKaydedilen dosyalar:")
    print(f"  - {(splits_dir / 'eurosat_splits.json').resolve()}")
    print(f"  - {(splits_dir / 'summary.json').resolve()}")


if __name__ == "__main__":
    main()
