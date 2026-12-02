"""Unified downstream training script for EuroSAT (Scratch, Linear Probe, Fine-Tune).

Uses splits/eurosat_splits.json (zero-leakage train-only normalization and nested subsets),
standard ResNet-18 backbone at 128x128 resolution, D4 satellite symmetries, AMP, and
locked single-pass evaluation on the 4,050 Test images.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms
from torchvision.datasets import EuroSAT
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

REGIME_BATCH_SIZE: Dict[str, int] = {
    "1pct": 16,
    "5pct": 32,
    "20pct": 64,
    "100pct": 128,
}

MODE_EPOCHS: Dict[str, Dict[str, int]] = {
    "scratch": {"1pct": 150, "5pct": 120, "20pct": 100, "100pct": 100},
    "linear_probe": {"1pct": 80, "5pct": 60, "20pct": 50, "100pct": 50},
    "partial_ft": {"1pct": 100, "5pct": 80, "20pct": 60, "100pct": 50},
    "full_ft": {"1pct": 100, "5pct": 80, "20pct": 60, "100pct": 50},
    "fine_tune": {"1pct": 100, "5pct": 80, "20pct": 60, "100pct": 50},
}

MODE_DEFAULT_LRS: Dict[str, Tuple[Optional[float], float]] = {
    "scratch": (None, 1e-3),
    "linear_probe": (None, 3e-3),
    "partial_ft": (3e-4, 1e-3),
    "full_ft": (1e-4, 1e-3),
    "fine_tune": (1e-4, 1e-3),
}


class RandomRightAngleRotation:
    """Picklable transform rotating PIL image by a random angle in {0, 90, 180, 270}."""

    def __init__(self, angles: Sequence[int] = (0, 90, 180, 270)) -> None:
        self.angles = tuple(angles)

    def __call__(self, img: Image.Image) -> Image.Image:
        angle = random.choice(self.angles)
        return img if angle == 0 else TF.rotate(img, angle)


class CachedEuroSATSubset(Dataset):
    """In-memory RGB uint8 cache for fast, deterministic PIL transform execution."""

    def __init__(
        self,
        images_uint8: np.ndarray,
        targets: np.ndarray,
        indices: Sequence[int],
        transform: transforms.Compose,
    ) -> None:
        idx_arr = np.asarray(indices, dtype=np.int64)
        self.images_uint8 = images_uint8[idx_arr]
        self.targets = targets[idx_arr]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, pos: int) -> Tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images_uint8[pos])
        return self.transform(img), int(self.targets[pos])


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy RNGs inside DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_eval_tensor_dataset(
    images_uint8: np.ndarray,
    targets: np.ndarray,
    indices: Sequence[int],
    eval_tf: transforms.Compose,
) -> TensorDataset:
    """Precompute deterministic Val/Test tensors once (bit-for-bit identical to per-epoch eval)."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    tensors = [eval_tf(Image.fromarray(images_uint8[i])) for i in idx_arr]
    x = torch.stack(tensors, dim=0)
    y = torch.tensor(targets[idx_arr], dtype=torch.long)
    return TensorDataset(x, y)


def set_seed(seed: int) -> None:
    """Lock Python, NumPy, PyTorch, and CUDA RNG states."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_transforms(
    img_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build satellite-physics-preserving Train and deterministic Eval transforms."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.8, 1.0),
                ratio=(1.0, 1.0),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            RandomRightAngleRotation(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf


def preload_eurosat_uint8(data_root: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load all 27,000 EuroSAT RGB images into a single uint8 array (~331 MB)."""
    dataset = EuroSAT(root=data_root, download=False)
    n = len(dataset)
    images = np.empty((n, 64, 64, 3), dtype=np.uint8)
    targets = np.asarray(dataset.targets, dtype=np.int64)
    for idx, (path_str, _) in enumerate(dataset.samples):
        with Image.open(path_str) as im:
            images[idx] = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return images, targets, list(dataset.classes)


def load_backbone_weights(
    model: nn.Module,
    weights_source: str,
    checkpoint_path: Optional[str],
) -> None:
    """Load pretrained weights into ResNet-18 backbone (excluding fc head)."""
    if weights_source == "imagenet":
        ref = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        state = {k: v for k, v in ref.state_dict().items() if not k.startswith("fc.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert all(k.startswith("fc.") for k in missing), f"Unexpected missing keys: {missing}"
        assert not unexpected, f"Unexpected keys: {unexpected}"
        return

    if weights_source == "checkpoint":
        if not checkpoint_path:
            raise ValueError("--checkpoint_path is required when --weights_source=checkpoint")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        raw_state = ckpt.get("backbone_state_dict", ckpt.get("model_state_dict", ckpt))
        cleaned = {}
        for k, v in raw_state.items():
            key = k.replace("backbone.", "").replace("encoder.", "")
            if not key.startswith("fc.") and not key.startswith("projector."):
                cleaned[key] = v
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        assert all(k.startswith("fc.") for k in missing), f"Missing backbone keys: {missing}"
        if unexpected:
            print(f"[Warn] Ignored unexpected checkpoint keys: {unexpected}")
        return

    raise ValueError(f"Unsupported weights_source: {weights_source}")


def build_model(
    mode: str,
    num_classes: int,
    weights_source: str,
    checkpoint_path: Optional[str],
) -> nn.Module:
    """Create standard ResNet-18 (7x7 conv1 preserved) for the selected mode."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if mode == "scratch":
        return model

    load_backbone_weights(model, weights_source=weights_source, checkpoint_path=checkpoint_path)
    if mode == "linear_probe":
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False
    elif mode == "partial_ft":
        for name, param in model.named_parameters():
            if not (name.startswith("layer4.") or name.startswith("fc.")):
                param.requires_grad = False
    elif mode not in ("full_ft", "fine_tune"):
        raise ValueError(f"Unsupported mode: {mode}")
    return model


def set_train_mode(model: nn.Module, mode: str) -> None:
    """Keep frozen backbone BatchNorm layers strictly in eval mode."""
    if mode == "linear_probe":
        model.eval()
        model.fc.train()
    elif mode == "partial_ft":
        model.eval()
        model.layer4.train()
        model.fc.train()
    else:
        model.train()


def resolve_norm_stats(
    args: argparse.Namespace,
    splits: Dict,
) -> Tuple[str, List[float], List[float]]:
    """Resolve RGB normalization mean/std without leakage."""
    src = args.norm_stats
    if src == "auto":
        src = "imagenet" if args.weights_source == "imagenet" else "train"
    if src == "imagenet":
        return "imagenet", IMAGENET_MEAN, IMAGENET_STD
    if src == "train":
        return "train", splits["train_channel_mean"], splits["train_channel_std"]
    raise ValueError(f"Unsupported norm_stats: {src}")


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    base_lr: float,
    eta_min: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """5-epoch linear warmup followed by CosineAnnealing down to eta_min."""
    min_ratio = eta_min / base_lr

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        if total_epochs <= warmup_epochs:
            return 1.0
        progress = float(epoch - (warmup_epochs - 1)) / float(total_epochs - warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    extract_embeddings: bool = False,
) -> Dict:
    """Evaluate model on Val or Test set; optionally extract 512-D avgpool embeddings."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_embs: List[np.ndarray] = []

    captured: List[torch.Tensor] = []
    hook_handle = None
    if extract_embeddings:
        def _hook(_mod: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            captured.append(out.flatten(1).detach().cpu())

        hook_handle = model.avgpool.register_forward_hook(_hook)

    try:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)

            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            if extract_embeddings:
                all_embs.append(captured.pop().numpy())
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    result: Dict = {
        "loss": total_loss / max(total_samples, 1),
        "acc": acc,
        "macro_f1": macro_f1,
        "y_true": y_true,
        "y_pred": y_pred,
    }
    if extract_embeddings:
        result["embeddings"] = np.concatenate(all_embs, axis=0).astype(np.float32)
    return result


def train_single_run(
    args: argparse.Namespace,
    regime: str,
    seed: int,
    splits: Dict,
    images_uint8: np.ndarray,
    targets: np.ndarray,
    val_ds: TensorDataset,
    test_ds: TensorDataset,
    norm_source: str,
    norm_mean: List[float],
    norm_std: List[float],
    classes: List[str],
    device: torch.device,
) -> Dict:
    """Run training, best-Val-Macro-F1 checkpointing, and single-pass Test evaluation."""
    out_dir = Path(args.output_root) / args.run_name / regime / f"seed_{seed}"
    best_ckpt_path = out_dir / "best_model.pt"
    metrics_path = out_dir / "metrics.json"
    if args.skip_existing and metrics_path.exists() and best_ckpt_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            cached_metrics = json.load(f)
        print(
            f"[Skip] {regime}/seed_{seed} already complete | "
            f"TEST Acc={cached_metrics['test_top1_acc']*100:.2f}% | "
            f"TEST Macro-F1={cached_metrics['test_macro_f1']*100:.2f}%"
        )
        return cached_metrics

    set_seed(seed)
    run_start = time.time()

    batch_size = args.batch_size if args.batch_size is not None else REGIME_BATCH_SIZE[regime]
    if args.epochs is not None:
        epochs = args.epochs
    elif args.epochs_per_regime is not None:
        epochs_map = dict(zip(args.regimes, args.epochs_per_regime))
        epochs = epochs_map[regime]
    else:
        epochs = MODE_EPOCHS[args.mode][regime]
    default_backbone_lr, default_head_lr = MODE_DEFAULT_LRS[args.mode]
    head_lr = args.lr if args.lr is not None else default_head_lr
    backbone_lr = args.backbone_lr if args.backbone_lr is not None else default_backbone_lr

    if regime == "100pct":
        train_indices = splits["train_indices"]
    else:
        train_indices = splits["subsets"][str(seed)][regime]

    train_tf, _ = build_transforms(args.img_size, norm_mean, norm_std)
    train_ds = CachedEuroSATSubset(images_uint8, targets, train_indices, train_tf)

    drop_last = 0 < (len(train_ds) % batch_size) < 8
    gen = torch.Generator()
    gen.manual_seed(seed)

    nw = args.num_workers if args.num_workers is not None else (6 if len(train_ds) >= 500 else 0)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "drop_last": drop_last,
        "num_workers": nw,
        "persistent_workers": (nw > 0),
        "worker_init_fn": seed_worker if nw > 0 else None,
        "pin_memory": (device.type == "cuda"),
        "generator": gen,
    }
    if nw > 0:
        loader_kwargs["prefetch_factor"] = 3
    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        mode=args.mode,
        num_classes=len(classes),
        weights_source=args.weights_source,
        checkpoint_path=args.checkpoint_path,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    if args.mode == "linear_probe":
        param_groups = [{"params": model.fc.parameters(), "lr": head_lr}]
    elif args.mode in ("partial_ft", "full_ft", "fine_tune") and backbone_lr is not None:
        backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
        param_groups = [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": model.fc.parameters(), "lr": head_lr},
        ]
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": head_lr}]

    optimizer = torch.optim.AdamW(param_groups, lr=head_lr, weight_decay=args.weight_decay)
    scheduler = make_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_epochs=epochs,
        warmup_epochs=args.warmup_epochs,
        base_lr=head_lr,
        eta_min=args.eta_min,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[Start] mode={args.mode} ({args.weights_source}) | regime={regime} (n={len(train_ds)}) | "
        f"seed={seed} | bs={batch_size} | drop_last={drop_last} | epochs={epochs} | "
        f"lr_head={head_lr:.1e}, lr_bb={backbone_lr if backbone_lr is not None else 'N/A'} | "
        f"trainable={trainable_params:,}/{total_params:,} | norm={norm_source}"
    )

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        set_train_mode(model, args.mode)
        train_loss_sum = 0.0
        train_correct = 0
        train_seen = 0
        current_lr = optimizer.param_groups[-1]["lr"]

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = labels.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_correct += int((logits.argmax(dim=1) == labels).sum().item())
            train_seen += bs

        scheduler.step()

        train_loss = train_loss_sum / max(train_seen, 1)
        train_acc = train_correct / max(train_seen, 1)

        val_res = evaluate(model, val_loader, criterion, device, extract_embeddings=False)
        val_loss = val_res["loss"]
        val_acc = val_res["acc"]
        val_f1 = val_res["macro_f1"]

        history.append(
            {
                "epoch": epoch,
                "lr": round(float(current_lr), 8),
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_macro_f1": val_f1,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "mode": args.mode,
                    "regime": regime,
                    "seed": seed,
                    "img_size": args.img_size,
                    "norm_source": norm_source,
                    "train_mean": norm_mean,
                    "train_std": norm_std,
                    "classes": classes,
                },
                best_ckpt_path,
            )

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:>3}/{epochs} | lr={current_lr:.2e} | "
                f"tr_loss={train_loss:.4f} tr_acc={train_acc*100:.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% val_F1={val_f1*100:.2f}%"
            )

    # Locked single-pass Test evaluation using best Val Macro-F1 checkpoint
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    save_embs = args.save_all_embeddings or (regime == "100pct" and seed == 42)
    test_res = evaluate(model, test_loader, criterion, device, extract_embeddings=save_embs)

    per_class_f1_arr = f1_score(
        test_res["y_true"],
        test_res["y_pred"],
        average=None,
        labels=list(range(len(classes))),
        zero_division=0,
    )
    per_class_f1 = {cls_name: round(float(score), 6) for cls_name, score in zip(classes, per_class_f1_arr)}
    cm = confusion_matrix(test_res["y_true"], test_res["y_pred"], labels=list(range(len(classes))))

    elapsed = time.time() - run_start
    metrics_payload = {
        "config": {
            "mode": args.mode,
            "run_name": args.run_name,
            "regime": regime,
            "seed": seed,
            "num_train_samples": len(train_ds),
            "num_val_samples": len(val_ds),
            "num_test_samples": len(test_ds),
            "img_size": args.img_size,
            "batch_size": batch_size,
            "drop_last": drop_last,
            "epochs": epochs,
            "lr": head_lr,
            "backbone_lr": backbone_lr,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "eta_min": args.eta_min,
            "weights_source": args.weights_source,
            "checkpoint_path": args.checkpoint_path,
            "norm_source": norm_source,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "trainable_params": trainable_params,
            "total_params": total_params,
        },
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 6),
        "best_val_acc": round(best_val_acc, 6),
        "test_top1_acc": round(test_res["acc"], 6),
        "test_macro_f1": round(test_res["macro_f1"], 6),
        "test_loss": round(test_res["loss"], 6),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "elapsed_seconds": round(elapsed, 2),
        "history": history,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    if save_embs:
        np.savez_compressed(
            out_dir / "test_embeddings.npz",
            embeddings=test_res["embeddings"],
            targets=test_res["y_true"],
            preds=test_res["y_pred"],
            classes=np.asarray(classes),
        )

    print(
        f"[Done] {regime}/seed_{seed} in {elapsed:.1f}s | best_ep={best_epoch} "
        f"(val_F1={best_val_f1*100:.2f}%) | TEST Acc={test_res['acc']*100:.2f}% | "
        f"TEST Macro-F1={test_res['macro_f1']*100:.2f}%"
    )
    return metrics_payload


def write_summary_csv(
    results: List[Dict],
    regimes: Sequence[str],
    summary_path: Path,
) -> None:
    """Aggregate mean ± std across seeds per regime and write summary CSV."""
    rows = []
    for regime in regimes:
        subset = [r for r in results if r["config"]["regime"] == regime]
        if not subset:
            continue
        accs = np.asarray([r["test_top1_acc"] * 100.0 for r in subset], dtype=np.float64)
        f1s = np.asarray([r["test_macro_f1"] * 100.0 for r in subset], dtype=np.float64)
        ddof = 1 if len(subset) > 1 else 0
        rows.append(
            {
                "regime": regime,
                "num_train_samples": subset[0]["config"]["num_train_samples"],
                "num_seeds": len(subset),
                "test_acc_mean_pct": round(float(accs.mean()), 4),
                "test_acc_std_pct": round(float(accs.std(ddof=ddof)), 4),
                "test_macro_f1_mean_pct": round(float(f1s.mean()), 4),
                "test_macro_f1_std_pct": round(float(f1s.std(ddof=ddof)), 4),
                "acc_mean_std": f"{accs.mean():.2f} ± {accs.std(ddof=ddof):.2f}",
                "macro_f1_mean_std": f"{f1s.mean():.2f} ± {f1s.std(ddof=ddof):.2f}",
            }
        )

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Ozet Tablo (Test Seti, 4.050 Goruntu) ===")
    print(f"{'Rejim':<8} {'Train N':>8} {'Seeds':>6} {'Accuracy (%)':>16} {'Macro-F1 (%)':>16}")
    print("-" * 58)
    for row in rows:
        print(
            f"{row['regime']:<8} {row['num_train_samples']:>8} {row['num_seeds']:>6} "
            f"{row['acc_mean_std']:>16} {row['macro_f1_mean_std']:>16}"
        )
    print(f"\nOzet CSV kaydedildi: {summary_path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EuroSAT downstream training")
    parser.add_argument(
        "--mode",
        type=str,
        default="scratch",
        choices=["scratch", "linear_probe", "partial_ft", "full_ft", "fine_tune"],
    )
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--splits_path", type=str, default="./splits/eurosat_splits.json")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--output_root", type=str, default="./runs")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["1pct", "5pct", "20pct", "100pct"],
        choices=["1pct", "5pct", "20pct", "100pct"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999])
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epochs_per_regime", nargs="+", type=int, default=None)
    parser.add_argument(
        "--weights_source",
        type=str,
        default="none",
        choices=["none", "imagenet", "checkpoint"],
    )
    parser.add_argument(
        "--norm_stats",
        type=str,
        default="auto",
        choices=["auto", "train", "imagenet"],
    )
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--save_all_embeddings", action="store_true")
    parser.add_argument("--extract_raw_embeddings", action="store_true")
    parser.add_argument("--raw_embeddings_dir", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def save_raw_backbone_test_embeddings(
    args: argparse.Namespace,
    test_ds: TensorDataset,
    classes: List[str],
    device: torch.device,
) -> None:
    """Extract 512-D avgpool Test embeddings from the unmodified pretrained backbone."""
    out_dir = Path(args.raw_embeddings_dir or (Path(args.output_root) / f"{args.weights_source}_raw"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "test_embeddings.npz"
    if args.skip_existing and out_path.exists():
        print(f"[Skip] Raw test embeddings already exist at {out_path}")
        return

    model = build_model(
        mode="linear_probe",
        num_classes=len(classes),
        weights_source=args.weights_source,
        checkpoint_path=args.checkpoint_path,
    ).to(device)
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    res = evaluate(model, test_loader, nn.CrossEntropyLoss(), device, extract_embeddings=True)
    np.savez_compressed(
        out_path,
        embeddings=res["embeddings"],
        targets=res["y_true"],
        classes=np.asarray(classes),
    )
    print(f"[Saved] Raw {args.weights_source} test embeddings ({res['embeddings'].shape}) -> {out_path.resolve()}")


def main() -> None:
    args = parse_args()
    if args.run_name is None:
        args.run_name = args.mode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    with Path(args.splits_path).open("r", encoding="utf-8") as f:
        splits = json.load(f)

    norm_source, norm_mean, norm_std = resolve_norm_stats(args, splits)
    print(f"Normalization: {norm_source} | mean={norm_mean} | std={norm_std}")

    t0 = time.time()
    images_uint8, targets, classes = preload_eurosat_uint8(args.data_root)
    _, eval_tf = build_transforms(args.img_size, norm_mean, norm_std)
    val_ds = build_eval_tensor_dataset(images_uint8, targets, splits["val_indices"], eval_tf)
    test_ds = build_eval_tensor_dataset(images_uint8, targets, splits["test_indices"], eval_tf)
    print(
        f"Preloaded {len(images_uint8)} RGB images + cached Val/Test tensors in "
        f"{time.time() - t0:.2f}s"
    )

    if args.extract_raw_embeddings:
        save_raw_backbone_test_embeddings(args, test_ds, classes, device)

    all_results: List[Dict] = []
    for regime in args.regimes:
        for seed in args.seeds:
            res = train_single_run(
                args=args,
                regime=regime,
                seed=seed,
                splits=splits,
                images_uint8=images_uint8,
                targets=targets,
                val_ds=val_ds,
                test_ds=test_ds,
                norm_source=norm_source,
                norm_mean=norm_mean,
                norm_std=norm_std,
                classes=classes,
                device=device,
            )
            all_results.append(res)

    summary_path = Path(args.output_root) / args.run_name / f"summary_{args.run_name}.csv"
    write_summary_csv(all_results, args.regimes, summary_path)


if __name__ == "__main__":
    main()
