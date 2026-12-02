"""SimCLR self-supervised pretraining on EuroSAT Train (18,900 unlabeled images).

Supports two augmentation ablations:
- standard: Chen et al. (2020) SimCLR recipe
- domain: Satellite-aware D4 + isotropic crop + mild color jitter + no grayscale

Performance & correctness design:
- Spatial geometry (RandomResizedCrop, Flips, D4 rotation) executes via PIL in DataLoader workers
  returning uint8 tensors (minimal IPC overhead).
- Per-sample vectorized ColorJitter, RandomGrayscale, separable GaussianBlur(k=13), and Normalize
  execute on GPU in parallel across the batch with independent per-image random parameters.
- NT-Xent loss (tau=0.2) is computed strictly in FP32 to avoid AMP overflow.
- Zero leakage: pretraining uses ONLY splits['train_indices'] and train_channel_mean/std.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms
from torchvision.datasets import EuroSAT
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class UnlabeledTensorDataset(Dataset):
    """Lightweight index dataset for GPU-resident SimCLR augmentation."""

    def __init__(self, n_samples: int) -> None:
        self.n_samples = n_samples

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> int:
        return idx


def set_seed(seed: int) -> None:
    """Lock Python, NumPy, PyTorch, and CUDA RNG states."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def preload_eurosat_uint8(data_root: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load all 27,000 EuroSAT RGB images into a single uint8 array."""
    dataset = EuroSAT(root=data_root, download=False)
    n = len(dataset)
    images = np.empty((n, 64, 64, 3), dtype=np.uint8)
    targets = np.asarray(dataset.targets, dtype=np.int64)
    for idx, (path_str, _) in enumerate(dataset.samples):
        with Image.open(path_str) as im:
            images[idx] = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return images, targets, list(dataset.classes)


class GPUSimCLRAugmentor(nn.Module):
    """Per-sample vectorized GPU spatial + photometric SimCLR augmentor."""

    def __init__(
        self,
        variant: str,
        img_size: int,
        src_size: int,
        mean: Sequence[float],
        std: Sequence[float],
        kernel_size: int = 13,
        sigma_range: Tuple[float, float] = (0.1, 2.0),
    ) -> None:
        super().__init__()
        self.variant = variant
        self.img_size = img_size
        self.src_size = src_size

        if variant == "simclr_standard":
            self.ratio_range = (0.75, 4.0 / 3.0)
            self.use_d4 = False
            self.brightness = 0.8
            self.contrast = 0.8
            self.saturation = 0.8
            self.hue = 0.2
            self.p_grayscale = 0.2
        elif variant == "simclr_domain":
            self.ratio_range = (1.0, 1.0)
            self.use_d4 = True
            self.brightness = 0.4
            self.contrast = 0.4
            self.saturation = 0.2
            self.hue = 0.05
            self.p_grayscale = 0.0
        else:
            raise ValueError(f"Unsupported SimCLR variant: {variant}")

        self.scale_range = (0.2, 1.0)
        self.p_jitter = 0.8
        self.p_blur = 0.5
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.sigma_min, self.sigma_max = sigma_range

        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer(
            "coords",
            torch.arange(-self.pad, self.pad + 1, dtype=torch.float32),
        )
        lin = torch.linspace(-1.0 + 1.0 / img_size, 1.0 - 1.0 / img_size, img_size, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("base_gx", gx.unsqueeze(0))  # (1, H_out, W_out)
        self.register_buffer("base_gy", gy.unsqueeze(0))  # (1, H_out, W_out)

    def _random_resized_crop_gpu(self, x: torch.Tensor) -> torch.Tensor:
        """Exact torchvision RandomResizedCrop.get_params + bilinear grid_sample on GPU."""
        b = x.size(0)
        h_in = w_in = self.src_size
        area = float(h_in * w_in)
        log_min, log_max = math.log(self.ratio_range[0]), math.log(self.ratio_range[1])

        tops_l: List[float] = []
        lefts_l: List[float] = []
        chs_l: List[float] = []
        cws_l: List[float] = []

        for _ in range(b):
            found = False
            for _ in range(10):
                target_area = area * random.uniform(self.scale_range[0], self.scale_range[1])
                aspect = math.exp(random.uniform(log_min, log_max)) if log_min != log_max else 1.0
                cw = int(round(math.sqrt(target_area * aspect)))
                ch = int(round(math.sqrt(target_area / aspect)))
                if 0 < cw <= w_in and 0 < ch <= h_in:
                    tops_l.append(float(random.randint(0, h_in - ch)))
                    lefts_l.append(float(random.randint(0, w_in - cw)))
                    chs_l.append(float(ch))
                    cws_l.append(float(cw))
                    found = True
                    break
            if not found:
                side = min(h_in, w_in)
                tops_l.append(float((h_in - side) // 2))
                lefts_l.append(float((w_in - side) // 2))
                chs_l.append(float(side))
                cws_l.append(float(side))

        tops = torch.tensor(tops_l, dtype=torch.float32, device=x.device).view(b, 1, 1)
        lefts = torch.tensor(lefts_l, dtype=torch.float32, device=x.device).view(b, 1, 1)
        crop_hs = torch.tensor(chs_l, dtype=torch.float32, device=x.device).view(b, 1, 1)
        crop_ws = torch.tensor(cws_l, dtype=torch.float32, device=x.device).view(b, 1, 1)

        # Map output grid [-1, 1] -> source normalized coordinates [-1, 1] (align_corners=False)
        gx = ((self.base_gx + 1.0) * 0.5 * crop_ws + lefts) / w_in * 2.0 - 1.0
        gy = ((self.base_gy + 1.0) * 0.5 * crop_hs + tops) / h_in * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)  # (B, H_out, W_out, 2)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)

    def _apply_geometry(self, x: torch.Tensor) -> torch.Tensor:
        y = self._random_resized_crop_gpu(x)
        b = y.size(0)
        hflip = torch.rand(b, device=y.device) < 0.5
        if hflip.any():
            y[hflip] = torch.flip(y[hflip], dims=[3])
        if self.use_d4:
            vflip = torch.rand(b, device=y.device) < 0.5
            if vflip.any():
                y[vflip] = torch.flip(y[vflip], dims=[2])
            rots = torch.randint(0, 4, (b,), device=y.device)
            for k in (1, 2, 3):
                mask = rots == k
                if mask.any():
                    y[mask] = torch.rot90(y[mask], k=k, dims=(2, 3))
        return y

    @staticmethod
    def _rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
        return 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]

    @staticmethod
    def _adjust_hue_batched(x: torch.Tensor, hue_factor: torch.Tensor) -> torch.Tensor:
        """Vectorized RGB -> HSV -> hue shift -> RGB matching torchvision."""
        r, g, b = x[:, 0], x[:, 1], x[:, 2]
        maxc = x.max(dim=1).values
        minc = x.min(dim=1).values
        eq = maxc == minc
        cr = maxc - minc
        s = cr / maxc.clamp_min(1e-12)
        cr_safe = cr.clamp_min(1e-12)

        rc = (maxc - r) / cr_safe
        gc = (maxc - g) / cr_safe
        bc = (maxc - b) / cr_safe

        hr = (maxc == r).float() * (bc - gc)
        hg = ((maxc == g) & (maxc != r)).float() * (2.0 + rc - bc)
        hb = ((maxc != r) & (maxc != g)).float() * (4.0 + gc - rc)
        h = ((hr + hg + hb) / 6.0) % 1.0
        h = torch.where(eq, torch.zeros_like(h), h)

        h = (h + hue_factor.view(-1, 1, 1)) % 1.0

        # HSV -> RGB
        h6 = h * 6.0
        i = torch.floor(h6).to(torch.int64) % 6
        f = h6 - torch.floor(h6)
        v = maxc
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))

        out_r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
        out_g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
        out_b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
        return torch.stack([out_r, out_g, out_b], dim=1).clamp(0.0, 1.0)

    def _apply_color_jitter(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        device = x.device
        apply_mask = torch.rand(b, 1, 1, 1, device=device) < self.p_jitter

        b_fac = torch.empty(b, 1, 1, 1, device=device).uniform_(max(0.0, 1.0 - self.brightness), 1.0 + self.brightness)
        c_fac = torch.empty(b, 1, 1, 1, device=device).uniform_(max(0.0, 1.0 - self.contrast), 1.0 + self.contrast)
        s_fac = torch.empty(b, 1, 1, 1, device=device).uniform_(max(0.0, 1.0 - self.saturation), 1.0 + self.saturation)
        h_fac = torch.empty(b, device=device).uniform_(-self.hue, self.hue)

        y = x
        order = torch.randperm(4).tolist()
        for op_id in order:
            if op_id == 0:
                y = (y * b_fac).clamp(0.0, 1.0)
            elif op_id == 1:
                gray_mean = self._rgb_to_gray(y).mean(dim=(2, 3), keepdim=True)
                y = (y * c_fac + gray_mean * (1.0 - c_fac)).clamp(0.0, 1.0)
            elif op_id == 2:
                gray = self._rgb_to_gray(y)
                y = (y * s_fac + gray * (1.0 - s_fac)).clamp(0.0, 1.0)
            else:
                y = self._adjust_hue_batched(y, h_fac)

        return torch.where(apply_mask, y, x)

    def _apply_gaussian_blur(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        device = x.device
        blur_mask = torch.rand(b, 1, 1, 1, device=device) < self.p_blur
        if not blur_mask.any():
            return x

        sigmas = torch.empty(b, 1, device=device).uniform_(self.sigma_min, self.sigma_max)
        k1d = torch.exp(-0.5 * (self.coords.unsqueeze(0) / sigmas) ** 2)
        k1d = k1d / k1d.sum(dim=1, keepdim=True)  # (B, K)

        # Separable depthwise conv across (1, B*3, H, W)
        k_repeat = k1d.unsqueeze(1).expand(b, c, self.kernel_size).reshape(b * c, 1, self.kernel_size)
        k_horiz = k_repeat.unsqueeze(2)  # (B*3, 1, 1, K)
        k_vert = k_repeat.unsqueeze(3)   # (B*3, 1, K, 1)

        y = x.reshape(1, b * c, h, w)
        y = F.pad(y, (self.pad, self.pad, 0, 0), mode="reflect")
        y = F.conv2d(y, k_horiz, groups=b * c)
        y = F.pad(y, (0, 0, self.pad, self.pad), mode="reflect")
        y = F.conv2d(y, k_vert, groups=b * c)
        y = y.reshape(b, c, h, w)

        return torch.where(blur_mask, y, x)

    @torch.no_grad()
    def forward(self, x_float_01: torch.Tensor) -> torch.Tensor:
        x = self._apply_geometry(x_float_01)
        x = self._apply_color_jitter(x)
        if self.p_grayscale > 0.0:
            gray_mask = torch.rand(x.size(0), 1, 1, 1, device=x.device) < self.p_grayscale
            gray = self._rgb_to_gray(x).expand_as(x)
            x = torch.where(gray_mask, gray, x)
        x = self._apply_gaussian_blur(x)
        return (x - self.mean) / self.std


def build_eval_tensor_dataset(
    images_uint8: np.ndarray,
    targets: np.ndarray,
    indices: Sequence[int],
    img_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> TensorDataset:
    """Precompute deterministic evaluation tensors once."""
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    idx_arr = np.asarray(indices, dtype=np.int64)
    x = torch.stack([eval_tf(Image.fromarray(images_uint8[i])) for i in idx_arr], dim=0)
    y = torch.tensor(targets[idx_arr], dtype=torch.long)
    return TensorDataset(x, y)


class SimCLRModel(nn.Module):
    """ResNet-18 backbone + 2-layer MLP projection head (512 -> 512 -> 128)."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128, bias=False),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        z = self.projector(h)
        return h, z


def nt_xent_loss_fp32(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Compute NT-Xent loss strictly in FP32 to prevent AMP overflow."""
    z1_fp32 = F.normalize(z1.float(), dim=1)
    z2_fp32 = F.normalize(z2.float(), dim=1)
    batch_size = z1_fp32.size(0)

    z = torch.cat([z1_fp32, z2_fp32], dim=0)  # (2B, 128)
    sim = torch.matmul(z, z.T) / temperature  # (2B, 2B)
    sim.fill_diagonal_(-1e9)

    labels = torch.cat(
        [
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device),
        ],
        dim=0,
    )
    return F.cross_entropy(sim, labels)


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    base_lr: float,
    eta_min: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """10-epoch linear warmup followed by CosineAnnealing down to eta_min."""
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
def extract_backbone_features(
    backbone: nn.Module,
    dataset: TensorDataset,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract raw 512-D features in eval mode."""
    backbone.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    feats = []
    labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            h = backbone(x)
        feats.append(h.float().cpu())
        labels.append(y)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def evaluate_cosine_knn(
    bank_feats: torch.Tensor,
    bank_labels: torch.Tensor,
    query_feats: torch.Tensor,
    query_labels: torch.Tensor,
    num_classes: int = 10,
    k: int = 20,
    tau_knn: float = 0.1,
) -> Dict[str, float]:
    """Evaluate cosine-weighted k-NN (memory bank: Train, query: Val or Test)."""
    bank_norm = F.normalize(bank_feats, dim=1)
    query_norm = F.normalize(query_feats, dim=1)

    sim = torch.matmul(query_norm, bank_norm.T)  # (Q, N_bank)
    topk_sim, topk_idx = sim.topk(k=k, dim=1)
    weights = torch.exp(topk_sim / tau_knn)  # (Q, k)

    neighbor_labels = bank_labels[topk_idx]  # (Q, k)
    one_hot = F.one_hot(neighbor_labels, num_classes=num_classes).float()  # (Q, k, C)
    class_scores = (one_hot * weights.unsqueeze(-1)).sum(dim=1)  # (Q, C)
    preds = class_scores.argmax(dim=1).numpy()
    y_true = query_labels.numpy()

    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    return {"knn_acc": acc, "knn_macro_f1": macro_f1}


def compute_collapse_std(feats: torch.Tensor) -> float:
    """Compute average per-dimension std of L2-normalized features (~1/sqrt(512)=0.0442 healthy)."""
    z = F.normalize(feats, dim=1)
    return float(z.std(dim=0).mean().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SimCLR EuroSAT pretraining")
    parser.add_argument(
        "--variant",
        type=str,
        required=True,
        choices=["simclr_standard", "simclr_domain"],
    )
    parser.add_argument("--splits_path", type=str, default="./splits/eurosat_splits.json")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--output_root", type=str, default="./runs")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument("--knn_k", type=int, default=20)
    parser.add_argument("--knn_tau", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    with Path(args.splits_path).open("r", encoding="utf-8") as f:
        splits = json.load(f)

    train_mean = splits["train_channel_mean"]
    train_std = splits["train_channel_std"]
    train_indices = splits["train_indices"]
    val_indices = splits["val_indices"]
    test_indices = splits["test_indices"]

    t0 = time.time()
    images_uint8, targets, classes = preload_eurosat_uint8(args.data_root)
    train_eval_ds = build_eval_tensor_dataset(
        images_uint8, targets, train_indices, args.img_size, train_mean, train_std
    )
    val_eval_ds = build_eval_tensor_dataset(
        images_uint8, targets, val_indices, args.img_size, train_mean, train_std
    )
    test_eval_ds = build_eval_tensor_dataset(
        images_uint8, targets, test_indices, args.img_size, train_mean, train_std
    )
    print(f"Preloaded 27,000 RGB images + eval tensors in {time.time() - t0:.2f}s")

    train_imgs_gpu = (
        torch.from_numpy(images_uint8[np.asarray(train_indices, dtype=np.int64)])
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(device)
    )
    gpu_aug = GPUSimCLRAugmentor(
        args.variant,
        img_size=args.img_size,
        src_size=64,
        mean=train_mean,
        std=train_std,
    ).to(device)

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    n_train = train_imgs_gpu.size(0)
    steps_per_epoch = n_train // args.batch_size

    model = SimCLRModel().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = make_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        base_lr=args.lr,
        eta_min=args.eta_min,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir = Path(args.output_root) / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[Start SimCLR] variant={args.variant} | n_train={n_train} | "
        f"bs={args.batch_size} (steps/ep={steps_per_epoch}, negs={2*(args.batch_size-1)}) | "
        f"epochs={args.epochs} | tau={args.temperature} | seed={args.seed}"
    )

    history: List[Dict] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        steps = 0
        current_lr = optimizer.param_groups[0]["lr"]

        perm = torch.randperm(n_train, device=device, generator=gen)
        for step in range(steps_per_epoch):
            batch_idx = perm[step * args.batch_size : (step + 1) * args.batch_size]
            batch_01 = train_imgs_gpu[batch_idx].float().div_(255.0)
            view1 = gpu_aug(batch_01)
            view2 = gpu_aug(batch_01)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _, z1 = model(view1)
                _, z2 = model(view2)
            with torch.amp.autocast("cuda", enabled=False):
                loss = nt_xent_loss_fp32(z1, z2, temperature=args.temperature)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = loss_sum / max(steps, 1)
        ep_sec = time.time() - ep_t0

        record: Dict = {
            "epoch": epoch,
            "lr": round(float(current_lr), 8),
            "nt_xent_loss": round(avg_loss, 6),
            "epoch_seconds": round(ep_sec, 2),
        }

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            tr_feats, tr_labels = extract_backbone_features(model.backbone, train_eval_ds, device)
            va_feats, va_labels = extract_backbone_features(model.backbone, val_eval_ds, device)
            knn_res = evaluate_cosine_knn(
                tr_feats,
                tr_labels,
                va_feats,
                va_labels,
                num_classes=len(classes),
                k=args.knn_k,
                tau_knn=args.knn_tau,
            )
            collapse_std = compute_collapse_std(tr_feats)
            record["val_knn_acc"] = round(knn_res["knn_acc"], 6)
            record["val_knn_macro_f1"] = round(knn_res["knn_macro_f1"], 6)
            record["feature_std"] = round(collapse_std, 6)
            print(
                f"  Epoch {epoch:>3}/{args.epochs} ({ep_sec:.1f}s) | lr={current_lr:.2e} | "
                f"nt_xent={avg_loss:.4f} | val_kNN_acc={knn_res['knn_acc']*100:.2f}% "
                f"val_kNN_F1={knn_res['knn_macro_f1']*100:.2f}% | feat_std={collapse_std:.4f}"
            )
        elif epoch % 10 == 0:
            print(
                f"  Epoch {epoch:>3}/{args.epochs} ({ep_sec:.1f}s) | lr={current_lr:.2e} | "
                f"nt_xent={avg_loss:.4f}"
            )

        history.append(record)

    total_time = time.time() - start_time

    # Save final Epoch checkpoint (strict SSL protocol: no Val-based checkpoint selection)
    ckpt_name = f"{args.variant}_ep{args.epochs}.pt"
    ckpt_path = out_dir / ckpt_name
    torch.save(
        {
            "backbone_state_dict": model.backbone.state_dict(),
            "projector_state_dict": model.projector.state_dict(),
            "epoch": args.epochs,
            "variant": args.variant,
            "img_size": args.img_size,
            "train_mean": train_mean,
            "train_std": train_std,
            "seed": args.seed,
            "temperature": args.temperature,
        },
        ckpt_path,
    )

    # Post-pretraining frozen Test representation evaluation
    tr_feats, tr_labels = extract_backbone_features(model.backbone, train_eval_ds, device)
    te_feats, te_labels = extract_backbone_features(model.backbone, test_eval_ds, device)

    test_knn = evaluate_cosine_knn(
        tr_feats,
        tr_labels,
        te_feats,
        te_labels,
        num_classes=len(classes),
        k=args.knn_k,
        tau_knn=args.knn_tau,
    )
    collapse_std_test = compute_collapse_std(te_feats)

    te_feats_l2 = F.normalize(te_feats, dim=1).numpy()
    y_test = te_labels.numpy()
    kmeans = KMeans(n_clusters=len(classes), n_init=10, random_state=42)
    cluster_ids = kmeans.fit_predict(te_feats_l2)
    sil = float(silhouette_score(te_feats_l2, cluster_ids))
    ari = float(adjusted_rand_score(y_test, cluster_ids))
    nmi = float(normalized_mutual_info_score(y_test, cluster_ids))

    np.savez_compressed(
        out_dir / "test_embeddings.npz",
        embeddings=te_feats.numpy().astype(np.float32),
        targets=y_test,
        classes=np.asarray(classes),
    )

    summary_payload = {
        "config": vars(args),
        "elapsed_seconds": round(total_time, 2),
        "checkpoint_path": str(ckpt_path.resolve()),
        "final_test_knn_acc": round(test_knn["knn_acc"], 6),
        "final_test_knn_macro_f1": round(test_knn["knn_macro_f1"], 6),
        "final_test_feature_std": round(collapse_std_test, 6),
        "final_test_kmeans": {
            "n_clusters": len(classes),
            "silhouette": round(sil, 4),
            "ari": round(ari, 4),
            "nmi": round(nmi, 4),
        },
        "history": history,
    }
    with (out_dir / "pretrain_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(
        f"\n[Done {args.variant}] Total time: {total_time/60:.2f} min | Saved: {ckpt_path.resolve()}\n"
        f"  Frozen Test k-NN (k={args.knn_k}, tau={args.knn_tau}): "
        f"Acc={test_knn['knn_acc']*100:.2f}% | Macro-F1={test_knn['knn_macro_f1']*100:.2f}%\n"
        f"  Frozen Test K-Means (k=10, L2-norm): Silhouette={sil:.4f} | ARI={ari:.4f} | NMI={nmi:.4f}\n"
        f"  Collapse check (Test L2 std): {collapse_std_test:.4f} (expected ~0.0442)"
    )


if __name__ == "__main__":
    main()
