"""EuroSAT dataset folder structure and integrity inspection script."""

from collections import Counter
from pathlib import Path
from PIL import Image
from torchvision.datasets import EuroSAT


def main(data_root: str = "./data") -> None:
    root = Path(data_root)
    dataset = EuroSAT(root=str(root), download=True)

    print("=== Klasor Yapisi ===")
    print(f"Root: {root.resolve()}")
    for item in sorted(root.iterdir()):
        print(f"  {item.name}/" if item.is_dir() else f"  {item.name}")

    eurosat_dir = root / "eurosat"
    if eurosat_dir.exists():
        print(f"\n{eurosat_dir}:")
        for item in sorted(eurosat_dir.iterdir()):
            if item.is_file():
                size_mb = item.stat().st_size / (1024 * 1024)
                print(f"  {item.name} ({size_mb:.2f} MB)")
            else:
                print(f"  {item.name}/")

    data_2750 = eurosat_dir / "2750"
    print(f"\n=== Siniflar ve Ornek Sayilari ({data_2750}) ===")
    counts = Counter(dataset.targets)
    total = 0
    for cls_name, idx in dataset.class_to_idx.items():
        cls_dir = data_2750 / cls_name
        files = sorted(p.name for p in cls_dir.iterdir() if p.is_file())
        count = counts[idx]
        total += count
        print(
            f"  [{idx}] {cls_name:<22} | {count:>5} dosya | ornekler: {', '.join(files[:3])}"
        )

    print(f"\nToplam sinif sayisi: {len(dataset.classes)}")
    print(f"Toplam ornek sayisi: {total}")

    sizes = Counter()
    modes = Counter()
    exts = Counter()
    for path_str, _ in dataset.samples:
        p = Path(path_str)
        exts[p.suffix.lower()] += 1
        with Image.open(p) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1

    print("\n=== Gorsel Ozellikleri (Tum Veri Seti) ===")
    print(f"Uzantilar : {dict(exts)}")
    print(f"Boyutlar  : {dict(sizes)}")
    print(f"Renk modu : {dict(modes)}")


if __name__ == "__main__":
    main()
