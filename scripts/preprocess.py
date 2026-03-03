import argparse
import random
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(root: Path):
    if not root.exists():
        return []
    return [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def sample_paths(paths, max_count: int, seed: int):
    if max_count is None or max_count <= 0 or len(paths) <= max_count:
        return paths
    rng = random.Random(seed)
    return rng.sample(paths, max_count)


def safe_output_name(path: Path, source_root: Path) -> str:
    try:
        rel = path.relative_to(source_root).as_posix()
    except ValueError:
        rel = path.name
    safe = rel.replace("/", "_").replace("\\", "_")
    return f"{Path(safe).stem}.jpg"


def process_class(
    source_dir: Path,
    output_dir: Path,
    size: tuple,
    max_count: int,
    seed: int,
):
    paths = iter_images(source_dir)
    paths = sample_paths(paths, max_count, seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    for path in paths:
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                img = img.resize(size, Image.LANCZOS)

                out_name = safe_output_name(path, source_dir)
                out_path = output_dir / out_name
                i = 1
                while out_path.exists():
                    out_path = output_dir / f"{Path(out_name).stem}_{i}.jpg"
                    i += 1

                img.save(out_path, "JPEG", quality=95)
                processed += 1
        except Exception as exc:
            print(f"Skip {path} ({exc})")

    return processed, len(paths)


def main():
    parser = argparse.ArgumentParser(description="Resize and convert images.")
    parser.add_argument(
        "--source-root",
        default="dataset",
        help="Root with real/ and fake/ subfolders.",
    )
    parser.add_argument(
        "--source-real",
        default=None,
        help="Optional override for real images folder.",
    )
    parser.add_argument(
        "--source-fake",
        default=None,
        help="Optional override for fake images folder.",
    )
    parser.add_argument(
        "--output-root",
        default="dataset_processed",
        help="Output root with real/ and fake/ subfolders.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Resize dimension (size x size).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Max images per class (0 means no limit).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_root = Path(args.source_root)
    source_real = Path(args.source_real) if args.source_real else source_root / "real"
    source_fake = Path(args.source_fake) if args.source_fake else source_root / "fake"

    output_root = Path(args.output_root)
    output_real = output_root / "real"
    output_fake = output_root / "fake"

    size = (args.size, args.size)

    real_done, real_total = process_class(
        source_real, output_real, size, args.max_per_class, args.seed
    )
    fake_done, fake_total = process_class(
        source_fake, output_fake, size, args.max_per_class, args.seed
    )

    print("Preprocessing complete")
    print(f"Real: {real_done}/{real_total} processed")
    print(f"Fake: {fake_done}/{fake_total} processed")


if __name__ == "__main__":
    main()
