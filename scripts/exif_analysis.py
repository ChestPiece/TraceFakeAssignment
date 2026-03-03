import argparse
from collections import Counter
from pathlib import Path

import exifread
import pandas as pd
from PIL import Image, ExifTags

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(root: Path):
    if not root.exists():
        return []
    return [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def extract_exif(path: Path):
    tags = {}
    try:
        with open(path, "rb") as f:
            raw = exifread.process_file(f, details=False)
        tags = {k: str(v) for k, v in raw.items()}
    except Exception:
        tags = {}

    if tags:
        return tags

    try:
        with Image.open(path) as img:
            exif = img.getexif()
            for tag_id, value in exif.items():
                tag = ExifTags.TAGS.get(tag_id, str(tag_id))
                tags[tag] = str(value)
    except Exception:
        pass

    return tags


def pick_tag(tags, keys):
    for key in keys:
        if key in tags:
            return tags.get(key)
    return None


def main():
    parser = argparse.ArgumentParser(description="Extract and summarize EXIF data.")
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
        "--output-dir",
        default="outputs",
        help="Where to save EXIF outputs.",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root)
    source_real = Path(args.source_real) if args.source_real else source_root / "real"
    source_fake = Path(args.source_fake) if args.source_fake else source_root / "fake"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    software_real = Counter()
    software_fake = Counter()
    make_real = Counter()

    for label_name, root in [("real", source_real), ("fake", source_fake)]:
        for path in iter_images(root):
            tags = extract_exif(path)
            make = pick_tag(tags, ["Image Make", "Make"])
            model = pick_tag(tags, ["Image Model", "Model"])
            software = pick_tag(tags, ["Image Software", "Software"])
            timestamp = pick_tag(
                tags,
                [
                    "EXIF DateTimeOriginal",
                    "DateTimeOriginal",
                    "Image DateTime",
                    "DateTime",
                ],
            )

            has_exif = any([make, model, software, timestamp])

            records.append(
                {
                    "filename": path.name,
                    "class": label_name,
                    "make": make,
                    "model": model,
                    "software": software,
                    "timestamp": timestamp,
                    "has_exif": has_exif,
                }
            )

            if label_name == "real":
                if software:
                    software_real[software] += 1
                if make:
                    make_real[make] += 1
            else:
                if software:
                    software_fake[software] += 1

    df = pd.DataFrame(records)
    report_path = output_dir / "exif_report.csv"
    df.to_csv(report_path, index=False)

    total_real = (df["class"] == "real").sum()
    total_fake = (df["class"] == "fake").sum()
    missing_real = ((df["class"] == "real") & (~df["has_exif"]).astype(bool)).sum()
    missing_fake = ((df["class"] == "fake") & (~df["has_exif"]).astype(bool)).sum()

    summary_path = output_dir / "exif_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("EXIF Summary\n")
        f.write("============\n")
        f.write(f"Total real images: {total_real}\n")
        f.write(f"Total fake images: {total_fake}\n")
        f.write(f"Real images missing EXIF: {missing_real}\n")
        f.write(f"Fake images missing EXIF: {missing_fake}\n\n")

        if software_fake:
            top_fake = ", ".join([f"{k} ({v})" for k, v in software_fake.most_common(3)])
            f.write("Top fake-image software tags:\n")
            f.write(f"- {top_fake}\n\n")

        if software_real:
            top_real = ", ".join([f"{k} ({v})" for k, v in software_real.most_common(3)])
            f.write("Top real-image software tags:\n")
            f.write(f"- {top_real}\n\n")

        if make_real:
            top_make = ", ".join([f"{k} ({v})" for k, v in make_real.most_common(3)])
            f.write("Top real-image camera makes:\n")
            f.write(f"- {top_make}\n")

    print(f"Saved EXIF report to {report_path}")
    print(f"Saved EXIF summary to {summary_path}")


if __name__ == "__main__":
    main()
