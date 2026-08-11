"""Convert competition CSV-style labels to normalized YOLO text files."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from drone_competition_tools.labels import convert_label_file

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    images = sorted(
        path for path in args.images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"No supported images found in {args.images_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_boxes = 0
    for image_path in images:
        label_path = args.labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise SystemExit(f"Missing label for {image_path.name}: {label_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        total_boxes += convert_label_file(
            label_path,
            args.output_dir / f"{image_path.stem}.txt",
            width,
            height,
        )

    print(f"Converted {len(images)} images and {total_boxes} boxes into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
