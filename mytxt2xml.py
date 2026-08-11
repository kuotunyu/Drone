"""Export normalized YOLO labels as Pascal VOC XML annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from drone_competition_tools.xml_export import (
    build_voc_annotation,
    read_yolo_label_file,
    write_voc_annotation,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_class_map(values: list[str]) -> dict[int, str]:
    class_map: dict[int, str] = {}
    for value in values:
        try:
            raw_id, name = value.split("=", 1)
            class_id = int(raw_id)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("class map entries must use ID=NAME") from exc
        if class_id < 0 or not name.strip():
            raise argparse.ArgumentTypeError("class IDs must be non-negative and names non-empty")
        class_map[class_id] = name.strip()
    return class_map


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--class-map", action="append", required=True, metavar="ID=NAME")
    args = parser.parse_args()
    class_map = parse_class_map(args.class_map)

    images = sorted(
        path for path in args.images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"No supported images found in {args.images_dir}")

    for image_path in images:
        label_path = args.labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise SystemExit(f"Missing label for {image_path.name}: {label_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        annotation = build_voc_annotation(
            image_name=image_path.name,
            image_path=str(image_path),
            width=width,
            height=height,
            boxes=read_yolo_label_file(label_path),
            class_map=class_map,
        )
        write_voc_annotation(annotation, args.output_dir / f"{image_path.stem}.xml")

    print(f"Exported {len(images)} annotations into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
