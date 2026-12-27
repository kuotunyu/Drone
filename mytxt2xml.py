"""Export normalized YOLO labels as Pascal VOC XML annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from drone_competition_tools.batch import convert_batch, plan_batch
from drone_competition_tools.xml_export import (
    build_voc_annotation,
    read_yolo_label_file,
    write_voc_annotation,
)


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

    jobs = plan_batch(args.images_dir, args.labels_dir, args.output_dir, ".xml")

    def write_xml(image: Path, label: Path, target: Path, width: int, height: int) -> int:
        boxes = read_yolo_label_file(label)
        annotation = build_voc_annotation(
            image_name=image.name,
            image_path=str(image),
            width=width,
            height=height,
            boxes=boxes,
            class_map=class_map,
        )
        write_voc_annotation(annotation, target)
        return len(boxes)

    convert_batch(jobs, write_xml)
    print(f"Exported {len(jobs)} annotations into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
