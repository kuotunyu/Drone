"""Convert competition CSV-style labels to normalized YOLO text files."""

from __future__ import annotations

import argparse
from pathlib import Path

from drone_competition_tools.batch import convert_batch, plan_batch
from drone_competition_tools.labels import convert_label_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _write_yolo(_image: Path, label: Path, target: Path, width: int, height: int) -> int:
    return convert_label_file(label, target, width, height)


def main() -> int:
    args = build_parser().parse_args()
    jobs = plan_batch(args.images_dir, args.labels_dir, args.output_dir, ".txt")
    total_boxes = convert_batch(jobs, _write_yolo)

    print(f"Converted {len(jobs)} images and {total_boxes} boxes into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
