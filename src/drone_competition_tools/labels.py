"""Conversion from the competition's pixel boxes to normalized YOLO labels."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import TypeAlias

CompetitionBox: TypeAlias = tuple[int, float, float, float, float]
YoloBox: TypeAlias = tuple[int, float, float, float, float]


def parse_competition_box(line: str) -> CompetitionBox:
    """Parse ``class,left,top,width,height`` from one competition label row."""
    row = next(csv.reader([line], skipinitialspace=True))
    if len(row) != 5:
        raise ValueError(f"expected 5 columns, received {len(row)}")
    try:
        class_id = int(row[0].strip())
        values = tuple(float(value.strip()) for value in row[1:])
    except ValueError as exc:
        raise ValueError("class must be an integer and coordinates must be numeric") from exc
    if class_id < 0 or not all(math.isfinite(value) for value in values):
        raise ValueError("class and coordinates must be finite non-negative values")
    return (class_id, *values)


def normalize_box(
    box: CompetitionBox,
    image_width: int,
    image_height: int,
) -> YoloBox:
    """Validate and normalize a top-left pixel box to YOLO center coordinates."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")

    class_id, left, top, width, height = box
    if left < 0 or top < 0 or width <= 0 or height <= 0:
        raise ValueError("box must have a non-negative origin and positive area")
    if left + width > image_width or top + height > image_height:
        raise ValueError("box extends outside image bounds")

    return (
        class_id,
        (left + width / 2) / image_width,
        (top + height / 2) / image_height,
        width / image_width,
        height / image_height,
    )


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(value)


def convert_label_file(
    source: str | Path,
    destination: str | Path,
    width: int,
    height: int,
) -> int:
    """Convert one competition label file and return the number of boxes written."""
    source_path = Path(source)
    destination_path = Path(destination)
    if destination_path.exists() and destination_path.samefile(source_path):
        raise ValueError(f"Output would overwrite source label: {source_path}")
    converted: list[YoloBox] = []

    for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            converted.append(normalize_box(parse_competition_box(line), width, height))
        except ValueError as exc:
            raise ValueError(f"{source_path}:{line_number}: {exc}") from exc

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    output = "".join(
        f"{class_id} {_format_number(x)} {_format_number(y)} "
        f"{_format_number(box_width)} {_format_number(box_height)}\n"
        for class_id, x, y, box_width, box_height in converted
    )
    destination_path.write_text(output, encoding="utf-8", newline="\n")
    return len(converted)
