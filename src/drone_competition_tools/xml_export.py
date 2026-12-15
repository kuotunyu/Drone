"""Pascal VOC export for normalized YOLO labels."""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

YoloBox = tuple[int, float, float, float, float]
VocBox = tuple[int, int, int, int, int]


def read_yolo_label_file(path: str | Path) -> list[YoloBox]:
    """Read a YOLO label file without NumPy's single-row shape ambiguity."""
    source = Path(path)
    boxes: list[YoloBox] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{source}:{line_number}: expected 5 columns")
        try:
            class_id = int(parts[0])
            values = tuple(float(value) for value in parts[1:])
        except ValueError as exc:
            raise ValueError(f"{source}:{line_number}: invalid numeric value") from exc
        if class_id < 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"{source}:{line_number}: values must be finite and non-negative")
        boxes.append((class_id, *values))
    return boxes


def yolo_box_to_voc(box: YoloBox, width: int, height: int) -> VocBox:
    """Convert a normalized YOLO box to clamped integer VOC coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    class_id, center_x, center_y, box_width, box_height = box
    if (
        class_id < 0
        or not all(math.isfinite(value) for value in box[1:])
        or box_width <= 0
        or box_height <= 0
    ):
        raise ValueError("box values must be finite with positive width and height")

    def pixel_span(center: float, extent: float, size: int) -> tuple[int, int]:
        # Normalization and scaling can move integer edges by a few floating-point
        # steps. Snap only within that error budget, then round fractions outward.
        lo = (center - extent / 2) * size
        hi = (center + extent / 2) * size
        tolerance = 2 * math.ulp(float(size))
        left = round(lo) if abs(lo - round(lo)) <= tolerance else math.floor(lo)
        right = round(hi) if abs(hi - round(hi)) <= tolerance else math.ceil(hi)
        if left == right and lo < hi:
            left, right = math.floor(lo), math.ceil(hi)
        return max(0, left), min(size, right)

    xmin, xmax = pixel_span(center_x, box_width, width)
    ymin, ymax = pixel_span(center_y, box_height, height)
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("box has zero area after clamping to image bounds")
    return class_id, xmin, ymin, xmax, ymax


def _text(parent: ET.Element, name: str, value: object) -> ET.Element:
    child = ET.SubElement(parent, name)
    child.text = str(value)
    return child


def build_voc_annotation(
    *,
    image_name: str,
    image_path: str,
    width: int,
    height: int,
    boxes: list[YoloBox],
    class_map: dict[int, str],
) -> ET.Element:
    """Build one Pascal VOC annotation tree."""
    root = ET.Element("annotation")
    _text(root, "folder", Path(image_path).parent.name)
    _text(root, "filename", image_name)
    _text(root, "path", image_path)
    source = ET.SubElement(root, "source")
    _text(source, "database", "None")
    size = ET.SubElement(root, "size")
    _text(size, "width", width)
    _text(size, "height", height)
    _text(size, "depth", 3)
    _text(root, "segmented", 0)

    for box in boxes:
        class_id, xmin, ymin, xmax, ymax = yolo_box_to_voc(box, width, height)
        if class_id not in class_map:
            raise ValueError(f"unknown class ID {class_id}")
        object_element = ET.SubElement(root, "object")
        _text(object_element, "name", class_map[class_id])
        _text(object_element, "pose", "Unspecified")
        _text(object_element, "truncated", 0)
        _text(object_element, "difficult", 0)
        bounds = ET.SubElement(object_element, "bndbox")
        _text(bounds, "xmin", xmin)
        _text(bounds, "ymin", ymin)
        _text(bounds, "xmax", xmax)
        _text(bounds, "ymax", ymax)
    return root


def write_voc_annotation(root: ET.Element, destination: str | Path) -> None:
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(destination_path, encoding="utf-8", xml_declaration=True)
