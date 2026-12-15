from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from drone_competition_tools.labels import convert_label_file
from drone_competition_tools.xml_export import (
    build_voc_annotation,
    read_yolo_label_file,
    yolo_box_to_voc,
)


def test_yolo_box_converts_to_bounded_voc_coordinates() -> None:
    assert yolo_box_to_voc((0, 0.5, 0.5, 0.2, 0.4), width=100, height=200) == (
        0,
        40,
        60,
        60,
        140,
    )
    assert yolo_box_to_voc((0, 0.95, 0.95, 0.2, 0.2), width=100, height=100) == (
        0,
        85,
        85,
        100,
        100,
    )


def test_single_row_yolo_file_is_preserved_as_one_box(tmp_path: Path) -> None:
    label = tmp_path / "one.txt"
    label.write_text("2 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    assert read_yolo_label_file(label) == [(2, 0.5, 0.5, 0.2, 0.4)]


def test_unknown_class_id_fails_clearly() -> None:
    with pytest.raises(ValueError, match="unknown class ID 9"):
        build_voc_annotation(
            image_name="frame.png",
            image_path="/review/frame.png",
            width=100,
            height=100,
            boxes=[(9, 0.5, 0.5, 0.2, 0.2)],
            class_map={0: "car"},
        )


@pytest.mark.parametrize(
    "box",
    [
        (0, 0.5, 0.5, 0.0, 0.2),
        (0, 0.5, 0.5, 0.2, 0.0),
        (0, 2.0, 2.0, 0.1, 0.1),
    ],
)
def test_invalid_or_zero_area_boxes_fail(box: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        yolo_box_to_voc(box, width=100, height=100)


def test_annotation_contains_expected_object() -> None:
    root = build_voc_annotation(
        image_name="frame.png",
        image_path="dataset/frame.png",
        width=100,
        height=200,
        boxes=[(1, 0.5, 0.5, 0.2, 0.4)],
        class_map={1: "person"},
    )
    assert root.findtext("filename") == "frame.png"
    assert root.findtext("object/name") == "person"
    assert root.findtext("object/bndbox/xmin") == "40"
    assert ET.tostring(root, encoding="unicode").startswith("<annotation>")


@pytest.mark.parametrize("width,height", [(100, 200), (1920, 1080), (641, 479)])
def test_integer_edges_survive_label_file_round_trip(
    tmp_path: Path, width: int, height: int
) -> None:
    source = tmp_path / "input.txt"
    output = tmp_path / "labels.txt"
    source.write_text("0,10,20,30,40\n1,7,3,1,1\n", encoding="utf-8")
    convert_label_file(source, output, width, height)
    assert [
        yolo_box_to_voc(box, width=width, height=height)
        for box in read_yolo_label_file(output)
    ] == [(0, 10, 20, 40, 60), (1, 7, 3, 8, 4)]


def test_fractional_edges_still_round_outward() -> None:
    assert yolo_box_to_voc(
        (1, 0.5, 0.5, 0.2000000001, 0.2000000001), width=100, height=100
    ) == (1, 39, 39, 61, 61)
