from pathlib import Path

import pytest

from drone_competition_tools.labels import (
    convert_label_file,
    normalize_box,
    parse_competition_box,
)


def test_normalize_competition_box() -> None:
    box = parse_competition_box("0,10,20,30,40")
    assert normalize_box(box, image_width=100, image_height=200) == (
        0,
        0.25,
        0.20,
        0.30,
        0.20,
    )


def test_parser_accepts_surrounding_whitespace() -> None:
    assert parse_competition_box(" 2, 1.5, 2, 3, 4 \n") == (2, 1.5, 2.0, 3.0, 4.0)


@pytest.mark.parametrize("line", ["", "0,1,2,3", "0,1,2,3,4,5", "car,1,2,3,4"])
def test_parser_rejects_malformed_rows(line: str) -> None:
    with pytest.raises(ValueError):
        parse_competition_box(line)


@pytest.mark.parametrize("width,height", [(0, 100), (-1, 100), (100, 0), (100, -1)])
def test_normalizer_rejects_invalid_image_dimensions(width: int, height: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        normalize_box((0, 1, 1, 2, 2), image_width=width, image_height=height)


@pytest.mark.parametrize(
    "box",
    [
        (0, -1, 0, 2, 2),
        (0, 0, -1, 2, 2),
        (0, 90, 0, 20, 2),
        (0, 0, 90, 2, 20),
        (0, 1, 1, 0, 2),
        (0, 1, 1, 2, 0),
    ],
)
def test_normalizer_rejects_boxes_outside_image_or_with_no_area(box: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        normalize_box(box, image_width=100, image_height=100)


def test_convert_label_file_has_stable_yolo_output(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    destination = tmp_path / "nested" / "converted.txt"
    source.write_text("0,10,20,30,40\n2,0,0,100,200\n", encoding="utf-8")

    count = convert_label_file(source, destination, width=100, height=200)

    assert count == 2
    assert destination.read_text(encoding="utf-8") == (
        "0 0.25 0.2 0.3 0.2\n"
        "2 0.5 0.5 1 1\n"
    )


def test_convert_label_file_cannot_overwrite_the_source(tmp_path: Path) -> None:
    source = tmp_path / "a.txt"
    source.write_bytes(b"0,10,10,20,20\n")
    with pytest.raises(ValueError, match=r"a\.txt"):
        convert_label_file(source, source, width=100, height=100)
    assert source.read_bytes() == b"0,10,10,20,20\n"
