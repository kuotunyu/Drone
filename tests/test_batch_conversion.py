import hashlib
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from PIL import Image

import mytxt2xml
import to_yolo


@pytest.fixture(params=["yolo", "xml"])
def conversion(request, tmp_path: Path, monkeypatch):
    xml = request.param == "xml"
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for stem in ("a", "b"):
        Image.new("RGB", (100, 100)).save(images / f"{stem}.png")
        (labels / f"{stem}.txt").write_text(
            "0 0.2 0.2 0.2 0.2\n" if xml else "0,10,10,20,20\n", encoding="utf-8"
        )

    def run(output: Path) -> int:
        args = [
            "convert",
            "--images-dir",
            str(images),
            "--labels-dir",
            str(labels),
            "--output-dir",
            str(output),
        ]
        if xml:
            args.extend(["--class-map", "0=car"])
        monkeypatch.setattr(sys, "argv", args)
        return mytxt2xml.main() if xml else to_yolo.main()

    return run, images, labels, ".xml" if xml else ".txt"


@pytest.mark.parametrize("other", ["b.jpg", "B.jpg"])
def test_ambiguous_stems_reject_the_entire_batch(tmp_path, conversion, other):
    run, images, labels, _ = conversion
    Image.new("RGB", (200, 100)).save(images / other)
    if not (labels / "B.txt").exists():
        (labels / "B.txt").write_bytes((labels / "b.txt").read_bytes())
    output = tmp_path / "new"
    with pytest.raises(SystemExit) as exc:
        run(output)
    assert "b.png" in str(exc.value) and other in str(exc.value)
    assert not output.exists()


def test_missing_last_label_does_not_write_first_output(tmp_path, conversion):
    run, images, _, _ = conversion
    Image.new("RGB", (100, 100)).save(images / "z.png")
    output = tmp_path / "new"
    with pytest.raises(SystemExit, match=r"z\.txt"):
        run(output)
    assert not output.exists()


def snapshot(directory):
    return {path.name: hashlib.sha256(path.read_bytes()).digest() for path in directory.iterdir()}


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "fault", ["invalid_box", "malformed", "encoding", "bad_image", "truncated", "missing_iend"]
)
def test_bad_last_item_keeps_entire_destination_untouched(tmp_path, conversion, fault, existing):
    run, images, labels, ext = conversion
    image, label = images / "b.png", labels / "b.txt"
    if fault == "invalid_box":
        label.write_bytes(b"9 0.5 0.5 0.2 0.2\n" if ext == ".xml" else b"0,95,0,10,10\n")
    elif fault == "malformed":
        label.write_bytes(b"missing fields")
    elif fault == "encoding":
        label.write_bytes(b"\xff\xfe\x00")
    elif fault == "bad_image":
        image.write_bytes(b"bad header")
    elif fault == "missing_iend":
        # Pillow can decode all pixels even if the PNG end chunk is missing.
        image.write_bytes(image.read_bytes()[:-12])
    else:
        # Keep the PNG header intact. Opening the image alone still gives its size.
        image.write_bytes(image.read_bytes()[:50])
        with Image.open(image) as opened:
            assert opened.size == (100, 100)

    output = tmp_path / "out"
    if existing:
        output.mkdir()
        (output / f"a{ext}").write_bytes(b"previous export")
        (output / "keep").write_bytes(b"unrelated file")
    before = snapshot(output) if existing else None
    originals = snapshot(images), snapshot(labels)
    with pytest.raises(SystemExit) as exc:
        run(output)
    assert exc.value.code not in (None, 0)
    assert "b.png" in str(exc.value) or "b.txt" in str(exc.value)
    assert (snapshot(images), snapshot(labels)) == originals
    if existing:
        assert snapshot(output) == before
    else:
        assert not output.exists()


def test_directory_with_image_suffix_is_rejected_before_writing(tmp_path, conversion):
    run, images, _, _ = conversion
    (images / "z.jpg").mkdir()
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match=r"z\.jpg"):
        run(output)
    assert not output.exists()


def test_can_keep_distinct_extensions_in_one_directory(conversion):
    run, images, labels, ext = conversion
    output = images if ext == ".txt" else labels
    before = snapshot(output)
    assert run(output) == 0
    after = snapshot(output)
    assert before.items() <= after.items()
    assert after.keys() - before.keys() == {f"a{ext}", f"b{ext}"}


def test_non_file_output_does_not_replace_earlier_exports(tmp_path, conversion):
    run, _, _, ext = conversion
    output = tmp_path / "out"
    (output / f"b{ext}").mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        run(output)
    assert f"b{ext}" in str(exc.value)
    assert not (output / f"a{ext}").exists()


def test_cannot_convert_original_labels_in_place(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100)).save(tmp_path / "a.png")
    original = tmp_path / "a.txt"
    original.write_bytes(b"0,10,10,20,20\n")
    args = ["to_yolo", "--images-dir", str(tmp_path), "--labels-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*args, "--output-dir", str(tmp_path / "here" / "..")])
    (tmp_path / "here").mkdir()
    with pytest.raises(SystemExit, match=r"a\.txt"):
        to_yolo.main()
    assert original.read_bytes() == b"0,10,10,20,20\n"


@pytest.mark.parametrize("linked_to", ["label", "image", "other_output"])
def test_hardlink_aliases_leave_all_files_unchanged(tmp_path, conversion, linked_to):
    run, images, labels, ext = conversion
    output = tmp_path / "out"
    output.mkdir()
    first = output / f"a{ext}"
    first.write_bytes(b"previous export")
    targets = {"image": images / "a.png", "label": labels / "a.txt", "other_output": first}
    target = targets[linked_to]
    (output / f"b{ext}").hardlink_to(target)
    before = target.read_bytes()
    with pytest.raises(SystemExit) as exc:
        run(output)
    assert f"b{ext}" in str(exc.value)
    assert target.read_bytes() == before
    assert first.read_bytes() == b"previous export"


def test_dangling_output_link_does_not_create_an_unintended_file(tmp_path, conversion):
    run, _, labels, ext = conversion
    output = tmp_path / "out"
    output.mkdir()
    target = labels / "unexpected.txt"
    try:
        (output / f"b{ext}").symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows requires symbolic link privileges")
        raise
    with pytest.raises(SystemExit) as exc:
        run(output)
    assert f"b{ext}" in str(exc.value)
    assert not target.exists()
    assert not (output / f"a{ext}").exists()


def test_distinct_images_can_refresh_existing_outputs(tmp_path, conversion):
    run, _, _, ext = conversion
    output = tmp_path / "out"
    output.mkdir()
    (output / f"a{ext}").write_text("old", encoding="utf-8")
    assert run(output) == 0
    assert sorted(p.name for p in output.iterdir()) == [f"a{ext}", f"b{ext}"]
    for stem in ("a", "b"):
        path = output / f"{stem}{ext}"
        if ext == ".xml":
            assert ET.parse(path).findtext("filename") == f"{stem}.png"
        else:
            assert path.read_text(encoding="utf-8") == "0 0.2 0.2 0.2 0.2\n"
