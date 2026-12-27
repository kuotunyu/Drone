"""Validate and stage one batch of image annotations before updating outputs."""

from collections.abc import Callable
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
Job = tuple[Path, Path, Path]


def _file_id(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def plan_batch(images_dir: Path, labels_dir: Path, output_dir: Path, suffix: str) -> list[Job]:
    """Return image/label/output triples only after the whole path mapping is safe."""
    output_dir = output_dir.resolve()
    stems: dict[str, Path] = {}
    jobs = []
    for image in sorted(images_dir.iterdir()):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if not image.is_file():
            raise SystemExit(f"Not an image file: {image}")
        # Require an unambiguous stem even when preparing a Windows dataset on Linux.
        key = image.stem.casefold()
        if key in stems:
            raise SystemExit(f"Ambiguous image names: {stems[key].name} and {image.name}")
        stems[key] = image
        label = labels_dir / f"{image.stem}.txt"
        output = output_dir / f"{image.stem}{suffix}"
        jobs.append((image, label, output))

    if not jobs:
        raise SystemExit(f"No supported images found in {images_dir}")

    # An existing output can also be a hard link to a later input or another output.
    occupied: dict[tuple[int, int], Path] = {}
    for image, label, _ in jobs:
        if not label.is_file():
            raise SystemExit(f"Missing label for {image.name}: {label}")
        for source in (image, label):
            occupied[_file_id(source)] = source

    for _, _, output in jobs:
        if output.is_symlink():
            raise SystemExit(f"Refusing to write through a symbolic link: {output}")
        if not output.exists():
            continue
        if not output.is_file():
            raise SystemExit(f"Not an output file: {output}")
        identity = _file_id(output)
        if identity in occupied:
            raise SystemExit(f"Output {output} conflicts with {occupied[identity]}")
        occupied[identity] = output
    return jobs


def convert_batch(jobs: list[Job], convert: Callable[[Path, Path, Path, int, int], int]) -> int:
    """Stage each annotation on disk, keeping just one image in memory at a time."""
    total_boxes = 0
    with TemporaryDirectory(prefix="drone-labels-") as temporary:
        stage = Path(temporary)
        for index, (image, label, _) in enumerate(jobs):
            try:
                # Size is available from the header even when pixel data is truncated.
                with Image.open(image) as frame:
                    frame.load()
                    width, height = frame.size
                # PNG decoding alone can succeed without the required end chunk.
                if frame.format == "PNG":
                    with Image.open(image) as png:
                        png.verify()
                total_boxes += convert(image, label, stage / str(index), width, height)
            except (
                OSError,
                ValueError,
                OverflowError,
                SyntaxError,
                Image.DecompressionBombError,
            ) as e:
                raise SystemExit(f"Cannot convert {image.name} with {label.name}: {e}") from e

        for index, (_, _, output) in enumerate(jobs):
            output.parent.mkdir(parents=True, exist_ok=True)
            copyfile(stage / str(index), output)
    return total_boxes
