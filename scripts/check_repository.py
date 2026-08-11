"""Enforce privacy-safe, reviewable public-repository contracts."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

EXTERNAL_ASSET_DIGESTS = {
    "30b3f53c985291b71b0cfb67707c9e45f7a15e2749f0b22459c835f120c81e19",
    "7721dbb19be9de11c05dccc5e0d678d3cbb2c3328d8c8cd0343b5067f46583b7",
    "d1d54d00d5c506c18e96b54f827b8e3c36c3f941a3a995b09336aac8f8feaf83",
    "5f282b666ddbb1d6f0c8f6f0da085307c3697c24804e09ac262e708f98f84c0f",
    "a396b1e98905431bc526e69cecde7456bd29ffacd18613e7d9baffb76e909c39",
    "fc77f2c3d82b02db33e942f4ae9778790edc679d48404f3baabe7d06e469d169",
    "1ce93279998f9efe7a1c672b50fc98ae71cfe5e491d08726276e8e7a10c3647b",
    "8b214293d127600f8abb824e344febe187481ed2b57662b11db0c420ecf1150b",
    "4b6fd5ec1b72aa0ae5dc258344401368bf9e12249d6ce2c231b0cff7ade95a50",
}
ASSET_TOKEN_PATTERN = re.compile(rb"[A-Za-z0-9_-]{30,}")

CREDENTIAL_PATTERNS = (
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"ASIA[0-9A-Z]{16}"),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"gh[pousr]_[A-Za-z0-9]{36,255}"),
    re.compile(rb"hf_[A-Za-z0-9]{20,}"),
    re.compile(rb"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(rb"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(rb"https://discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]+"),
)

ARTIFACT_SUFFIXES = (".pt", ".pth", ".onnx", ".zip", ".tgz", ".tar.gz")
SKIPPED_DIRECTORIES = {".git", ".pytest_cache", ".ruff_cache", ".venv", "__pycache__"}


def _public_files(root: Path) -> list[Path]:
    try:
        tracked = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z"], stderr=subprocess.DEVNULL
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and not any(part in SKIPPED_DIRECTORIES for part in path.parts)
        )
    return [
        root / item.decode("utf-8", errors="surrogateescape")
        for item in tracked.split(b"\0")
        if item
    ]


def check_repository(root: Path) -> list[str]:
    """Return path-and-rule findings without reproducing sensitive values."""
    root = root.resolve()
    findings: list[str] = []
    for path in _public_files(root):
        relative = path.relative_to(root).as_posix()
        if relative.lower().endswith(ARTIFACT_SUFFIXES):
            findings.append(f"{relative}:tracked-artifact")
        if not path.is_file():
            continue

        data = path.read_bytes()
        if any(
            hashlib.sha256(match.group()).hexdigest() in EXTERNAL_ASSET_DIGESTS
            for match in ASSET_TOKEN_PATTERN.finditer(data)
        ):
            findings.append(f"{relative}:external-asset-id")
        if b"Alex" + b"_Lin" in data:
            findings.append(f"{relative}:personal-path")
        if any(pattern.search(data) for pattern in CREDENTIAL_PATTERNS):
            findings.append(f"{relative}:credential-pattern")

        if path.suffix.lower() != ".ipynb":
            continue
        try:
            notebook = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            findings.append(f"{relative}:invalid-notebook")
            continue
        for index, cell in enumerate(notebook.get("cells", [])):
            if not isinstance(cell, dict) or cell.get("cell_type") != "code":
                continue
            if cell.get("outputs"):
                findings.append(f"{relative}:notebook-output:cell-{index}")
            if cell.get("execution_count") is not None:
                findings.append(f"{relative}:notebook-execution:cell-{index}")
    return findings


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    findings = check_repository(root)
    if findings:
        print("Repository contract violations:", file=sys.stderr)
        for finding in findings:
            print(f"- {finding}", file=sys.stderr)
        return 1
    print("Repository contract passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
