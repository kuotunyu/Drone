import json
from pathlib import Path

import pytest

from scripts.check_repository import check_repository


def write_notebook(
    path: Path, *, output: bool = False, executed: bool = False, source: str = ""
) -> None:
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1 if executed else None,
                "metadata": {},
                "outputs": (
                    [{"output_type": "stream", "name": "stdout", "text": ["x"]}]
                    if output
                    else []
                ),
                "source": [source],
            }
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    path.write_text(json.dumps(notebook), encoding="utf-8")


@pytest.mark.parametrize(
    ("kwargs", "rule"),
    [
        ({"output": True}, "notebook-output"),
        ({"executed": True}, "notebook-execution"),
    ],
)
def test_notebook_execution_residue_is_detected(
    tmp_path: Path, kwargs: dict[str, bool], rule: str
) -> None:
    write_notebook(tmp_path / "case.ipynb", **kwargs)
    assert any(rule in finding for finding in check_repository(tmp_path))


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ("AKIA" + "ABCDEFGHIJKLMNOP", "credential-pattern"),
        ("-----BEGIN " + "PRIVATE KEY-----", "credential-pattern"),
        ("ghp_" + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ", "credential-pattern"),
        ("hf_" + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ", "credential-pattern"),
        ("1gZnGVjlb1S9M2L8K6kk" + "S4SbXxTcMhE1I", "external-asset-id"),
        ("/gdrive/MyDrive/Alex" + "_Lin/private.zip", "personal-path"),
    ],
)
def test_sensitive_source_patterns_are_detected(tmp_path: Path, source: str, rule: str) -> None:
    write_notebook(tmp_path / "case.ipynb", source=source)
    findings = check_repository(tmp_path)
    assert any(rule in finding for finding in findings)
    assert all(source not in finding for finding in findings)


@pytest.mark.parametrize("name", ["best.pt", "dataset.zip", "run.tgz", "model.onnx"])
def test_tracked_artifact_extensions_are_rejected(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"placeholder")
    assert any("tracked-artifact" in finding for finding in check_repository(tmp_path))


def test_clean_repository_has_no_findings(tmp_path: Path) -> None:
    write_notebook(tmp_path / "clean.ipynb", source="print('reviewable')")
    (tmp_path / "tool.py").write_text("VALUE = 1\n", encoding="utf-8")
    assert check_repository(tmp_path) == []
