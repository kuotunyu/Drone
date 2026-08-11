"""Deterministic IoU-distance k-means for object-detection anchors."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _validate_boxes(boxes: FloatArray) -> FloatArray:
    normalized = np.asarray(boxes, dtype=np.float64)
    if normalized.ndim != 2 or normalized.shape[1:] != (2,) or len(normalized) == 0:
        raise ValueError("boxes must be a non-empty N x 2 array")
    if not np.isfinite(normalized).all() or (normalized <= 0).any():
        raise ValueError("box widths and heights must be finite and positive")
    return normalized


def box_iou(box: FloatArray, clusters: FloatArray) -> FloatArray:
    """Calculate width/height IoU between one box and every cluster."""
    intersection = np.minimum(clusters[:, 0], box[0]) * np.minimum(clusters[:, 1], box[1])
    union = box[0] * box[1] + clusters[:, 0] * clusters[:, 1] - intersection
    return intersection / union


def average_iou(boxes: FloatArray, clusters: FloatArray) -> float:
    """Return mean best-cluster IoU."""
    boxes = _validate_boxes(boxes)
    clusters = _validate_boxes(clusters)
    return float(np.mean([np.max(box_iou(box, clusters)) for box in boxes]))


def kmeans_anchors(
    boxes: FloatArray,
    k: int,
    seed: int,
    max_iterations: int = 1000,
) -> tuple[FloatArray, IntArray]:
    """Cluster normalized widths/heights using deterministic median updates."""
    boxes = _validate_boxes(boxes)
    if k <= 0:
        raise ValueError("k must be positive")
    if k > len(boxes):
        raise ValueError("k cannot exceed the number of boxes")
    if max_iterations <= 0:
        raise RuntimeError("anchor k-means did not converge within max_iterations")

    rng = np.random.default_rng(seed)
    clusters = boxes[rng.choice(len(boxes), k, replace=False)].copy()
    previous_labels: IntArray | None = None

    for _ in range(max_iterations):
        distances = np.vstack([1.0 - box_iou(box, clusters) for box in boxes])
        labels = np.argmin(distances, axis=1).astype(np.int64)

        empty_clusters = [cluster_id for cluster_id in range(k) if not np.any(labels == cluster_id)]
        if empty_clusters:
            assigned_distance = distances[np.arange(len(boxes)), labels]
            candidates = np.lexsort((np.arange(len(boxes)), -assigned_distance))
            claimed: set[int] = set()
            for cluster_id in empty_clusters:
                candidate = next(index for index in candidates if int(index) not in claimed)
                claimed.add(int(candidate))
                clusters[cluster_id] = boxes[candidate]
                labels[candidate] = cluster_id

        updated = clusters.copy()
        for cluster_id in range(k):
            members = boxes[labels == cluster_id]
            if len(members):
                updated[cluster_id] = np.median(members, axis=0)

        if previous_labels is not None and np.array_equal(labels, previous_labels):
            clusters = updated
            order = np.argsort(clusters[:, 0] * clusters[:, 1], kind="stable")
            inverse = np.empty_like(order)
            inverse[order] = np.arange(k)
            return clusters[order], inverse[labels]

        clusters = updated
        previous_labels = labels.copy()

    raise RuntimeError("anchor k-means did not converge within max_iterations")


def load_voc_boxes(path: str | Path) -> FloatArray:
    """Load normalized width/height pairs from Pascal VOC XML files."""
    boxes: list[tuple[float, float]] = []
    for xml_path in sorted(Path(path).glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        width = int(root.findtext("./size/width", "0"))
        height = int(root.findtext("./size/height", "0"))
        if width <= 0 or height <= 0:
            raise ValueError(f"{xml_path}: invalid image dimensions")
        for object_element in root.findall("object"):
            bounds = object_element.find("bndbox")
            if bounds is None:
                raise ValueError(f"{xml_path}: object is missing bndbox")
            xmin = float(bounds.findtext("xmin", "nan"))
            ymin = float(bounds.findtext("ymin", "nan"))
            xmax = float(bounds.findtext("xmax", "nan"))
            ymax = float(bounds.findtext("ymax", "nan"))
            boxes.append(((xmax - xmin) / width, (ymax - ymin) / height))
    return _validate_boxes(np.asarray(boxes, dtype=np.float64))
