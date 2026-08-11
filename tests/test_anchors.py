import numpy as np
import pytest

from drone_competition_tools.anchors import average_iou, box_iou, kmeans_anchors


def test_box_iou_and_average_iou() -> None:
    clusters = np.array([[0.1, 0.2], [0.5, 0.4]])
    np.testing.assert_allclose(box_iou(np.array([0.1, 0.2]), clusters), [1.0, 0.1])
    assert average_iou(clusters, clusters) == pytest.approx(1.0)


def test_kmeans_is_deterministic_for_seed() -> None:
    boxes = np.array([[0.10, 0.20], [0.11, 0.19], [0.50, 0.40], [0.52, 0.39]])
    first, first_labels = kmeans_anchors(boxes, k=2, seed=7)
    second, second_labels = kmeans_anchors(boxes, k=2, seed=7)
    np.testing.assert_allclose(first, second)
    np.testing.assert_array_equal(first_labels, second_labels)


def test_empty_cluster_is_reinitialized_deterministically() -> None:
    boxes = np.array([[0.1, 0.1], [0.1, 0.1], [0.4, 0.4], [0.9, 0.9]])
    clusters, labels = kmeans_anchors(boxes, k=3, seed=1)
    assert clusters.shape == (3, 2)
    assert set(labels) == {0, 1, 2}


def test_k_larger_than_number_of_boxes_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        kmeans_anchors(np.array([[0.1, 0.2]]), k=2, seed=0)


@pytest.mark.parametrize(
    "boxes",
    [
        np.empty((0, 2)),
        np.array([[0.0, 0.2]]),
        np.array([[-0.1, 0.2]]),
        np.array([[np.nan, 0.2]]),
    ],
)
def test_invalid_boxes_are_rejected(boxes: np.ndarray) -> None:
    with pytest.raises(ValueError):
        kmeans_anchors(boxes, k=1, seed=0)


def test_iteration_limit_failure_is_explicit() -> None:
    boxes = np.array([[0.1, 0.2], [0.5, 0.4]])
    with pytest.raises(RuntimeError, match="did not converge"):
        kmeans_anchors(boxes, k=1, seed=0, max_iterations=0)
