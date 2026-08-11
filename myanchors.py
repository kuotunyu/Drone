"""Cluster Pascal VOC boxes into deterministic YOLO anchor dimensions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from drone_competition_tools.anchors import average_iou, kmeans_anchors, load_voc_boxes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--input-width", type=int, required=True)
    parser.add_argument("--input-height", type=int, required=True)
    parser.add_argument("--clusters", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("yolo_anchors.txt"))
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.input_width <= 0 or args.input_height <= 0:
        raise SystemExit("Input dimensions must be positive")

    boxes = load_voc_boxes(args.annotations_dir)
    clusters, labels = kmeans_anchors(boxes, args.clusters, args.seed)
    pixel_clusters = clusters * np.array([args.input_width, args.input_height])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        ", ".join(f"{round(width)},{round(height)}" for width, height in pixel_clusters) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise SystemExit("Install the visualization extra to use --plot") from exc
        scaled_boxes = boxes * np.array([args.input_width, args.input_height])
        for cluster_id, center in enumerate(pixel_clusters):
            members = scaled_boxes[labels == cluster_id]
            plt.scatter(members[:, 0], members[:, 1], s=8)
            plt.scatter(center[0], center[1], marker="x", c="black")
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.plot, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Average best-anchor IoU: {average_iou(boxes, clusters):.4f}")
    print(f"Wrote {args.clusters} anchors to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
