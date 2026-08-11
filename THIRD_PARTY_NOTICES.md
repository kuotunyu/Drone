# Third-Party Notices and Data Boundary

This file records the external components referenced by the historical workflow. The repository's GPL-3.0-only license applies only to material for which the repository author can grant those rights. It does not relicense third-party datasets, weights, software, or media.

## T-Brain UAV competition

- Source: [T-Brain — 無人機飛行載具之智慧計數競賽](https://tbrain.trendmicro.com.tw/Competitions/Details/25)
- Use in this project: competition task definition, training/test protocol, and owner-reported leaderboard result.
- Boundary: no T-Brain image, label, test set, submission file, or model weight is distributed here. The official page confirms that external resources had to be cited and that reproducible implementation materials were submitted for review; it does not provide a general dataset redistribution license on the public page.

## VisDrone

- Source: [VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset)
- Use in this project: aerial-image source-domain training in the historical workflow.
- Boundary: no VisDrone image or annotation is distributed here. Obtain it from the project maintainers and follow the terms they provide. The upstream repository does not display a standard open-source license for the dataset, so availability must not be interpreted as permission to relicense it.

## YOLOv7

- Source: [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7)
- Historical revision pinned by the notebooks: `9a00c173a44bfcf3a58cc2a60e37deb6a1fb9e03`
- Upstream license: GNU General Public License v3.0.
- Boundary: YOLOv7 itself is not vendored as a standalone source tree and its pretrained weights are not distributed here. Historical notebook code includes YOLOv7-derived material, so the repository uses GPL-3.0-only rather than a permissive license.

## Coverr stock video

- Source named in the original 2022 repository: [Coverr](https://coverr.co/)
- Current license reference: [Coverr License](https://coverr.co/license)
- Use in this project: one qualitative inference input and its derived visualization in the historical `mydemo` Release.
- Boundary: the exact clip URL, title, creator, and 2022 license snapshot were not retained. The Release is preserved as a historical qualitative artifact, is not training data, and is not benchmark evidence. Current Coverr terms must be reviewed before reusing either GIF outside this repository.

## Model weights and generated models

YOLOv7 pretrained weights and competition-trained checkpoints were used historically. No `.pt`, `.pth`, `.onnx`, or equivalent model artifact is distributed. A model file can carry terms and provenance distinct from source code; do not infer permission from the repository license.
