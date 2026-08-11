# Drone — UAV Object Detection Competition Case Study

A preserved and security-cleaned account of a 2022 T-Brain competition project for counting vehicles and people in UAV imagery. The project used YOLOv7-W6, transfer learning, domain-specific anchor analysis, and a four-stage training sequence. This repository is a historical engineering case study, not a current production detector.

## Competition result

### Owner-reported evidence

| Item | Reported result | Evidence boundary |
|---|---:|---|
| Team | `TEAM_2724` | Historical repository record |
| Private leaderboard | **18 / 236 teams** | Owner-reported rank; the official page independently confirms 236 participating teams |
| Private Hmean_TIoU | **0.73922** | Owner-reported score; no immutable leaderboard export is available in this repository |

The [official T-Brain competition page](https://tbrain.trendmicro.com.tw/Competitions/Details/25) confirms the UAV vehicle-and-crowd counting task, 236 participating teams, the private-leaderboard protocol, and the requirement for top teams to submit reproducible code and reports. It does not currently expose `TEAM_2724` in a stable, unauthenticated page, so the rank and score are deliberately not presented as independently verified.

## Four-stage method

1. **Source-domain pretraining** — fine-tune YOLOv7-W6 on VisDrone aerial imagery to learn small, dense objects from an overhead view.
2. **Target-domain adaptation** — fine-tune on the competition training split using four target classes: car, high-occupancy vehicle, person, and motorcycle.
3. **Mixed-domain rehearsal** — revisit VisDrone with selected target-domain examples to reduce catastrophic forgetting and improve viewpoint robustness.
4. **Final target refinement and inference** — fine-tune on the target domain, generate detections, and convert them to the competition submission format.

The four notebooks (`Step1.ipynb` through `Step4.ipynb`) preserve this 2022 workflow. Their outputs, personal paths, and private asset identifiers have been removed. They are method records, not one-click training artifacts.

## Anchor analysis

The target data contains many small objects, so default COCO anchors were not assumed to be optimal. Bounding-box dimensions were normalized, clustered with IoU-distance k-means, sorted by area, and mapped to the four YOLOv7-W6 detection scales.

![Anchor clusters](figure/anchor2.jpg)

The rescued utility now makes this analysis deterministic: it uses an explicit random seed, median updates, bounded iteration, deterministic empty-cluster recovery, and tested input validation.

## Reviewable engineering path

The small utility package is the reproducible review path. It does not require a GPU, dataset, model weight, or network access after installation.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python scripts/check_repository.py
```

Convert the competition's `class,left,top,width,height` labels to normalized YOLO labels:

```bash
python to_yolo.py \
  --images-dir /authorized/images \
  --labels-dir /authorized/labels \
  --output-dir /tmp/yolo-labels
```

Export normalized labels to Pascal VOC XML:

```bash
python mytxt2xml.py \
  --images-dir /authorized/images \
  --labels-dir /tmp/yolo-labels \
  --output-dir /tmp/voc \
  --class-map 0=car --class-map 1=hov --class-map 2=person --class-map 3=motorcycle
```

Generate deterministic anchors:

```bash
python myanchors.py \
  --annotations-dir /tmp/voc \
  --input-width 1280 --input-height 1280 \
  --clusters 12 --seed 0 \
  --output /tmp/yolo_anchors.txt
```

## Historical environment

- Python and PyTorch in Google Colab, circa 2022
- YOLOv7-W6 at pinned upstream commit `9a00c173a44bfcf3a58cc2a60e37deb6a1fb9e03` (`v0.1` era)
- 1280 × 1280 training resolution
- VisDrone plus separately authorized T-Brain competition data
- Weights & Biases was used historically; notebook logging is now disabled by default

Exact historical training reproduction requires compatible legacy CUDA/PyTorch packages, separately obtained data, and model weights. The current CI validates only the extracted utilities and public-repository contracts.

## Historical qualitative artifact

The existing `mydemo` Release preserves a 2022 stock-video inference comparison. The input was described in the original record as Coverr footage; the exact clip and creator metadata were not retained, so this artifact is not used as quantitative evidence.

| Input | Historical inference |
|---|---|
| ![Historical input](https://github.com/kuotunyu/Drone/releases/download/mydemo/demo.gif) | ![Historical inference](https://github.com/kuotunyu/Drone/releases/download/mydemo/output.gif) |

## Data and third-party boundaries

This repository does **not** distribute T-Brain or VisDrone images/labels, competition test data, checkpoints, pretrained weights, or ONNX exports. Users must obtain every external asset from its authorized source and comply with its own terms. YOLOv7 is GPL-3.0; the historical notebooks contain YOLOv7-derived material, so this repository is released under GPL-3.0-only. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete boundary.

## Non-production limitations

- No current model or weight is distributed, so this repository is not a deployable detector.
- The owner-reported leaderboard result cannot be regenerated from public assets alone.
- There is no latency, robustness, drift, fairness, or operational monitoring evaluation.
- The historical data protocol was competition-oriented, not designed for safety-critical traffic analytics.
- The GIF is qualitative only and must not be interpreted as benchmark evidence.

## Repository structure

```text
Step1.ipynb ... Step4.ipynb   sanitized historical method record
src/drone_competition_tools/  tested label, XML, and anchor utilities
to_yolo.py                    competition-label conversion CLI
mytxt2xml.py                  Pascal VOC export CLI
myanchors.py                  deterministic anchor-analysis CLI
scripts/check_repository.py   privacy and public-artifact contract
tests/                        offline unit and repository-contract tests
figure/                       historical diagrams and aggregate plots
```

## License

Code and repository-authored documentation are licensed under [GPL-3.0-only](LICENSE). External datasets, weights, software, and media retain their own terms and are not relicensed here.
