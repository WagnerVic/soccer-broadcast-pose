> **Trabalho final de Aprendizado de Máquina Não Supervisionado (INF0425, UFG, 2026/2):** o guia desta branch
> para o trabalho está em [`AMNS.md`](AMNS.md).

<div align="center">

# A Quantitative Pipeline for Soccer Player Pose Estimation in Broadcast Video

**Detector selection, estimator benchmark and domain adaptation — every stage chosen by experiment**

Wagner Victor Alves de Menezes · Ricardo Augusto Pereira Franco · Raphael Alves de Lima Soares ·
Victor Gabriel Ribeiro Jacome · André Guilherme Alves do Carmo

Institute of Informatics, Federal University of Goiás (UFG), Brazil

<a href="https://wagnervic.github.io/soccer-broadcast-pose/"><img src="https://img.shields.io/badge/Project%20Page-1f7a4d?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyLjQiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48cGF0aCBkPSJNMiAxMmgyMCIvPjxwYXRoIGQ9Ik0xMiAyYTE1LjMgMTUuMyAwIDAgMSA0IDEwIDE1LjMgMTUuMyAwIDAgMS00IDEwIDE1LjMgMTUuMyAwIDAgMS00LTEwIDE1LjMgMTUuMyAwIDAgMSA0LTEweiIvPjwvc3ZnPgo%3D" alt="Project page"></a>
<a href="#citation"><img src="https://img.shields.io/badge/Paper-coming%20soon-lightgrey?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyLjQiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPHBhdGggZD0iTTE0IDJINmEyIDIgMCAwIDAtMiAydjE2YTIgMiAwIDAgMCAyIDJoMTJhMiAyIDAgMCAwIDItMlY4eiIvPjxwYXRoIGQ9Ik0xNCAydjZoNiIvPjxwYXRoIGQ9Ik04IDEzaDgiLz48cGF0aCBkPSJNOCAxN2g4Ii8%2BPC9zdmc%2BCg%3D%3D" alt="Paper: coming soon"></a>
<a href="https://youtu.be/2859_2A-VEc"><img src="https://img.shields.io/badge/Video-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Video walkthrough on YouTube"></a>

[![CI](https://github.com/WagnerVic/soccer-broadcast-pose/actions/workflows/ci.yml/badge.svg)](https://github.com/WagnerVic/soccer-broadcast-pose/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

<a href="https://wagnervic.github.io/soccer-broadcast-pose/"><img src="docs/assets/hero.gif" width="800" alt="Pose of every player estimated frame by frame on a real soccer broadcast"></a>

<sub>Every player detected, cropped and posed, frame by frame, on a real broadcast (zero-shot RTMPose-X, CPU).</sub>

</div>

---

## Overview

Every televised match is a free, high-quality record of how players move: where they face, how
they strike the ball, how they keep their balance. Turning that footage into body pose would make
tactical and biomechanical analysis possible without wearables, sensors or special cameras — for
any club, federation or analyst with access to a TV broadcast.

Broadcast video, however, is a hostile domain for pose estimation. A player often occupies about
60 × 60 pixels, blurred by motion, partly hidden by other players and caught in poses that everyday
photos rarely show. Models trained on everyday images still find *where* a joint is, but miss its
exact position by a few pixels — and on a player that small, a few pixels separate a correct wrist
from a wrong one.

This project builds a complete pipeline for the problem and, instead of choosing components by
reputation, **lets experiments decide every stage**. Four person detectors are compared against
human annotations, three pose estimators are benchmarked on soccer shots, and the winner is adapted
to the domain in a controlled study that separates the effect of pretrained weights from the effect
of data augmentation. The adapted estimator gains **25.4 percentage points of PCK@0.2** over the
off-the-shelf one — without new data and without a bigger model.

<div align="center">

| **84.4 mAP** | **41.8% → 67.2%** | **1.2 pp** | **1 command** |
|:---:|:---:|:---:|:---:|
| best of four person detectors<br>(YOLO26x) | PCK@0.2 of RTMPose-X,<br>off-the-shelf → adapted (mean of 10 runs) | train–validation gap<br>of the adapted model | to run the pipeline<br>on your own video |

</div>

## Key findings

- **The bottleneck is localization, not detection.** Off-the-shelf RTMPose-X finds the right body
  region for 93.6% of the joints (PDJ@0.5) but places only 41.8% of them precisely (PCK@0.2).
- **Domain adaptation, not model capacity, closes the gap.** Fine-tuning from COCO weights with
  data augmentation reaches 67.2% PCK@0.2 (± 0.1 over 10 runs) with almost no overfitting, and is the only setting that
  brings elbows, wrists, knees and ankles above the off-the-shelf level.
- **Pretrained weights and augmentation are complementary.** Starting from COCO weights beats
  training from scratch at every augmentation level (+15.4 pp without augmentation, +9.9 pp with
  it), and augmentation helps both (+20.0 pp from scratch, +14.4 pp from COCO). Neither alone gets
  close to the combination.
- **What augmentation really buys is geometry.** Horizontal flip plus rotation, scale and shift
  account for about 90% of the augmentation gain; synthetic occlusion and motion blur add about
  0.7 pp each.

## Video walkthrough

<p align="center"><a href="https://youtu.be/2859_2A-VEc"><img src="docs/assets/video-thumb.jpg" width="640" alt="Video walkthrough of the paper on YouTube"></a></p>

A 41-minute walkthrough of the paper, in Brazilian Portuguese: the problem, the metrics, the data,
every model we compared, the domain adaptation study and its limits. Jump to a chapter:
[The problem](https://youtu.be/2859_2A-VEc?t=97) (1:37) · [The gap and our plan](https://youtu.be/2859_2A-VEc?t=225) (3:45) · [Metrics](https://youtu.be/2859_2A-VEc?t=358) (5:58) · [Data](https://youtu.be/2859_2A-VEc?t=732) (12:12) · [Detectors](https://youtu.be/2859_2A-VEc?t=836) (13:56) · [Pose estimators](https://youtu.be/2859_2A-VEc?t=1258) (20:58) · [Domain adaptation](https://youtu.be/2859_2A-VEc?t=1600) (26:40) · [Statistics](https://youtu.be/2859_2A-VEc?t=1894) (31:34) · [Results](https://youtu.be/2859_2A-VEc?t=1959) (32:39) · [Applications and limits](https://youtu.be/2859_2A-VEc?t=2288) (38:08).

## How it works

<p align="center"><img src="docs/assets/pipeline_stages.png" width="900" alt="Detect, tight crop, estimate pose, reproject"></p>

Each frame goes through four stages. YOLO26x detects every person on the pitch; each box is cut
into a tight 100 × 100 crop with letterboxing (no distortion); RTMPose-X estimates 17 keypoints in
the [H3WB](https://github.com/wholebody3d/wholebody3d) layout used by 3DSP; the keypoints are mapped
back to frame coordinates. Detector and estimator sit behind common interfaces, so either can be
swapped without touching the rest of the pipeline.

| Stage | Module |
|---|---|
| Detection | [`detection.py`](src/football_orient_pose/detection.py) — YOLO26x, RetinaNet, Faster R-CNN, Cascade R-CNN |
| Tight crop | [`crop.py`](src/football_orient_pose/crop.py) — letterboxed crops and exact crop ↔ frame transforms |
| Pose | [`estimators/`](src/football_orient_pose/estimators/) — RTMPose-X (zero-shot or fine-tuned), HRNet-W48, OpenPose |
| Reprojection | [`pipeline.py`](src/football_orient_pose/pipeline.py) — `pose_all()` runs the whole chain for every player in a frame |

## Results

### Detector selection

740 player boxes hand-annotated on 60 broadcast frames; COCO metrics via `pycocotools`,
precision/recall/F1 at confidence ≥ 0.3 and IoU ≥ 0.5.

| Detector | mAP | AP50 | AP75 | AR<sub>medium</sub> | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLO26x** | **84.4** | **95.0** | **91.6** | **87.5** | **98.7** | **95.4** | **97.0** |
| Cascade R-CNN | 68.3 | 90.7 | 77.5 | 73.8 | 54.5 | 93.4 | 68.9 |
| Faster R-CNN | 65.1 | 91.9 | 74.7 | 70.3 | 47.8 | 94.7 | 63.6 |
| RetinaNet | 61.9 | 91.1 | 70.3 | 68.2 | 57.3 | 93.7 | 71.1 |

The two-stage detectors reach similar recall but also detect spectators in the stands, which is
what drags their precision below 60%.

### Pose estimators, zero-shot (3DSP validation split, 800 crops)

| Model | PDJ@0.5 ↑ | PCK@0.2 ↑ | OKS ↑ | MPJPE-2D (px) ↓ |
|---|---:|---:|---:|---:|
| OpenPose | 56.1 | 22.1 | 48.5 | 25.58 |
| HRNet-W48 | 88.9 | 40.5 | 76.2 | 6.04 |
| **RTMPose-X** | **93.6** | **41.8** | **81.8** | **4.81** |

### Domain adaptation: transfer learning × data augmentation

RTMPose-X trained on the 3DSP training split (160 clips, split by clip to avoid leakage), from COCO
weights (transfer learning, with progressive unfreezing) or from random weights, with or without
augmentation. Same protocol for every cell: batch 64, AdamW, 150 epochs, best checkpoint by PCK@0.2.
Each setting was trained 10 times with different random seeds; the table reports mean ± standard
deviation. All four pairwise effects are significant (p < 0.001, Welch t-test and exact Mann-Whitney
with Holm correction), and the two factors are sub-additive (interaction −5.5 ± 0.8 pp, 95% CI with
Welch-Satterthwaite degrees of freedom). Per-run results are in
[`docs/experiments/table3_runs.csv`](docs/experiments/table3_runs.csv); the tests come from
[`significance_table3.py`](scripts/evaluation/significance_table3.py). The tests cover the variation
across training seeds on the same validation split, not across datasets.

| Setting | Init | Augmentation | PCK@0.2 ↑ | PDJ@0.5 ↑ | OKS ↑ | MPJPE-2D (px) ↓ | Train–val gap |
|---|---|---|---:|---:|---:|---:|---:|
| Zero-shot | COCO | — | 41.8 | 93.6 | 81.8 | 4.81 | — |
| A | random | none | 37.4 ± 0.7 | 86.5 ± 0.5 | 74.2 ± 0.6 | 6.74 ± 0.18 | — |
| B | random | full | 57.4 ± 0.8 | 93.4 ± 0.6 | 84.9 ± 0.5 | 4.18 ± 0.16 | 35.9 ± 2.3 pp |
| C | COCO | none | 52.8 ± 0.5 | 91.6 ± 0.2 | 82.1 ± 0.3 | 4.81 ± 0.05 | 12.3 ± 0.3 pp |
| **D-FULL** | **COCO** | **full** | **67.2 ± 0.1** | **96.5 ± 0.1** | **89.8 ± 0.1** | **3.10 ± 0.02** | **1.2 ± 0.1 pp** |

"Full" augmentation is an additive ladder: horizontal flip → geometric (rotation ±30°, scale
0.75–1.25, shift 0.1) → occlusion → motion blur.

<details>
<summary>PCK@0.2 per body part (mean of 10 runs)</summary>

| Part | Zero-shot | C (transfer only) | B (augmentation only) | **D-FULL** |
|---|---:|---:|---:|---:|
| Head | 50.4 | 72.8 | 85.0 | **88.8** |
| Shoulder | 30.4 | 65.1 | 69.9 | **78.5** |
| Elbow | 50.8 | 39.6 | 41.2 | **55.9** |
| Wrist | 43.5 | 30.7 | 32.8 | **46.1** |
| Hip | 22.8 | 54.8 | 59.9 | **69.6** |
| Knee | 58.3 | 47.3 | 53.1 | **63.8** |
| Ankle | 59.4 | 51.3 | 54.0 | **66.8** |

Only the combination of transfer learning and augmentation lifts the extremities above zero-shot.

</details>

## Model zoo

| Model | Init | Augmentation | PCK@0.2 | PDJ@0.5 | OKS | MPJPE-2D | Config | Weights |
|---|---|---|---:|---:|---:|---:|---|---|
| RTMPose-X zero-shot | COCO | — | 41.8 | 93.6 | 81.8 | 4.81 px | — | downloaded automatically by `rtmlib` |
| **RTMPose-X D-FULL** | COCO | full | **67.3** | **96.6** | **89.9** | **3.06 px** | [`cenario_d.py`](configs/cenario_d.py) | [`d_full_rtmpose-x.pth`](https://github.com/WagnerVic/soccer-broadcast-pose/releases/download/v1.0/d_full_rtmpose-x.pth) (v1.0) |

The D-FULL row gives the metrics of the released checkpoint, the run with the original seed. The
paper reports the mean of 10 runs, PCK@0.2 67.2 ± 0.1. SHA-256 of the file:
`bd2e5baf4339541fbda3197a879fe5470cf5fa4901f3a4d460fc019bb80b9bfe`.

The other eight models of the study (A, B, C and the augmentation ladder) can be retrained with the
commands in [Reproducing the paper](#reproducing-the-paper).

## Installation

Requires Python ≥ 3.11 and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/WagnerVic/soccer-broadcast-pose.git
cd soccer-broadcast-pose
uv sync
```

This installs everything needed for inference and evaluation (PyTorch, Ultralytics, rtmlib with
ONNX Runtime — the CUDA build on Linux x86-64 and Windows, the CPU build elsewhere).

Fine-tuning uses a pinned MMPose stack in a separate environment:

```bash
make finetuning-env          # creates .venv-mmpose (MMEngine, MMCV 2.2, MMPose, MMDetection)
# or, on a GPU host:
make docker-build            # image football-finetuning:latest
```

## Quick start

Run the full pipeline on a video or an image:

```bash
uv run python demo.py --input data/examples/test_00001.mp4
```

The annotated video is written to `outputs/test_00001_pose.mp4` (`make demo` does the same). The first run downloads the
YOLO26x and RTMPose-X weights. Useful options:

| Option | Effect |
|---|---|
| `--json` | also save boxes and the 17 H3WB keypoints of every player per frame |
| `--max-frames N` | process only the first N frames |
| `--device cuda` | run on GPU (default: GPU if available, otherwise CPU) |
| `--pose finetuned --checkpoint d_full_rtmpose-x.pth --config configs/cenario_d.py` | use the fine-tuned D-FULL model from the [model zoo](#model-zoo) (needs the MMPose environment) |

Or from Python:

```python
import cv2
from football_orient_pose.detection import YOLO26Detector, detections_to_arrays
from football_orient_pose.estimators.rtmpose import RTMPoseEstimator
from football_orient_pose.pipeline import pose_all

frame = cv2.imread("frame.jpg")
boxes, _ = detections_to_arrays(YOLO26Detector("yolo26x.pt").detect(frame))
players = pose_all(frame, boxes, RTMPoseEstimator(), min_box_height=40)
players[0].keypoints_frame  # (17, 2) keypoints in frame pixels
```

## Data

- **3DSP** ([Yeung et al., CVPRW 2024](https://github.com/calvinyeungck/3D-Shot-Posture-Dataset)):
  4,000 crops of soccer shots with 17 hand-annotated 2D keypoints. Download `3dsp.zip` from the
  official repository into the project root and run `make setup` to extract it into `data/`. The
  train/validation split used in the paper (80/20 by clip, seed 42) is fixed in
  [`configs/split.json`](configs/split.json).
- **Detector ground truth**: 740 person boxes on 60 frames, in
  [`data/annotations/examples_bbox/`](data/annotations/examples_bbox/) (COCO format).
- **Broadcast clips** used for the qualitative results: [`data/clips/`](data/clips/). The tools to
  cut new clips from any video are in [`scripts/clips/`](scripts/clips/).

## Reproducing the paper

| Result | Command |
|---|---|
| Detector benchmark | `make docker-eval-detector DET=yolo26 WEIGHTS=yolo26x.pt` (also `DET=faster-rcnn`, `DET=retinanet`, and `make docker-eval-cascade`), then `make docker-detectors-table` |
| Zero-shot estimators | `bash scripts/setup/download_models.sh`, then `uv run python -m football_orient_pose.evaluation.evaluate --model rtmpose` (or `hrnet`, `openpose`; add `--device cpu` without a GPU) |
| Fine-tuning A, B, C, D-FULL | `make finetuning-checkpoint`, then `make train-a` … `make train-d` (or `make docker-train CENARIO=D`) |
| Table III, 10 runs per cell | in a `tmux` on the GPU host: `SCENARIO_SEEDS="A-RAW:584961187 B:1137157804 C-RAW:525882101 D:726553664" RUN_NAME=replica make docker-seeds` (the original seeds) and `SEEDS="1 2 3 4 5 6 7 8 9" RUN_NAME=seeds make docker-seeds`; follow with `make monitor`. Significance: `uv run python scripts/evaluation/significance_table3.py` |
| Evaluate a fine-tuned model | `make evaluate CENARIO=D` (reads `results/checkpoints/cenario_D/best_PCK.pth`) |
| Augmentation ladder | inside the Docker image: `bash scripts/training/run_raw.sh` and `bash scripts/training/run_bd.sh` (epoch settings in each script's header) |
| Qualitative results | `make pose-all-brazil` (add `DEVICE=cpu` without a GPU), then `make gifs` |

All metrics reported in the paper are also stored as JSON in [`results/tables/`](results/tables/).
`make help` lists every target. The unit tests (`make test`) need no GPU and no data.

## Project structure

```
src/football_orient_pose/   library: detection, crop, pipeline, estimators/, evaluation/, finetuning/
scripts/                    command-line tools: clips/, evaluation/, pipeline/, setup/, training/
configs/                    MMPose configs of every fine-tuning setting + the fixed data split
demo.py                     one-command pipeline on a video or image
results/tables/             every reported metric, as JSON
docs/                       project page served by GitHub Pages (see docs/PAGE.md)
tests/                      unit tests (pytest)
```

## Citation

The paper reference will be added here once it is published. Until then, please cite the software
(GitHub's *Cite this repository* button uses [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{menezes2026soccerpose,
  title  = {A Quantitative Pipeline for Soccer Player Pose Estimation in Broadcast Video},
  author = {Menezes, Wagner Victor Alves de and Franco, Ricardo Augusto Pereira and
            Soares, Raphael Alves de Lima and Jacome, Victor Gabriel Ribeiro and
            Carmo, Andr{\'e} Guilherme Alves do},
  year   = {2026},
  url    = {https://github.com/WagnerVic/soccer-broadcast-pose}
}
```

## Acknowledgements

This work builds on the [3DSP dataset](https://github.com/calvinyeungck/3D-Shot-Posture-Dataset)
(Yeung, Ide and Fujii, CVPRW 2024), [RTMPose and MMPose](https://github.com/open-mmlab/mmpose)
(OpenMMLab), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and
[rtmlib](https://github.com/Tau-J/rtmlib). The detector–estimator pipeline design follows Reis et
al., *Soccer Player Pose Recognition in Games* (ICGG 2022), which this work extends with a
quantitative evaluation of every stage.

## License

The code in this repository is released under the [MIT License](LICENSE). Third-party components
keep their own licenses: Ultralytics YOLO is AGPL-3.0, MMPose/RTMPose and the 3DSP dataset are
Apache-2.0. Broadcast footage in `data/` belongs to its respective rights holders and is included
only to demonstrate the method.
