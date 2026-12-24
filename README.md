<div align="center">

# Real-Time Object Detection with Improved YOLOv8 for Domestic Service Robots

**Final Year Project (BSCS) — National College of Business Administration & Economics (NCBA&E), Sub-Campus Rahim Yar Khan**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8m-00FFFF?logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![Dataset](https://img.shields.io/badge/Dataset-16%20Classes%20%7C%209%2C086%20Instances-2EA043)](https://universe.roboflow.com/rosd/final_hr/dataset/1)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Weights-v1.0.0-orange)](https://github.com/mubbara01/real-time-yolov8-domestic-service-robots/releases/tag/v1.0.0)

**Author:** Mubbara Hussain ([@mubbara01](https://github.com/mubbara01)) · **Supervisor:** Prof. Dr. Muhammad Usman · **Date:** October 3, 2026

[Thesis PDF](docs/Mubbara_Hussain_FYP_Thesis_2026.pdf) · [Pretrained Weights (v1.0.0)](https://github.com/mubbara01/real-time-yolov8-domestic-service-robots/releases/tag/v1.0.0) · [Dataset (Roboflow)](https://universe.roboflow.com/rosd/final_hr/dataset/1) · [Training Notebook](notebooks/Robotic_Training.ipynb)

</div>

---

## Overview

Domestic service robots operating in Activities of Daily Living (ADL) environments must do more than detect objects — they need to distinguish visually similar items (e.g., cans and bottles under clutter and occlusion), localize them in 3D space, estimate object geometry/orientation, and assess whether a manipulator can reach and grasp them.

This repository accompanies the BSCS Final Year Project thesis **"Real-Time Object Detection with Improved YOLOv8 for Domestic Service Robots"**, presenting a hierarchical perception-to-action pipeline built on **YOLOv8m**:

1. **Stage I — Real-Time Localization (`YOLOv8m-Det`):** Detects 16 domestic beverage classes at `640×640` and produces bounding boxes and ROI crops.
2. **Stage II — Fine-Grained Classification (`YOLOv8m-Cls`):** Classifies cropped object regions at `224×224` to refine semantic labels among visually similar cans and bottles.
3. **Stage III — Monocular 3D Localization & Cylinder Pose Estimation:** Estimates depth and 3D camera-frame coordinates `(X, Y, Z)` using class-specific physical dimensions, ellipse fitting, and contour-based PnP refinement.
4. **Stage IV — Analytical Grasping Feasibility:** Evaluates reachability, planar 2-link inverse kinematics (`θ₁, θ₂`), grasp-type selection (`TOP_GRASP`, `ANGLED_GRASP`, `SCOOP_GRASP`, `SIDE_GRASP`), and tilt-based feasibility.

> **Interactive Video Demo (`src/realtime_bottle_pose2.py`):** Real-time standalone inference using `YOLOv8m-Det` with monocular 3D localization, proximity ranking sidebar, live confidence/speed/seek controls, screenshot capture, and MP4 recording.

<p align="center">
  <img src="docs/figures/framework_pipeline.png" alt="Unified Perception and Object Pose Estimation Framework" width="95%"/>
  <br/><em>Figure 1: Hierarchical perception and object pose estimation framework (Thesis Fig. 4.1).</em>
</p>

---

## Architecture

The term *"improved YOLOv8"* in this thesis refers to task-oriented pipeline adaptations rather than modifying the core YOLOv8 backbone layers: (1) domain training and tuning on the custom 16-class ADL beverage dataset, (2) decoupling localization and fine-grained classification via a two-stage `YOLOv8m-Det → YOLOv8m-Cls` hierarchy, and (3) extending 2D detections into geometry-aware 3D localization, cylinder pose refinement, and grasp-feasibility analysis.

<p align="center">
  <img src="docs/figures/architecture_yolov8.png" alt="YOLOv8 Network Architecture" width="90%"/>
  <br/><em>Figure 2: YOLOv8 architecture overview showing Conv (Conv–BN–SiLU), C2f, SPPF, FPN+PAN neck, and decoupled anchor-free head (Thesis Fig. 3.1). Note: the label inside the Conv module box in the original thesis diagram reads "Thought" instead of "SiLU".</em>
</p>

<p align="center">
  <img src="docs/figures/neural_pipeline.png" alt="End-to-End Neural Pipeline" width="92%"/>
  <br/><em>Figure 3: End-to-end neural perception stages (Thesis Fig. 3.7). Throughput shown in the diagram reflects model-only GPU micro-latency; measured end-to-end evaluation timings are reported in <a href="#key-results">Key Results</a>.</em>
</p>

---

## Dataset — Custom 16-Class ADL Beverage Dataset

- **Source:** Roboflow Universe — [`rosd/final_hr` v1](https://universe.roboflow.com/rosd/final_hr/dataset/1) (**CC BY 4.0**)
- **Size:** **3,466 images** (`2,426` train / `693` valid / `347` test — 70% / 20% / 10%) and **9,086 annotated instances**
- **Classes (16):** `10` cans (`7up_can`, `beer_can`, `coke_can`, `juice_can`, `milk_can`, `mirinda_can`, `pepsi_can`, `redbull_can`, `sprite_can`, `tea_can`) and `6` bottles (`coke_bottle`, `fanta_bottle`, `pepsi_bottle`, `sprite_bottle`, `tea_bottle`, `water_bottle`)
- **Pre-processing:** EXIF auto-orientation, resized to `640×640` (Stretch)
- **Scene characteristics:** Indoor clutter, occlusion, mixed standing/tilted/lying orientations, up to 13 objects per image, and **9.15:1 class imbalance** (`beer_can`: `2,169` vs. `sprite_can`: `237`)

<p align="center">
  <img src="docs/figures/class_frequency.png" alt="Per-Class Instance Distribution Stacked by Split" width="92%"/>
  <br/><em>Figure 4: Per-class instance counts across train, validation, and test splits (from <code>results/metrics/class_distribution.csv</code>).</em>
</p>

---

## Key Results

All metrics below are taken directly from the verified evaluation artifacts in [`results/`](results/).

### Summary Scorecard

| Component | Metric | Verified Value | Notes |
|---|---|---:|---|
| **Detection (Test, 347 imgs / 951 GT)** | Precision | **96.70%** | `939 TP / (939 TP + 32 FP)` |
| **Detection (Test, 347 imgs / 951 GT)** | Recall | **98.74%** | `939 TP / (939 TP + 12 FN)` |
| **Detection (Test, 347 imgs / 951 GT)** | F1-Score | **97.71%** | Macro F1: `97.62%` |
| **Detection (Test, 347 imgs / 951 GT)** | mAP@50 | **0.9524** | Test PR evaluation (`±0.0349`) |
| **Detection (Test, 347 imgs / 951 GT)** | Mean IoU | **0.9041** | TP-weighted: `0.9050` |
| **Detection (Val, Epoch 89 `best.pt`)** | mAP@50 / mAP@50–95 | **0.9804 / 0.8309** | Best fitness (`0.8458`); peak mAP@50 = `0.9838` (ep 72) |
| **Classification (`YOLOv8m-Cls`, Val)** | Top-1 / Top-5 Acc. | **98.91% / 99.89%** | Peak Top-1 (ep 28/59/92/93/96/97); ep 100 Top-1 = `98.79%` |
| **Speed (Test Evaluation)** | Detector Inference | **22.3 ± 13.7 ms** | **44.9 FPS** (detector-only) |
| **Speed (Pose Pipeline)** | End-to-End Latency | **104.1 ± 241.7 ms** | ~**9.6–9.7 FPS** (`median 54.5 ms`) |
| **Pose Estimation (`n = 167` subset)** | PnP Refined Rate | **45 / 167 (26.95%)** | Mean depth `0.696 ± 0.205 m` |
| **Grasping Analysis (`n = 167` subset)** | Feasible (`Tilt < 90°`) | **135 / 167 (80.84%)** | Analytical score `53.0 ± 5.5 / 100` |

<p align="center">
  <img src="docs/figures/executive_scorecard.png" alt="Executive Mission Success Scorecard" width="90%"/>
  <br/><em>Figure 5: Consolidated pipeline scorecard (<code>results/metrics/executive_scorecard.json</code>).</em>
</p>

### Detection & Classification Performance

| Class | GT | TP | FP | FN | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fanta_bottle` | 45 | 45 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9065 |
| `milk_can` | 32 | 32 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.8928 |
| `pepsi_can` | 32 | 32 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9009 |
| `sprite_bottle` | 34 | 34 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9129 |
| `tea_can` | 53 | 53 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.8910 |
| `coke_can` | 42 | 42 | 1 | 0 | 0.9767 | 1.0000 | 0.9882 | 0.9080 |
| `water_bottle` | 96 | 95 | 2 | 1 | 0.9794 | 0.9896 | 0.9845 | 0.9036 |
| `beer_can` | 226 | 225 | 9 | 1 | 0.9615 | 0.9956 | 0.9783 | 0.9101 |
| `coke_bottle` | 44 | 43 | 1 | 1 | 0.9773 | 0.9773 | 0.9773 | 0.9132 |
| `redbull_can` | 38 | 37 | 1 | 1 | 0.9737 | 0.9737 | 0.9737 | 0.9017 |
| `mirinda_can` | 47 | 45 | 1 | 2 | 0.9783 | 0.9574 | 0.9677 | 0.8868 |
| `pepsi_bottle` | 45 | 45 | 3 | 0 | 0.9375 | 1.0000 | 0.9677 | 0.9023 |
| `juice_can` | 111 | 107 | 4 | 4 | 0.9640 | 0.9640 | 0.9640 | 0.9077 |
| `7up_can` | 43 | 42 | 3 | 1 | 0.9333 | 0.9767 | 0.9545 | 0.9057 |
| `tea_bottle` | 46 | 46 | 5 | 0 | 0.9020 | 1.0000 | 0.9485 | 0.9040 |
| `sprite_can` | 17 | 16 | 2 | 1 | 0.8889 | 0.9412 | 0.9143 | 0.9174 |
| **Overall** | **951** | **939** | **32** | **12** | **0.9670** | **0.9874** | **0.9771** | **0.9050** *(weighted)* |

<p align="center">
  <img src="docs/figures/detection_results_curves.png" alt="YOLOv8m Detection Training Curves" width="94%"/>
  <br/><em>Figure 6: YOLOv8m-Det 100-epoch training and validation curves (<code>results/history/detect_results.csv</code>). Note: mosaic augmentation closes at epoch 81.</em>
</p>

<p align="center">
  <img src="docs/figures/detection_pr_curve.png" alt="Validation Precision-Recall Curve" width="49%"/>
  <img src="docs/figures/detection_f1_curve.png" alt="Validation F1-Confidence Curve" width="49%"/>
  <br/><em>Figure 7: Validation Precision–Recall (mAP@0.5 = 0.980) and F1–Confidence (peak F1 = 0.98 @ conf = 0.678) curves.</em>
</p>

<p align="center">
  <img src="docs/figures/detection_confusion_matrix.png" alt="Test Set Confusion Matrix" width="60%"/>
  <br/><em>Figure 8: 16-class test-set confusion matrix (347 images, IoU ≥ 0.5). Of 951 GT objects: 939 correct, 11 cross-class misclassifications, 1 missed GT (<code>sprite_can</code>), plus 21 background false positives.</em>
</p>

<p align="center">
  <img src="docs/figures/detection_speed_scorecard.png" alt="Detection Speed Scorecard" width="92%"/>
  <br/><em>Figure 9: Test-set inference latency distribution and evaluation summary scorecard.</em>
</p>

<p align="center">
  <img src="docs/figures/detection_val_predictions.jpg" alt="Sample Validation Predictions" width="70%"/>
  <br/><em>Figure 10: Sample YOLOv8m-Det predictions on indoor ADL validation scenes.</em>
</p>

<p align="center">
  <img src="docs/figures/cls_training_curves.png" alt="YOLOv8m-Cls Training Curves" width="49%"/>
  <img src="docs/figures/cls_confusion_matrix.png" alt="YOLOv8m-Cls Confusion Matrix" width="49%"/>
  <br/><em>Figure 11: Stage II YOLOv8m-Cls training curves (100 epochs) and validation confusion matrix (1,737 crops; 19 errors).</em>
</p>

### 3D Localization, Cylinder Pose & Analytical Grasping

<p align="center">
  <img src="docs/figures/proximity_analysis.png" alt="Proximity and Distance Analysis" width="90%"/>
  <br/><em>Figure 12: Monocular distance distribution across all 951 test GT objects (range: 0.131 m – 1.324 m; mean: 0.556 m; standing: 461, tilted: 300, lying: 190).</em>
</p>

<p align="center">
  <img src="docs/figures/single_detection_breakdown.png" alt="Single Detection Pose Breakdown" width="90%"/>
  <br/><em>Figure 13: Single-object localization, ellipse fit, Canny contour extraction, and estimated 3D coordinates.</em>
</p>

<p align="center">
  <img src="docs/figures/ellipse_fitting.png" alt="Ellipse Fitting on Beverage Containers" width="72%"/>
  <br/><em>Figure 14: Cylinder rim/contour ellipse fitting across sample beverage detections.</em>
</p>

<p align="center">
  <img src="docs/figures/robot_3d_workspace.png" alt="3D Robot Arm Workspace" width="68%"/>
  <br/><em>Figure 15: Simplified planar 2-link robot arm workspace visualization with localized beverage containers.</em>
</p>

---

## Repository Structure

```text
real-time-yolov8-domestic-service-robots/
├── README.md                              # Project documentation & thesis summary
├── LICENSE                                # MIT License (dataset separately CC BY 4.0)
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Excludes weights, raw data, videos & caches
├── src/
│   └── realtime_bottle_pose2.py           # Real-time video detection, 3D localization & HUD player
├── configs/
│   ├── data.yaml                          # Portable 16-class YOLO dataset config
│   ├── model_config.json                  # YOLOv8m-Det & YOLOv8m-Cls specs
│   ├── training_config.json               # Reproducible training hyperparameters
│   ├── detect_args.yaml                   # Exact logged Ultralytics detection args
│   └── classify_args.yaml                 # Exact logged Ultralytics classification args
├── notebooks/
│   └── Robotic_Training.ipynb             # Full training, evaluation & pose pipeline notebook (outputs stripped)
├── results/
│   ├── training_status.json
│   ├── metrics/                           # Verified CSV/JSON evaluation tables
│   └── history/                           # 100-epoch detection & classification logs
└── docs/
    ├── Mubbara_Hussain_FYP_Thesis_2026.pdf # Complete BSCS Final Year Project Thesis
    └── figures/                           # Curated thesis & evaluation figures
```

> **Files intentionally excluded from Git:** Trained `.pt` checkpoints (published in [Releases v1.0.0](https://github.com/mubbara01/real-time-yolov8-domestic-service-robots/releases/tag/v1.0.0)), raw 4K demo videos (`.mp4`), Roboflow image/crop folders (downloadable from Roboflow), and `.cache` files.

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/mubbara01/real-time-yolov8-domestic-service-robots.git
cd real-time-yolov8-domestic-service-robots
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Pretrained Weights

Download from **[Releases v1.0.0](https://github.com/mubbara01/real-time-yolov8-domestic-service-robots/releases/tag/v1.0.0)** and place them in `weights/`:

- `weights/best.pt` — `YOLOv8m-Det` 16-class detector (`52.1 MB`, SHA-256 prefix `edbc88fbbcf1f68a`)
- `weights/best_classification_model.pt` — `YOLOv8m-Cls` 16-class classifier (`31.7 MB`, SHA-256 prefix `c3caafc6a8ab9798`)

### 3. Run Real-Time Video Detection & 3D Localization

```bash
python src/realtime_bottle_pose2.py \
  --video "path/to/video.mp4" \
  --det_model "weights/best.pt" \
  --conf 0.35 \
  --max_w 1920 \
  --max_h 1080 \
  --skip 1
```

**Interactive Controls:**

| Key | Action |
|---|---|
| `SPACE` | Pause / Resume |
| `←` / `→` *(or `A` / `E`)* | Seek backward / forward 5 s |
| `,` / `.` | Decrease / Increase playback speed (`0.25×` – `4.0×`) |
| `+` / `-` | Raise / Lower confidence threshold (`0.10` – `0.90`) |
| `R` | Toggle MP4 recording (`outputs/video_demo/`) |
| `S` | Save PNG screenshot (`outputs/video_demo/`) |
| `Q` / `ESC` | Quit (auto-saves active recording) |

---

## Transparency, Limitations & Notes

To keep this research reproducible and accurate, the following verified observations from the saved training/evaluation artifacts are documented transparently:

1. **Epoch count:** The actual saved training logs (`results/history/detect_results.csv`, `classify_results.csv`) ran **100 epochs** (`14.34 hr` detection, `72.4 min` classification), whereas Table 4.1 in the printed thesis lists 50 epochs.
2. **Dataset scope & split:** All 3,466 images originate from a single indoor capture session of Chinese-market beverage SKUs (`MVIMG_20260415_*`–`20260416_*`), with `640×640` stretch resizing and adjacent burst frames across splits. Generalization to novel environments, lighting, and Western beverage packaging requires broader, scene-grouped data collection.
3. **Training artifacts:** One `train` label file (`MVIMG_20260416_002036_...txt`, line 0) contains a 133-column polygon annotation (`beer_can`) instead of a 5-column YOLO box. Detection `val/cls_loss` logged `NaN` in epochs 36, 60, 67–68, 70, 72, 76–77, and 79–100 (likely FP16 AMP overflow); Ultralytics selected **epoch 89** as `best.pt` by fitness (`0.1×mAP@50 + 0.9×mAP@50–95`). In `YOLOv8m-Cls`, `val/loss` rose from `0.090` (ep 4) to `0.185` (ep 100) — early stopping is recommended when retraining.
4. **Pose & grasping scope:** No ground-truth 6-DoF pose labels exist in the dataset. Only **45/167 (26.95%)** objects converged with contour-PnP; the remaining 122 fall back to `arccos(aspect_ratio)` heuristic tilt with `Pitch = 0°`. Grasping feasibility is an **analytical planar 2-link kinematic check** (`Tilt < 90°`), not closed-loop physical robot execution.
5. **Standalone video demo:** `src/realtime_bottle_pose2.py` uses `YOLOv8m-Det` directly with monocular pinhole depth estimation (`fx=fy=615` baseline scaled to frame size) and outputs 3D translation `(X, Y, Z)` plus proximity ranking without loading `YOLOv8m-Cls`. Calibrating real camera intrinsics and using uniform focal-length scaling is recommended for quantitative 16:9 depth measurements.

---

## Future Work

- Scene-grouped dataset expansion across diverse lighting, backgrounds, and global beverage brands (using letterbox resize).
- Segmentation-assisted contour extraction and robust PnP solvers (**EPnP / RANSAC-PnP / EPro-PnP**) plus RGB-D depth fusion to raise pose refinement above 26.9%.
- Non-cylindrical geometric templates (cuboids, bowls, plates, tools) and closed-loop validation on a physical manipulator / Digital Twin (**ROS 2**, **MoveIt**, **NVIDIA Jetson** deployment with TensorRT FP16/INT8).

---

## Citation

If you use this work, thesis, or evaluation artifacts in your research, please cite:

```bibtex
@misc{hussain2026yolov8service,
  author       = {Mubbara Hussain},
  title        = {Real-Time Object Detection with Improved YOLOv8 for Domestic Service Robots},
  year         = {2026},
  howpublished = {BSCS Final Year Project Thesis, National College of Business Administration \& Economics (NCBA\&E), Sub-Campus Rahim Yar Khan},
  note         = {Supervised by Prof. Dr. Muhammad Usman. GitHub: https://github.com/mubbara01/real-time-yolov8-domestic-service-robots}
}
```

## License

Code and documentation are released under the [MIT License](LICENSE). The referenced Roboflow dataset (`rosd/final_hr` v1) is licensed under [CC BY 4.0](https://universe.roboflow.com/rosd/final_hr/dataset/1).

## Acknowledgements

- Prof. Dr. Muhammad Usman (Project Supervisor, NCBA&E Rahim Yar Khan)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and [Roboflow](https://universe.roboflow.com/)
