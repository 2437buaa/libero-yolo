# LIBERO-YOLO

English | [简体中文](README_CN.md)

Automatic instance-segmentation dataset generation and YOLO training for robotic manipulation scenes in the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark.

This project converts simulator-provided instance masks into YOLO segmentation labels, trains a lightweight YOLO26n-seg model, evaluates robustness, and exports structured perception results for downstream robotic systems.

![Prediction example](docs/assets/prediction_example.jpg)

## Overview

The pipeline consists of five stages:

```text
LIBERO simulation
        ↓
RGB images + instance-ID masks
        ↓
Automatic YOLO polygon annotations
        ↓
YOLO26n-seg training and evaluation
        ↓
JSON perception output for robotic control
```

The current experiment uses the first task of `libero_spatial`:

> Pick up the black bowl between the plate and the ramekin and place it on the plate.

## Dataset

The dataset is generated automatically from 50 different LIBERO initial states.

| Split | Images | Instances |
|---|---:|---:|
| Train | 40 | 280 |
| Validation | 10 | 70 |
| Total | 50 | 350 |

Six semantic classes are included:

```text
black_bowl
cookies
ramekin
plate
wooden_cabinet
flat_stove
```

Two black-bowl instances are mapped to the same semantic class. Robot components and background pixels are excluded.

### Automatic annotation

| LIBERO RGB image | Generated YOLO segmentation label |
|---|---|
| ![LIBERO scene](docs/assets/libero_scene.png) | ![Automatic label](docs/assets/auto_label_preview.jpg) |

The simulator provides per-pixel instance IDs. The dataset builder maps these IDs to semantic classes, extracts visible contours, normalizes polygon coordinates, and writes standard YOLO segmentation labels.

## Results

The model was trained for up to 100 epochs using 256×256 images on an NVIDIA RTX 3060 Laptop GPU.

| Metric | Bounding box | Segmentation mask |
|---|---:|---:|
| Precision | 0.962 | 0.962 |
| Recall | 0.985 | 0.985 |
| mAP50 | 0.994 | 0.994 |
| mAP50-95 | 0.942 | 0.819 |

Average model inference time was approximately **8.5 ms per image** at 256×256 resolution.

![Training curves](docs/assets/training_curves.png)

## Robustness evaluation

The trained model was evaluated under synthetic visual perturbations.

| Condition | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | Mask Δ |
|---|---:|---:|---:|---:|---:|
| Clean | 0.994 | 0.942 | 0.994 | 0.819 | +0.0 pp |
| Dark | 0.994 | 0.936 | 0.994 | 0.809 | -1.0 pp |
| Blur | 0.992 | 0.920 | 0.992 | 0.830 | +1.0 pp |
| Occlusion | 0.962 | 0.903 | 0.962 | 0.794 | -2.5 pp |

For the occlusion condition, occluded pixels are removed from the ground-truth visible-instance masks before evaluation.

The blur improvement in mask mAP50-95 should be interpreted as small-sample variation rather than a genuine performance gain.

## Project structure

```text
libero-yolo/
├── docs/
│   └── assets/
├── scripts/
│   ├── build_libero_dataset.py
│   ├── build_robustness_sets.py
│   ├── build_toy_dataset.py
│   ├── capture_libero_frame.py
│   ├── evaluate_robustness.py
│   ├── export_first_libero_label.py
│   ├── export_predictions.py
│   ├── perception_cli.py
│   ├── predict_image.py
│   └── validate_yolo_dataset.py
├── .gitignore
└── README.md
```

Generated datasets, experiment runs, model weights, and inference outputs are excluded from Git.

## Environment

The project was tested with:

```text
Ubuntu 22.04
Python 3.12.13
PyTorch 2.11.0+cu128
Torchvision 0.26.0+cu128
Ultralytics 8.4.123
Robosuite 1.4.0
NVIDIA RTX 3060 Laptop GPU
```

Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and its robosuite dependencies before generating simulator data.

For headless rendering:

```bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

## Usage

### 1. Capture and inspect one LIBERO frame

```bash
python scripts/capture_libero_frame.py
python scripts/export_first_libero_label.py
```

### 2. Generate the dataset

```bash
python scripts/build_libero_dataset.py
python scripts/validate_yolo_dataset.py
```

The generated dataset is stored under:

```text
datasets/libero_spatial_task0/
```

### 3. Train YOLO26n-seg

Download or place `yolo26n-seg.pt` in the project root, then run:

```bash
yolo segment train \
  model=yolo26n-seg.pt \
  data=datasets/libero_spatial_task0/data.yaml \
  epochs=100 \
  imgsz=256 \
  batch=8 \
  nbs=8 \
  device=0 \
  workers=4 \
  cache=ram \
  optimizer=AdamW \
  lr0=0.001 \
  seed=42 \
  deterministic=True \
  mosaic=0.0 \
  mixup=0.0 \
  copy_paste=0.0 \
  fliplr=0.0 \
  degrees=5 \
  translate=0.05 \
  scale=0.2 \
  patience=30 \
  project=runs/train \
  name=libero_task0_yolo26n_seg \
  exist_ok=True
```

### 4. Validate the model

```bash
yolo segment val \
  model=runs/train/libero_task0_yolo26n_seg/weights/best.pt \
  data=datasets/libero_spatial_task0/data.yaml \
  imgsz=256 \
  batch=8 \
  device=0 \
  split=val \
  plots=True
```

### 5. Run the perception interface

```bash
python scripts/perception_cli.py \
  --model runs/train/libero_task0_yolo26n_seg/weights/best.pt \
  --source datasets/libero_spatial_task0/images/val \
  --conf 0.35
```

The interface produces:

```text
outputs/perception/
├── images/       # Annotated predictions
├── json/         # Per-image structured detections
└── summary.json
```

Each detection contains:

- semantic class and confidence
- pixel-space bounding box
- pixel-space object center
- normalized object center
- segmentation polygon

These outputs can be consumed by a robotic policy, task planner, ROS2 node, or grasp-selection module.

### 6. Evaluate robustness

```bash
python scripts/build_robustness_sets.py
python scripts/evaluate_robustness.py
```

The evaluation summary is written to:

```text
runs/robustness/summary.md
```

## Threshold selection

A confidence threshold sweep was performed on the validation set.

| Confidence | Predictions | Exact inventory frames | Inventory error |
|---:|---:|---:|---:|
| 0.25 | 82 | 2/10 | 12 |
| 0.35 | 75 | 5/10 | 5 |
| 0.45 | 71 | 4/10 | 7 |
| 0.55 | 63 | 3/10 | 9 |
| 0.65 | 58 | 3/10 | 12 |

`conf=0.35` is used as the default deployment threshold because it produced the lowest total inventory error.

## Limitations

- The current dataset contains only one LIBERO task.
- All images come from a fixed simulated camera and visual domain.
- The dataset contains only 50 initial states.
- Every frame has the same expected semantic inventory.
- Robustness evaluation uses only ten validation images.
- Performance has not yet been evaluated on real-world images or other LIBERO tasks.

Therefore, the reported metrics demonstrate within-task simulator performance rather than general-purpose robotic perception.

## Future work

- Extend dataset generation to all LIBERO benchmark suites.
- Evaluate cross-task and cross-scene generalization.
- Add domain randomization and stronger visual perturbations.
- Integrate the perception output with ROS2.
- Use detected object centers and masks for grasp-point selection.
- Connect the perception module to a VLA policy or task planner.

## Acknowledgements

This project builds on:

- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [robosuite](https://github.com/ARISE-Initiative/robosuite)
- [Ultralytics](https://github.com/ultralytics/ultralytics)
