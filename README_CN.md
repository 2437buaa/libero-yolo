# LIBERO-YOLO

[English](README.md) | 简体中文

面向机器人操作场景的 LIBERO 自动实例分割数据集生成与 YOLO 训练项目。

本项目利用 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 仿真环境提供的实例分割信息，自动生成 YOLO 分割数据集，训练轻量级 YOLO26n-seg 模型，开展模型评估与鲁棒性测试，并为下游机器人系统输出结构化感知结果。

![推理效果](docs/assets/prediction_example.jpg)

## 项目概述

项目包含以下五个主要阶段：

```text
LIBERO 仿真环境
        ↓
RGB 图像与实例 ID 掩膜
        ↓
自动生成 YOLO 多边形分割标签
        ↓
训练并评估 YOLO26n-seg
        ↓
为机器人控制输出结构化 JSON 感知结果
```

当前实验使用 `libero_spatial` 任务集合中的第一个任务：

> 拿起位于盘子和小烤皿之间的黑色碗，并将其放到盘子上。

## 数据集

本项目从 50 个不同的 LIBERO 初始状态中自动生成数据集。

| 数据划分 | 图像数量 | 实例数量 |
|---|---:|---:|
| 训练集 | 40 | 280 |
| 验证集 | 10 | 70 |
| 总计 | 50 | 350 |

数据集包含六个语义类别：

```text
black_bowl
cookies
ramekin
plate
wooden_cabinet
flat_stove
```

场景中的两个黑色碗实例被合并为同一个语义类别。机器人本体、夹爪、安装底座和背景像素不参与训练。

## 自动标注

| LIBERO RGB 图像 | 自动生成的 YOLO 分割标签 |
|---|---|
| ![LIBERO 场景](docs/assets/libero_scene.png) | ![自动标注](docs/assets/auto_label_preview.jpg) |

LIBERO 仿真器能够提供每个像素对应的实例 ID。数据集生成脚本将实例 ID 映射到语义类别，提取物体的可见轮廓，对多边形坐标进行归一化，并生成标准 YOLO 实例分割标签。

这种方式不需要人工逐张绘制掩膜，可以快速生成像素级标注数据。

## 实验结果

模型在 NVIDIA RTX 3060 Laptop GPU 上训练，输入图像分辨率为 256×256，最多训练 100 个 epoch。

| 评价指标 | 目标检测框 | 实例分割掩膜 |
|---|---:|---:|
| Precision | 0.962 | 0.962 |
| Recall | 0.985 | 0.985 |
| mAP50 | 0.994 | 0.994 |
| mAP50-95 | 0.942 | 0.819 |

在 256×256 输入分辨率下，模型单张图像的平均推理时间约为 **8.5 ms**。

![训练曲线](docs/assets/training_curves.png)

## 鲁棒性测试

训练完成后，模型在多种人工视觉扰动条件下进行了测试。

| 测试条件 | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | Mask 变化 |
|---|---:|---:|---:|---:|---:|
| 原始图像 | 0.994 | 0.942 | 0.994 | 0.819 | +0.0 个百分点 |
| 低亮度 | 0.994 | 0.936 | 0.994 | 0.809 | -1.0 个百分点 |
| 高斯模糊 | 0.992 | 0.920 | 0.992 | 0.830 | +1.0 个百分点 |
| 局部遮挡 | 0.962 | 0.903 | 0.962 | 0.794 | -2.5 个百分点 |

对于局部遮挡测试，程序会同步删除真实掩膜中被遮挡区域的像素，从而按照物体的可见区域进行公平评估。

模糊条件下 Mask mAP50-95 出现小幅上升，更可能来自验证集规模较小造成的统计波动，不能据此认为模糊能够提升模型性能。

实验结果表明，模型在当前仿真任务内对亮度下降和轻度模糊较为稳定，而局部遮挡带来的性能下降最明显。

## 项目结构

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
├── README.md
└── README_CN.md
```

自动生成的数据集、实验输出、模型权重和推理结果已通过 `.gitignore` 排除，不会直接提交到 Git 仓库。

## 运行环境

本项目已经在以下环境中完成测试：

```text
Ubuntu 22.04
Python 3.12.13
PyTorch 2.11.0+cu128
Torchvision 0.26.0+cu128
Ultralytics 8.4.123
Robosuite 1.4.0
NVIDIA RTX 3060 Laptop GPU
```

生成仿真数据之前，需要安装 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 及其 robosuite 依赖。

在无显示器环境中运行 MuJoCo 离屏渲染时，需要设置：

```bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

## 使用方法

### 1. 捕获并检查单帧 LIBERO 数据

```bash
python scripts/capture_libero_frame.py
python scripts/export_first_libero_label.py
```

程序将输出：

- RGB 图像
- 实例 ID 掩膜
- 彩色实例分割图
- RGB 与掩膜叠加图
- YOLO 分割标签预览

### 2. 自动生成数据集

```bash
python scripts/build_libero_dataset.py
python scripts/validate_yolo_dataset.py
```

生成的数据集默认保存在：

```text
datasets/libero_spatial_task0/
```

数据集采用标准 YOLO 分割格式：

```text
datasets/libero_spatial_task0/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
├── previews/
└── data.yaml
```

验证脚本会检查：

- 图像和标签是否一一对应
- 类别 ID 是否合法
- 归一化坐标是否位于有效范围
- 多边形是否包含足够的坐标点
- 训练集与验证集是否存在重复图像
- 每个类别的实例数量

### 3. 训练 YOLO26n-seg

下载 `yolo26n-seg.pt` 并将其放在项目根目录，然后运行：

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

这里显式设置 `nbs=8`，使标称批大小与实际批大小一致，避免小数据集训练时因梯度累积过大而导致参数更新次数不足。

### 4. 验证模型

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

验证程序会计算检测框和实例掩膜的 Precision、Recall、mAP50 与 mAP50-95。

### 5. 使用统一感知接口

处理整个验证集：

```bash
python scripts/perception_cli.py \
  --model runs/train/libero_task0_yolo26n_seg/weights/best.pt \
  --source datasets/libero_spatial_task0/images/val \
  --conf 0.35
```

也可以处理单张图像：

```bash
python scripts/perception_cli.py \
  --model runs/train/libero_task0_yolo26n_seg/weights/best.pt \
  --source datasets/libero_spatial_task0/images/val/task00_state005.png
```

推理结果保存在：

```text
outputs/perception/
├── images/       # 带有分割掩膜和检测框的可视化结果
├── json/         # 每张图像对应的结构化感知结果
└── summary.json  # 整体推理摘要
```

每个检测结果包含：

- 语义类别
- 预测置信度
- 像素坐标下的检测框
- 像素坐标下的物体中心
- 归一化物体中心
- 实例分割多边形

这些结构化结果可以继续提供给机器人任务规划器、ROS2 节点、抓取点选择模块或 VLA 策略。

### 6. 运行鲁棒性测试

```bash
python scripts/build_robustness_sets.py
python scripts/evaluate_robustness.py
```

鲁棒性测试结果保存在：

```text
runs/robustness/summary.md
```

## 置信度阈值选择

本项目在验证集上对不同置信度阈值进行了扫描。

| 置信度阈值 | 预测实例总数 | 实例数量完全正确的帧 | 实例数量总误差 |
|---:|---:|---:|---:|
| 0.25 | 82 | 2/10 | 12 |
| 0.35 | 75 | 5/10 | 5 |
| 0.45 | 71 | 4/10 | 7 |
| 0.55 | 63 | 3/10 | 9 |
| 0.65 | 58 | 3/10 | 12 |

验证集真实实例总数为 70。

虽然 `conf=0.45` 的预测总数最接近真实数量，但 `conf=0.35` 获得了最低的实例数量总误差，因此统一感知接口默认采用 `conf=0.35`。

## 项目局限

当前实验仍存在以下局限：

- 数据集只包含一个 LIBERO 任务。
- 所有图像均来自固定的仿真相机和视觉域。
- 数据集仅包含 50 个初始状态。
- 每帧图像具有相同的预期语义类别和实例数量。
- 鲁棒性测试只使用了 10 张验证图像。
- 尚未测试真实世界图像。
- 尚未验证模型在其他 LIBERO 任务和场景中的泛化能力。

因此，当前指标主要说明模型在单个仿真任务内部的感知性能，不能直接代表通用机器人视觉能力。

## 后续计划

- 将数据集生成流程扩展到 LIBERO 的全部任务集合。
- 测试模型在不同任务、场景和相机视角下的泛化性能。
- 加入材质、光照、相机和背景的域随机化。
- 增加更复杂的遮挡、噪声和模糊测试。
- 将结构化感知结果封装为 ROS2 节点。
- 根据目标掩膜和中心位置生成机器人抓取点。
- 将视觉感知模块接入 VLA 策略或任务规划器。
- 测试从仿真环境到真实机器人场景的迁移能力。

## 致谢

本项目基于以下开源项目实现：

- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [robosuite](https://github.com/ARISE-Initiative/robosuite)
- [Ultralytics](https://github.com/ultralytics/ultralytics)
