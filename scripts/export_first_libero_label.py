import json
import shutil
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "outputs" / "libero_frame"
DATASET_ROOT = PROJECT_ROOT / "datasets" / "libero_task0"

RGB_PATH = SOURCE_DIR / "rgb.png"
MASK_PATH = SOURCE_DIR / "instance_ids.npy"

# 实例ID到语义类别的映射
# 两个黑碗属于同一个类别，但仍是两个独立实例
INSTANCE_ID_TO_CLASS = {
    1: "black_bowl",
    2: "black_bowl",
    3: "cookies",
    4: "ramekin",
    5: "plate",
    6: "wooden_cabinet",
    7: "flat_stove",
}

CLASS_NAMES = [
    "black_bowl",
    "cookies",
    "ramekin",
    "plate",
    "wooden_cabinet",
    "flat_stove",
]

CLASS_TO_ID = {
    name: class_id
    for class_id, name in enumerate(CLASS_NAMES)
}


def main():
    image = cv2.imread(str(RGB_PATH))
    segmentation = np.load(MASK_PATH)

    if image is None:
        raise FileNotFoundError(RGB_PATH)

    height, width = segmentation.shape
    label_lines = []
    exported_objects = []

    preview_overlay = image.copy()
    preview_colors = [
        (255, 80, 80),
        (80, 255, 80),
        (80, 80, 255),
        (255, 200, 80),
        (200, 80, 255),
        (255, 80, 200),
    ]

    for instance_id, class_name in INSTANCE_ID_TO_CLASS.items():
        binary_mask = (
            segmentation == instance_id
        ).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            print(f"跳过不可见实例：{instance_id}")
            continue

        # 当前示例使用最大的可见连通区域
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)

        if area < 20:
            print(f"跳过面积过小实例：{instance_id}")
            continue

        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(
            contour,
            epsilon=0.002 * perimeter,
            closed=True,
        ).reshape(-1, 2)

        if len(polygon) < 3:
            continue

        class_id = CLASS_TO_ID[class_name]
        normalized_coordinates = []

        for x, y in polygon:
            normalized_coordinates.extend(
                [
                    f"{x / width:.6f}",
                    f"{y / height:.6f}",
                ]
            )

        label_lines.append(
            f"{class_id} "
            + " ".join(normalized_coordinates)
        )

        exported_objects.append(
            {
                "instance_id": instance_id,
                "class_id": class_id,
                "class_name": class_name,
                "pixel_area": int(
                    np.count_nonzero(binary_mask)
                ),
                "polygon_points": len(polygon),
            }
        )

        color = preview_colors[
            class_id % len(preview_colors)
        ]

        cv2.drawContours(
            preview_overlay,
            [polygon],
            -1,
            color,
            thickness=-1,
        )

    preview = cv2.addWeighted(
        image,
        0.65,
        preview_overlay,
        0.35,
        0,
    )

    for item in exported_objects:
        instance_id = item["instance_id"]
        class_name = item["class_name"]

        ys, xs = np.where(segmentation == instance_id)
        x = int(xs.min())
        y = max(15, int(ys.min()))

        cv2.putText(
            preview,
            class_name,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    image_dir = DATASET_ROOT / "images" / "train"
    label_dir = DATASET_ROOT / "labels" / "train"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        RGB_PATH,
        image_dir / "frame_000000.png",
    )

    label_path = label_dir / "frame_000000.txt"
    label_path.write_text(
        "\n".join(label_lines) + "\n",
        encoding="utf-8",
    )

    yaml_names = "\n".join(
        f"  {class_id}: {name}"
        for class_id, name in enumerate(CLASS_NAMES)
    )

    data_yaml = (
        f"path: {DATASET_ROOT.resolve()}\n"
        "train: images/train\n"
        "val: images/train\n\n"
        "names:\n"
        f"{yaml_names}\n"
    )

    (DATASET_ROOT / "data.yaml").write_text(
        data_yaml,
        encoding="utf-8",
    )

    mapping = {
        "class_names": CLASS_NAMES,
        "instance_id_to_class": {
            str(key): value
            for key, value
            in INSTANCE_ID_TO_CLASS.items()
        },
        "objects": exported_objects,
    }

    (DATASET_ROOT / "mapping.json").write_text(
        json.dumps(
            mapping,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    preview_path = SOURCE_DIR / "yolo_label_preview.jpg"
    cv2.imwrite(str(preview_path), preview)

    print(f"图像尺寸：{width}x{height}")
    print(f"导出实例数：{len(label_lines)}")
    print(f"类别数：{len(CLASS_NAMES)}")
    print(f"标签：{label_path}")
    print(f"预览：{preview_path}")


if __name__ == "__main__":
    main()
