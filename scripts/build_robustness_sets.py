import shutil
from pathlib import Path

import cv2
import numpy as np

from build_libero_dataset import CLASS_NAMES, create_labels


SOURCE = Path("datasets/libero_spatial_task0").resolve()
OUTPUT = Path("datasets/libero_task0_robustness").resolve()

INSTANCE_ID_TO_CLASS = {
    1: "black_bowl",
    2: "black_bowl",
    3: "cookies",
    4: "ramekin",
    5: "plate",
    6: "wooden_cabinet",
    7: "flat_stove",
}

CONDITIONS = ["clean", "dark", "blur", "occlusion"]


def add_title(image, title):
    result = image.copy()
    cv2.rectangle(result, (0, 0), (120, 22), (0, 0, 0), -1)
    cv2.putText(
        result,
        title,
        (5, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return result


def main():
    image_paths = sorted(
        (SOURCE / "images" / "val").glob("*.png")
    )

    if not image_paths:
        raise RuntimeError("没有找到验证集图片")

    preview_images = {}

    for index, image_path in enumerate(image_paths):
        stem = image_path.stem
        label_path = SOURCE / "labels" / "val" / f"{stem}.txt"
        mask_path = SOURCE / "masks" / "val" / f"{stem}.npy"

        clean = cv2.imread(str(image_path))
        segmentation = np.load(mask_path)

        dark = np.clip(
            clean.astype(np.float32) * 0.45,
            0,
            255,
        ).astype(np.uint8)

        blur = cv2.GaussianBlur(
            clean,
            (7, 7),
            sigmaX=1.5,
        )

        occlusion = clean.copy()
        occluded_segmentation = segmentation.copy()

        # 每张图轮流遮挡一种小型物体
        target_id = [1, 2, 3, 4, 5][index % 5]
        ys, xs = np.where(segmentation == target_id)

        if len(xs):
            center_x = int(xs.mean())
            center_y = int(ys.mean())
        else:
            center_x = clean.shape[1] // 2
            center_y = clean.shape[0] // 2

        half_size = 16
        x1 = max(0, center_x - half_size)
        y1 = max(0, center_y - half_size)
        x2 = min(clean.shape[1], center_x + half_size)
        y2 = min(clean.shape[0], center_y + half_size)

        cv2.rectangle(
            occlusion,
            (x1, y1),
            (x2 - 1, y2 - 1),
            (96, 96, 96),
            -1,
        )

        # 删除被遮挡区域的实例ID，重新生成可见掩膜标签
        occluded_segmentation[y1:y2, x1:x2] = 0

        occlusion_labels, _ = create_labels(
            occluded_segmentation,
            INSTANCE_ID_TO_CLASS,
        )

        variants = {
            "clean": clean,
            "dark": dark,
            "blur": blur,
            "occlusion": occlusion,
        }

        for condition, image in variants.items():
            image_dir = OUTPUT / "images" / condition
            label_dir = OUTPUT / "labels" / condition

            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)

            cv2.imwrite(
                str(image_dir / image_path.name),
                image,
            )

            output_label = label_dir / f"{stem}.txt"

            if condition == "occlusion":
                output_label.write_text(
                    "\n".join(occlusion_labels) + "\n",
                    encoding="utf-8",
                )
            else:
                shutil.copy2(label_path, output_label)

        if index == 0:
            preview_images = {
                name: add_title(image, name)
                for name, image in variants.items()
            }

    names = "\n".join(
        f"  {index}: {name}"
        for index, name in enumerate(CLASS_NAMES)
    )

    for condition in CONDITIONS:
        yaml_text = (
            f"path: {OUTPUT}\n"
            "train: images/clean\n"
            f"val: images/{condition}\n\n"
            "names:\n"
            f"{names}\n"
        )

        (OUTPUT / f"data_{condition}.yaml").write_text(
            yaml_text,
            encoding="utf-8",
        )

    preview_dir = OUTPUT / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    comparison = cv2.vconcat([
        cv2.hconcat([
            preview_images["clean"],
            preview_images["dark"],
        ]),
        cv2.hconcat([
            preview_images["blur"],
            preview_images["occlusion"],
        ]),
    ])

    preview_path = preview_dir / "comparison.jpg"
    cv2.imwrite(str(preview_path), comparison)

    print("鲁棒性数据集：", OUTPUT)
    print("每种条件图片数：", len(image_paths))
    print("条件：", CONDITIONS)
    print("预览：", preview_path)


if __name__ == "__main__":
    main()
