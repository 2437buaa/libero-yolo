import argparse
import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        required=True,
        help="YOLO data.yaml路径",
    )
    return parser.parse_args()


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def polygon_area(coordinates):
    points = np.asarray(
        coordinates,
        dtype=np.float64,
    ).reshape(-1, 2)

    x = points[:, 0]
    y = points[:, 1]

    return 0.5 * abs(
        np.dot(x, np.roll(y, 1))
        - np.dot(y, np.roll(x, 1))
    )


def get_label_directory(root, relative_image_dir):
    parts = list(Path(relative_image_dir).parts)

    if "images" not in parts:
        raise ValueError(
            f"图像路径中不存在 images："
            f"{relative_image_dir}"
        )

    index = parts.index("images")
    parts[index] = "labels"

    return root.joinpath(*parts)


def validate_split(
    split,
    root,
    relative_image_dir,
    valid_class_ids,
):
    errors = []
    warnings = []
    class_counts = Counter()
    image_hashes = {}

    image_dir = root / relative_image_dir
    label_dir = get_label_directory(
        root,
        relative_image_dir,
    )

    if not image_dir.is_dir():
        return None, [
            f"{split}: 图像目录不存在：{image_dir}"
        ], warnings

    if not label_dir.is_dir():
        return None, [
            f"{split}: 标签目录不存在：{label_dir}"
        ], warnings

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )

    label_paths = sorted(
        label_dir.glob("*.txt")
    )

    images_by_stem = {
        path.stem: path
        for path in image_paths
    }

    labels_by_stem = {
        path.stem: path
        for path in label_paths
    }

    missing_labels = (
        images_by_stem.keys()
        - labels_by_stem.keys()
    )

    orphan_labels = (
        labels_by_stem.keys()
        - images_by_stem.keys()
    )

    for stem in sorted(missing_labels):
        errors.append(
            f"{split}: 图片缺少标签：{stem}"
        )

    for stem in sorted(orphan_labels):
        errors.append(
            f"{split}: 标签缺少图片：{stem}"
        )

    object_count = 0

    for stem in sorted(
        images_by_stem.keys()
        & labels_by_stem.keys()
    ):
        image_path = images_by_stem[stem]
        label_path = labels_by_stem[stem]

        image = cv2.imread(str(image_path))

        if image is None:
            errors.append(
                f"{split}: 图片损坏：{image_path}"
            )
            continue

        height, width = image.shape[:2]

        if height <= 0 or width <= 0:
            errors.append(
                f"{split}: 图片尺寸无效：{image_path}"
            )

        image_hashes.setdefault(
            file_hash(image_path),
            [],
        ).append(image_path)

        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not lines:
            warnings.append(
                f"{split}: 空标签：{label_path}"
            )

        for line_number, line in enumerate(
            lines,
            start=1,
        ):
            values = line.split()

            try:
                class_id = int(values[0])
            except (ValueError, IndexError):
                errors.append(
                    f"{label_path}:{line_number} "
                    "类别ID无效"
                )
                continue

            coordinate_strings = values[1:]

            if len(coordinate_strings) < 6:
                errors.append(
                    f"{label_path}:{line_number} "
                    "轮廓少于3个点"
                )
                continue

            if len(coordinate_strings) % 2 != 0:
                errors.append(
                    f"{label_path}:{line_number} "
                    "坐标数量不是偶数"
                )
                continue

            if class_id not in valid_class_ids:
                errors.append(
                    f"{label_path}:{line_number} "
                    f"类别ID越界：{class_id}"
                )

            try:
                coordinates = [
                    float(value)
                    for value in coordinate_strings
                ]
            except ValueError:
                errors.append(
                    f"{label_path}:{line_number} "
                    "存在非数字坐标"
                )
                continue

            coordinate_array = np.asarray(
                coordinates
            )

            if not np.isfinite(coordinate_array).all():
                errors.append(
                    f"{label_path}:{line_number} "
                    "存在NaN或Inf"
                )

            if (
                (coordinate_array < 0).any()
                or (coordinate_array > 1).any()
            ):
                errors.append(
                    f"{label_path}:{line_number} "
                    "坐标超出[0,1]"
                )

            if polygon_area(coordinates) <= 1e-8:
                errors.append(
                    f"{label_path}:{line_number} "
                    "轮廓面积为0"
                )

            class_counts[class_id] += 1
            object_count += 1

    statistics = {
        "images": len(image_paths),
        "labels": len(label_paths),
        "objects": object_count,
        "class_counts": class_counts,
        "hashes": image_hashes,
    }

    return statistics, errors, warnings


def main():
    args = parse_args()
    yaml_path = Path(args.data).resolve()

    with yaml_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    root = Path(config["path"])

    if not root.is_absolute():
        root = (
            yaml_path.parent / root
        ).resolve()

    names = config["names"]

    if isinstance(names, list):
        class_names = {
            index: name
            for index, name in enumerate(names)
        }
    else:
        class_names = {
            int(class_id): name
            for class_id, name in names.items()
        }

    valid_class_ids = set(class_names)
    all_errors = []
    all_warnings = []
    split_statistics = {}

    for split in ["train", "val"]:
        statistics, errors, warnings = (
            validate_split(
                split,
                root,
                Path(config[split]),
                valid_class_ids,
            )
        )

        split_statistics[split] = statistics
        all_errors.extend(errors)
        all_warnings.extend(warnings)

    train_hashes = set(
        split_statistics["train"]["hashes"]
    )
    val_hashes = set(
        split_statistics["val"]["hashes"]
    )

    duplicate_hashes = (
        train_hashes & val_hashes
    )

    for duplicate_hash in duplicate_hashes:
        train_files = split_statistics[
            "train"
        ]["hashes"][duplicate_hash]

        val_files = split_statistics[
            "val"
        ]["hashes"][duplicate_hash]

        all_errors.append(
            "训练/验证集存在相同图片："
            f"{train_files[0]} <-> {val_files[0]}"
        )

    print(f"数据集：{root}")

    total_class_counts = Counter()

    for split in ["train", "val"]:
        statistics = split_statistics[split]

        print(
            f"{split}: "
            f"images={statistics['images']}, "
            f"labels={statistics['labels']}, "
            f"objects={statistics['objects']}"
        )

        total_class_counts.update(
            statistics["class_counts"]
        )

    print("\n类别统计：")

    for class_id in sorted(class_names):
        print(
            f"  {class_id}: "
            f"{class_names[class_id]} = "
            f"{total_class_counts[class_id]}"
        )

    if all_warnings:
        print("\n警告：")
        for warning in all_warnings:
            print("  -", warning)

    if all_errors:
        print("\n检查失败：")
        for error in all_errors:
            print("  -", error)

        raise SystemExit(1)

    print("\n检查通过：未发现标签错误或数据泄漏")


if __name__ == "__main__":
    main()
