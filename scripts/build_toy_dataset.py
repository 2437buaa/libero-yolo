import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = PROJECT_ROOT / "outputs" / "bus_predictions.json"
DATASET_ROOT = PROJECT_ROOT / "datasets" / "toy_bus"


def main():
    with JSON_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    width = data["image_size"]["width"]
    height = data["image_size"]["height"]
    source_image = Path(data["source"])

    # 自定义数据集类别必须从0开始并连续编号
    original_classes = sorted(
        {
            (item["class_id"], item["class_name"])
            for item in data["detections"]
        }
    )

    class_mapping = {
        original_id: new_id
        for new_id, (original_id, _) in enumerate(original_classes)
    }

    label_lines = []

    for detection in data["detections"]:
        polygon = detection["segmentation_polygon"]

        if len(polygon) < 3:
            continue

        new_class_id = class_mapping[detection["class_id"]]
        normalized_points = []

        for x, y in polygon:
            normalized_x = max(0.0, min(1.0, x / width))
            normalized_y = max(0.0, min(1.0, y / height))

            normalized_points.extend(
                [f"{normalized_x:.6f}", f"{normalized_y:.6f}"]
            )

        line = f"{new_class_id} " + " ".join(normalized_points)
        label_lines.append(line)

    for split in ["train", "val"]:
        image_dir = DATASET_ROOT / "images" / split
        label_dir = DATASET_ROOT / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source_image, image_dir / source_image.name)

        label_path = label_dir / f"{source_image.stem}.txt"
        label_path.write_text(
            "\n".join(label_lines) + "\n",
            encoding="utf-8",
        )

    names_lines = "\n".join(
        f"  {new_id}: {class_name}"
        for new_id, (_, class_name) in enumerate(original_classes)
    )

    yaml_content = (
        f"path: {DATASET_ROOT.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        f"{names_lines}\n"
    )

    (DATASET_ROOT / "data.yaml").write_text(
        yaml_content,
        encoding="utf-8",
    )

    mapping_data = {
        str(original_id): {
            "new_class_id": class_mapping[original_id],
            "class_name": class_name,
        }
        for original_id, class_name in original_classes
    }

    (DATASET_ROOT / "class_mapping.json").write_text(
        json.dumps(mapping_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"数据集目录：{DATASET_ROOT}")
    print(f"目标数量：{len(label_lines)}")
    print(f"类别映射：{mapping_data}")


if __name__ == "__main__":
    main()
