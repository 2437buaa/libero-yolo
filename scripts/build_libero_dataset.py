import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


CLASS_NAMES = [
    "black_bowl",
    "cookies",
    "ramekin",
    "plate",
    "wooden_cabinet",
    "flat_stove",
]

CLASS_TO_ID = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

INSTANCE_ALIASES = {
    "akita_black_bowl": "black_bowl",
    "glazed_rim_porcelain_ramekin": "ramekin",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--num-states", type=int, default=50)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument(
        "--output",
        default="datasets/libero_spatial_task0",
    )
    return parser.parse_args()


def normalize_instance_name(instance_name):
    base_name = re.sub(r"_\d+$", "", instance_name)
    return INSTANCE_ALIASES.get(base_name, base_name)


def extract_polygon(segmentation, instance_id):
    binary_mask = (
        segmentation == instance_id
    ).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) < 20:
        return None

    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(
        contour,
        epsilon=0.002 * perimeter,
        closed=True,
    ).reshape(-1, 2)

    if len(polygon) < 3:
        return None

    return polygon


def create_labels(segmentation, instance_id_to_class):
    height, width = segmentation.shape
    label_lines = []
    objects = []

    for instance_id, class_name in instance_id_to_class.items():
        polygon = extract_polygon(
            segmentation,
            instance_id,
        )

        if polygon is None:
            continue

        class_id = CLASS_TO_ID[class_name]
        normalized = []

        for x, y in polygon:
            normalized.extend(
                [
                    f"{x / width:.6f}",
                    f"{y / height:.6f}",
                ]
            )

        label_lines.append(
            f"{class_id} " + " ".join(normalized)
        )

        objects.append(
            {
                "instance_id": instance_id,
                "class_id": class_id,
                "class_name": class_name,
                "pixel_area": int(
                    np.count_nonzero(
                        segmentation == instance_id
                    )
                ),
                "polygon_points": len(polygon),
                "polygon": polygon,
            }
        )

    return label_lines, objects


def create_preview(image, objects):
    overlay = image.copy()

    colors = [
        (255, 80, 80),
        (80, 255, 80),
        (80, 80, 255),
        (255, 200, 80),
        (200, 80, 255),
        (255, 80, 200),
    ]

    for item in objects:
        polygon = item["polygon"]
        class_id = item["class_id"]
        color = colors[class_id % len(colors)]

        cv2.drawContours(
            overlay,
            [polygon],
            -1,
            color,
            thickness=-1,
        )

    preview = cv2.addWeighted(
        image,
        0.65,
        overlay,
        0.35,
        0,
    )

    for item in objects:
        polygon = item["polygon"]
        class_name = item["class_name"]
        color = colors[item["class_id"] % len(colors)]

        x = int(polygon[:, 0].min())
        y = max(15, int(polygon[:, 1].min()))

        cv2.putText(
            preview,
            class_name,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )

    return preview


def main():
    args = parse_args()
    output_root = Path(args.output).resolve()

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.suite]()
    task = task_suite.get_task(args.task_id)

    bddl_path = (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )

    init_states = task_suite.get_task_init_states(
        args.task_id
    )

    total_available = len(init_states)
    number_to_use = min(
        args.num_states,
        total_available,
    )

    rng = np.random.default_rng(args.seed)
    shuffled_ids = np.arange(total_available)
    rng.shuffle(shuffled_ids)

    selected_ids = shuffled_ids[:number_to_use]

    validation_count = max(
        1,
        round(number_to_use * args.val_ratio),
    )

    validation_ids = set(
        int(value)
        for value in selected_ids[:validation_count]
    )

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_names="agentview",
        camera_heights=args.resolution,
        camera_widths=args.resolution,
        camera_segmentations="instance",
        renderer="mujoco",
        hard_reset=False,
    )

    manifest_frames = []
    preview_counts = {
        "train": 0,
        "val": 0,
    }

    try:
        env.seed(args.seed)
        env.reset()

        instance_names = list(
            env.env.model.instances_to_ids.keys()
        )

        instance_id_to_class = {}

        print("\n使用的实例：")

        for instance_id, instance_name in enumerate(
            instance_names,
            start=1,
        ):
            class_name = normalize_instance_name(
                instance_name
            )

            if class_name not in CLASS_TO_ID:
                continue

            instance_id_to_class[instance_id] = class_name

            print(
                f"  {instance_id:2d}: "
                f"{instance_name} -> {class_name}"
            )

        action = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            dtype=np.float32,
        )

        for progress, state_id in enumerate(
            sorted(int(x) for x in selected_ids),
            start=1,
        ):
            split = (
                "val"
                if state_id in validation_ids
                else "train"
            )

            env.reset()
            env.set_init_state(init_states[state_id])

            for _ in range(args.settle_steps):
                observation, _, _, _ = env.step(action)

            image = np.asarray(
                observation["agentview_image"]
            )[::-1, ::-1].copy()

            segmentation = np.asarray(
                observation[
                    "agentview_segmentation_instance"
                ]
            ).squeeze()[::-1, ::-1].copy()

            label_lines, objects = create_labels(
                segmentation,
                instance_id_to_class,
            )

            frame_name = (
                f"task{args.task_id:02d}_"
                f"state{state_id:03d}"
            )

            image_dir = (
                output_root / "images" / split
            )
            label_dir = (
                output_root / "labels" / split
            )
            mask_dir = (
                output_root / "masks" / split
            )

            image_dir.mkdir(
                parents=True,
                exist_ok=True,
            )
            label_dir.mkdir(
                parents=True,
                exist_ok=True,
            )
            mask_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            cv2.imwrite(
                str(image_dir / f"{frame_name}.png"),
                cv2.cvtColor(
                    image,
                    cv2.COLOR_RGB2BGR,
                ),
            )

            (label_dir / f"{frame_name}.txt").write_text(
                "\n".join(label_lines) + "\n",
                encoding="utf-8",
            )

            np.save(
                mask_dir / f"{frame_name}.npy",
                segmentation,
            )

            if preview_counts[split] < 3:
                preview_dir = output_root / "previews"
                preview_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                preview = create_preview(
                    cv2.cvtColor(
                        image,
                        cv2.COLOR_RGB2BGR,
                    ),
                    objects,
                )

                cv2.imwrite(
                    str(
                        preview_dir
                        / f"{split}_{frame_name}.jpg"
                    ),
                    preview,
                )

                preview_counts[split] += 1

            manifest_frames.append(
                {
                    "frame": frame_name,
                    "split": split,
                    "init_state_id": state_id,
                    "number_of_objects": len(objects),
                    "objects": [
                        {
                            key: value
                            for key, value in item.items()
                            if key != "polygon"
                        }
                        for item in objects
                    ],
                }
            )

            print(
                f"[{progress:03d}/{number_to_use:03d}] "
                f"state={state_id:03d} "
                f"split={split:<5} "
                f"objects={len(objects)}"
            )

    finally:
        env.close()

    yaml_names = "\n".join(
        f"  {index}: {name}"
        for index, name in enumerate(CLASS_NAMES)
    )

    (output_root / "data.yaml").write_text(
        (
            f"path: {output_root}\n"
            "train: images/train\n"
            "val: images/val\n\n"
            "names:\n"
            f"{yaml_names}\n"
        ),
        encoding="utf-8",
    )

    manifest = {
        "suite": args.suite,
        "task_id": args.task_id,
        "task_name": task.name,
        "language": task.language,
        "resolution": args.resolution,
        "seed": args.seed,
        "classes": CLASS_NAMES,
        "number_of_frames": len(manifest_frames),
        "number_of_train_frames": sum(
            item["split"] == "train"
            for item in manifest_frames
        ),
        "number_of_val_frames": sum(
            item["split"] == "val"
            for item in manifest_frames
        ),
        "frames": manifest_frames,
    }

    (output_root / "manifest.json").write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n数据集生成完成：", output_root)
    print(
        "训练集：",
        manifest["number_of_train_frames"],
    )
    print(
        "验证集：",
        manifest["number_of_val_frames"],
    )


if __name__ == "__main__":
    main()
