import json
from pathlib import Path

import numpy as np
from PIL import Image

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "libero_frame"


def colorize_segmentation(segmentation):
    ids = np.unique(segmentation)
    rng = np.random.default_rng(42)

    colors = {}
    color_image = np.zeros(
        (*segmentation.shape, 3),
        dtype=np.uint8,
    )

    for instance_id in ids:
        if instance_id < 0:
            color = np.array([0, 0, 0], dtype=np.uint8)
        else:
            color = rng.integers(40, 256, size=3, dtype=np.uint8)

        colors[int(instance_id)] = color.tolist()
        color_image[segmentation == instance_id] = color

    return color_image, colors


def main():
    suite_name = "libero_spatial"
    task_id = 0
    init_state_id = 0
    camera_name = "agentview"
    resolution = 256

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite_name]()
    task = task_suite.get_task(task_id)

    bddl_path = (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )

    print("任务名称：", task.name)
    print("语言指令：", task.language)
    print("BDDL文件：", bddl_path)

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_names=camera_name,
        camera_heights=resolution,
        camera_widths=resolution,
        camera_segmentations="instance",
        renderer="mujoco",
    )

    try:
        env.seed(0)
        env.reset()

        init_states = task_suite.get_task_init_states(task_id)
        env.set_init_state(init_states[init_state_id])

        # 等待仿真场景稳定
        action = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            dtype=np.float32,
        )

        for _ in range(10):
            observation, _, _, _ = env.step(action)

        print("\n包含图像或分割信息的 observation 键：")
        for key in observation:
            if "image" in key or "segmentation" in key:
                value = np.asarray(observation[key])
                print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

        rgb = np.asarray(
            observation[f"{camera_name}_image"]
        )

        segmentation = np.asarray(
            observation[f"{camera_name}_segmentation_instance"]
        ).squeeze()

        # LIBERO相机观测需要旋转180度用于正常显示；
        # RGB和标签必须进行完全相同的变换。
        rgb = rgb[::-1, ::-1].copy()
        segmentation = segmentation[::-1, ::-1].copy()

        color_mask, colors = colorize_segmentation(segmentation)

        overlay = (
            0.6 * rgb.astype(np.float32)
            + 0.4 * color_mask.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        Image.fromarray(rgb).save(OUTPUT_DIR / "rgb.png")
        Image.fromarray(color_mask).save(
            OUTPUT_DIR / "instance_color.png"
        )
        Image.fromarray(overlay).save(OUTPUT_DIR / "overlay.png")

        # NPY能够无损保存每个像素的原始实例ID
        np.save(OUTPUT_DIR / "instance_ids.npy", segmentation)

        unique_ids, pixel_counts = np.unique(
            segmentation,
            return_counts=True,
        )

        metadata = {
            "suite": suite_name,
            "task_id": task_id,
            "task_name": task.name,
            "language": task.language,
            "init_state_id": init_state_id,
            "camera": camera_name,
            "resolution": resolution,
            "instance_ids": [
                {
                    "id": int(instance_id),
                    "pixels": int(pixel_count),
                    "color": colors[int(instance_id)],
                }
                for instance_id, pixel_count
                in zip(unique_ids, pixel_counts)
            ],
        }

        with (OUTPUT_DIR / "metadata.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)

        instance_names = list(
            env.env.model.instances_to_ids.keys()
        )

        print("\n实例ID → 实例名称：")
        for instance_id in unique_ids:
            instance_id = int(instance_id)

            if instance_id == 0:
                instance_name = "background"
            else:
                instance_name = instance_names[instance_id - 1]

            print(
                f"  {instance_id:2d} → {instance_name}"
            )
        print("\n实例ID：", unique_ids.tolist())
        print("RGB：", OUTPUT_DIR / "rgb.png")
        print("彩色掩膜：", OUTPUT_DIR / "instance_color.png")
        print("叠加图：", OUTPUT_DIR / "overlay.png")
        print("原始ID：", OUTPUT_DIR / "instance_ids.npy")

    finally:
        env.close()


if __name__ == "__main__":
    main()
