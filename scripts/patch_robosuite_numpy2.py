"""Patch robosuite 1.4.0 segmentation rendering for NumPy 2.x."""

import importlib.util
import shutil
from pathlib import Path


def main():
    spec = importlib.util.find_spec("robosuite")

    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("robosuite is not installed.")

    package_dir = Path(next(iter(spec.submodule_search_locations)))
    target = package_dir / "utils" / "binding_utils.py"

    if not target.exists():
        raise FileNotFoundError(f"Cannot find: {target}")

    source = target.read_text(encoding="utf-8")

    old_code = (
        "            seg_img = rgb_img[:, :, 0] + "
        "rgb_img[:, :, 1] * (2**8) + "
        "rgb_img[:, :, 2] * (2**16)"
    )

    new_code = (
        "            rgb_img = rgb_img.astype(np.int32)\n"
        "            seg_img = rgb_img[:, :, 0] + "
        "rgb_img[:, :, 1] * (2**8) + "
        "rgb_img[:, :, 2] * (2**16)"
    )

    if "rgb_img = rgb_img.astype(np.int32)" in source:
        print(f"补丁已经存在：{target}")
        return

    if old_code not in source:
        raise RuntimeError(
            "没有找到预期代码。当前 robosuite 版本可能不同，"
            "请不要自动修改该文件。"
        )

    backup = target.with_suffix(".py.numpy2-backup")

    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"已创建备份：{backup}")

    target.write_text(source.replace(old_code, new_code, 1), encoding="utf-8")

    print(f"补丁安装成功：{target}")
    print("robosuite 分割图像计算现在会先转换为 int32。")


if __name__ == "__main__":
    main()
