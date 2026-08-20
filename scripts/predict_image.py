import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="bus.jpg", help="图片路径")
    parser.add_argument("--model", default="yolo26n-seg.pt", help="模型路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    args = parser.parse_args()

    model = YOLO(args.model)

    output_dir = Path.cwd() / "runs" / "python"

    results = model.predict(
        source=args.source,
        imgsz=640,
        conf=args.conf,
        device=0,
        save=True,
        project=str(output_dir),
        name="predict",
        exist_ok=True,
    )

    result = results[0]
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        print("没有检测到目标")
        return

    class_ids = boxes.cls.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    coordinates = boxes.xyxy.cpu().tolist()

    print(f"\n检测到 {len(boxes)} 个目标：")

    for index, (class_id, confidence, box) in enumerate(
        zip(class_ids, confidences, coordinates), start=1
    ):
        class_name = result.names[int(class_id)]
        x1, y1, x2, y2 = box

        print(
            f"{index:02d}. "
            f"class={class_name:<10} "
            f"confidence={confidence:.3f} "
            f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
        )

    if result.masks is not None:
        print(f"\n分割掩膜数量：{len(result.masks.data)}")
        print(f"掩膜张量形状：{tuple(result.masks.data.shape)}")

    print(f"\n可视化结果保存在：{result.save_dir}")


if __name__ == "__main__":
    main()
