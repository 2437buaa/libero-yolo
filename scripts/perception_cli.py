import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO segmentation inference for LIBERO scenes"
    )
    parser.add_argument("--model", required=True, help="模型权重路径")
    parser.add_argument("--source", required=True, help="图片或图片目录")
    parser.add_argument("--output", default="outputs/perception", help="输出目录")
    parser.add_argument("--conf", type=float, default=0.35, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=256, help="推理尺寸")
    parser.add_argument("--device", default="0", help="CUDA设备或cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    image_dir = output_dir / "images"
    json_dir = output_dir / "json"

    image_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        stream=True,
        verbose=False,
    )

    summary = []

    for result in results:
        source_path = Path(result.path)
        stem = source_path.stem
        height, width = result.orig_shape

        boxes = result.boxes
        polygons = result.masks.xy if result.masks is not None else []

        detections = []

        if boxes is not None:
            for index in range(len(boxes)):
                class_id = int(boxes.cls[index].item())
                confidence = float(boxes.conf[index].item())
                x1, y1, x2, y2 = boxes.xyxy[index].cpu().tolist()

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                polygon = []
                if index < len(polygons):
                    polygon = [
                        [round(float(x), 2), round(float(y), 2)]
                        for x, y in polygons[index]
                    ]

                detections.append(
                    {
                        "id": index,
                        "class_id": class_id,
                        "class_name": result.names[class_id],
                        "confidence": round(confidence, 4),
                        "bbox_xyxy": [
                            round(x1, 2),
                            round(y1, 2),
                            round(x2, 2),
                            round(y2, 2),
                        ],
                        "center_xy": [
                            round(center_x, 2),
                            round(center_y, 2),
                        ],
                        "center_normalized": [
                            round(center_x / width, 6),
                            round(center_y / height, 6),
                        ],
                        "segmentation_polygon": polygon,
                    }
                )

        record = {
            "source": str(source_path.resolve()),
            "model": str(Path(args.model).resolve()),
            "confidence_threshold": args.conf,
            "image_size": {
                "width": width,
                "height": height,
            },
            "number_of_detections": len(detections),
            "detections": detections,
        }

        json_path = json_dir / f"{stem}.json"
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False, indent=2)

        visualization_path = image_dir / f"{stem}.jpg"
        cv2.imwrite(str(visualization_path), result.plot())

        summary.append(
            {
                "source": str(source_path),
                "detections": len(detections),
                "json": str(json_path),
                "visualization": str(visualization_path),
            }
        )

        print(
            f"{source_path.name}: "
            f"{len(detections)} detections -> {json_path}"
        )

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(f"\n推理完成：{output_dir.resolve()}")


if __name__ == "__main__":
    main()
