import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="bus.jpg")
    parser.add_argument("--model", default="yolo26n-seg.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--output",
        default="outputs/bus_predictions.json",
    )
    args = parser.parse_args()

    model = YOLO(args.model)

    result = model.predict(
        source=args.source,
        imgsz=640,
        conf=args.conf,
        device=0,
        verbose=False,
    )[0]

    height, width = result.orig_shape
    boxes = result.boxes

    polygons = []
    if result.masks is not None:
        polygons = result.masks.xy

    detections = []

    if boxes is not None:
        class_ids = boxes.cls.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        for index, (class_id, confidence, box) in enumerate(
            zip(class_ids, confidences, coordinates)
        ):
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            polygon = []
            if index < len(polygons):
                polygon = polygons[index].round(2).tolist()

            detections.append(
                {
                    "id": index,
                    "class_id": int(class_id),
                    "class_name": result.names[int(class_id)],
                    "confidence": round(float(confidence), 4),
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

    data = {
        "source": str(Path(args.source).resolve()),
        "model": args.model,
        "image_size": {
            "width": width,
            "height": height,
        },
        "number_of_detections": len(detections),
        "detections": detections,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    print(f"检测到 {len(detections)} 个目标")
    print(f"JSON 已保存到：{output_path.resolve()}")


if __name__ == "__main__":
    main()
