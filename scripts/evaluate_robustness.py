import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


CONDITIONS = [
    "clean",
    "dark",
    "blur",
    "occlusion",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=(
            "runs/train/"
            "libero_task0_yolo26n_seg/"
            "weights/best.pt"
        ),
    )

    parser.add_argument(
        "--data-root",
        default="datasets/libero_task0_robustness",
    )

    parser.add_argument(
        "--output",
        default="runs/robustness",
    )

    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)

    return parser.parse_args()


def main():
    args = parse_args()

    model_path = Path(args.model).resolve()
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output).resolve()

    output_root.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    rows = []

    for condition in CONDITIONS:
        yaml_path = (
            data_root / f"data_{condition}.yaml"
        )

        print(f"\n===== {condition} =====")

        metrics = model.val(
            data=str(yaml_path),
            imgsz=args.imgsz,
            batch=args.batch,
            device=0,
            split="val",
            plots=False,
            project=str(output_root),
            name=f"val_{condition}",
            exist_ok=True,
            verbose=False,
        )

        values = metrics.results_dict

        rows.append({
            "condition": condition,
            "box_precision": float(
                values["metrics/precision(B)"]
            ),
            "box_recall": float(
                values["metrics/recall(B)"]
            ),
            "box_map50": float(
                values["metrics/mAP50(B)"]
            ),
            "box_map50_95": float(
                values["metrics/mAP50-95(B)"]
            ),
            "mask_precision": float(
                values["metrics/precision(M)"]
            ),
            "mask_recall": float(
                values["metrics/recall(M)"]
            ),
            "mask_map50": float(
                values["metrics/mAP50(M)"]
            ),
            "mask_map50_95": float(
                values["metrics/mAP50-95(M)"]
            ),
        })

    clean_mask_map = rows[0]["mask_map50_95"]

    for row in rows:
        row["mask_map_drop"] = (
            row["mask_map50_95"]
            - clean_mask_map
        )

    csv_path = output_root / "summary.csv"

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    markdown_lines = [
        "# Robustness Evaluation",
        "",
        "| Condition | Box mAP50 | Box mAP50-95 | "
        "Mask mAP50 | Mask mAP50-95 | "
        "Mask Δ (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        markdown_lines.append(
            "| {condition} | {box50:.3f} | "
            "{box95:.3f} | {mask50:.3f} | "
            "{mask95:.3f} | {delta:+.1f} |".format(
                condition=row["condition"],
                box50=row["box_map50"],
                box95=row["box_map50_95"],
                mask50=row["mask_map50"],
                mask95=row["mask_map50_95"],
                delta=row["mask_map_drop"] * 100,
            )
        )

    markdown_lines.extend([
        "",
        "Mask Δ is the change in mask mAP50-95 "
        "relative to the clean validation set.",
        "",
        "Occluded pixels were removed from the "
        "ground-truth visible-instance masks.",
    ])

    markdown_path = output_root / "summary.md"
    markdown_path.write_text(
        "\n".join(markdown_lines) + "\n",
        encoding="utf-8",
    )

    print("\n===== 汇总 =====")

    for line in markdown_lines[2:7]:
        print(line)

    print("\nCSV：", csv_path)
    print("Markdown：", markdown_path)


if __name__ == "__main__":
    main()
