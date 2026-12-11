import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # before importing torch/ultralytics

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

INITIAL_WEIGHTS = Path(
    "runs/segment/runs_finetune/yolo26n-seg-11/weights/best.pt"
)
SOURCE_IMAGES = Path("people_dataset")
ANNOTATIONS = Path("pseudo_people/labels/holds_wperson_labels.json")
DATASET = Path("people_finetune_dataset_via")


def prepare_people_dataset():
    via_data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    records = sorted(
        via_data["_via_img_metadata"].values(), key=lambda record: record["filename"]
    )
    if not records:
        raise ValueError(f"No image annotations found in {ANNOTATIONS}")

    class_names = {
        region.get("region_attributes", {}).get("class", "climbing holds")
        for record in records
        for region in record.get("regions", [])
    }
    if class_names - {"climbing holds"}:
        raise ValueError(f"Unexpected annotation classes: {sorted(class_names)}")

    random.Random(42).shuffle(records)
    validation_count = max(1, round(len(records) * 0.2))
    splits = {
        "val": records[:validation_count],
        "train": records[validation_count:],
    }
    object_count = 0

    for split, split_records in splits.items():
        for record in split_records:
            image_path = SOURCE_IMAGES / record["filename"]
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"Could not read annotated image: {image_path}")
            height, width = image.shape[:2]
            label_lines = []

            for region in record.get("regions", []):
                shape = region["shape_attributes"]
                if shape.get("name") != "polygon":
                    raise ValueError(f"Unsupported annotation shape in {image_path}")
                x_coords = shape["all_points_x"]
                y_coords = shape["all_points_y"]
                if len(x_coords) != len(y_coords) or len(x_coords) < 3:
                    raise ValueError(f"Invalid polygon annotation in {image_path}")

                class_name = region.get("region_attributes", {}).get(
                    "class", "climbing holds"
                )
                if class_name != "climbing holds":
                    raise ValueError(f"Unexpected class {class_name!r} in {image_path}")

                coordinates = []
                for x_coord, y_coord in zip(x_coords, y_coords):
                    coordinates.extend((
                        min(max(float(x_coord) / width, 0.0), 1.0),
                        min(max(float(y_coord) / height, 0.0), 1.0),
                    ))
                label_lines.append(
                    "0 " + " ".join(f"{coordinate:.6f}" for coordinate in coordinates)
                )

            image_output = DATASET / "images" / split / image_path.name
            label_output = DATASET / "labels" / split / f"{image_path.stem}.txt"
            image_output.parent.mkdir(parents=True, exist_ok=True)
            label_output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, image_output)
            label_output.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            object_count += len(label_lines)

    data_yaml = DATASET / "data.yaml"
    data_yaml.write_text(
        f"path: {DATASET.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: climbing holds\n",
        encoding="utf-8",
    )
    print(
        f"Prepared {len(records)} images and {object_count} holds "
        f"({len(splits['train'])} train, {len(splits['val'])} val)"
    )
    return data_yaml


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="prepare and validate the dataset without starting training",
    )
    args = parser.parse_args()
    data_yaml = prepare_people_dataset()

    if not args.prepare_only:
        model = YOLO(str(INITIAL_WEIGHTS))
        model.train(
            data=str(data_yaml),
            imgsz=800, batch=2, nbs=4,
            mask_ratio=8, workers=2, max_det=500,
            optimizer="AdamW", lr0=0.0005, lrf=0.05, cos_lr=True,
            warmup_epochs=3,
            epochs=50, patience=0,
            # Augmentation
            # color
            hsv_h=0.02, hsv_s=0.5, hsv_v=0.4,
            # geometric
            degrees=5, translate=0.1, scale=0.5, shear=2.0, perspective=0.0005,
            fliplr=0.5, flipud=0.0,
            mosaic=0.5, close_mosaic=15, mixup=0.0,
            erasing=0.3,
            freeze=10,
            device=0, project="runs_finetune", name="yolo26n-seg-people-13", seed=0,
        )
