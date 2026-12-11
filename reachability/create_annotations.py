"""Generate and manually correct IK-based reachability labels for people_dataset.

Run from the project root:

    python -m reachability.create_annotations

Click a hold to select it. Press Space (or ``r``) to flip its reachable label,
``n``/Right to save and advance, ``p``/Left to save and go back, ``s`` to save,
or ``q``/Esc to save and quit. Labels are written to CSV in the same format
accepted by ``reachability.grad_boost``; existing corrections are restored.
A second CSV stores raw keypoints/confidences and hold radii for reach.py
comparison (default: ``reachability_reach_comparison.csv``).
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from reachability.grad_boost import FEATURE_NAMES, distances_to_hold
from reachability.inverse_kinematics import ClimbingIK

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = ROOT / "people_dataset"
DEFAULT_HOLD_WEIGHTS = (
    ROOT / "runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt"
)
DEFAULT_POSE_WEIGHTS = ROOT / "yolo11n-pose.pt"
DEFAULT_OUTPUT = ROOT / "reachability_annotations.csv"
DEFAULT_REACH_OUTPUT = ROOT / "reachability_reach_comparison.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WINDOW_NAME = "Reachability annotations"

COLOR_REACHABLE = (40, 190, 40)
COLOR_UNREACHABLE = (40, 40, 220)
COLOR_SELECTED = (0, 220, 255)
COLOR_KEYPOINT = (255, 180, 0)
COLOR_TEXT = (255, 255, 255)
BODY_KEYPOINT_INDICES = tuple(range(5, 17))
SKELETON_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
)


def hold_center(polygon: np.ndarray) -> np.ndarray:
    """Return a polygon centroid, falling back to the vertex mean if degenerate."""
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-6:
        return np.array(
            [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
            dtype=float,
        )
    return contour.reshape(-1, 2).mean(axis=0).astype(float)


def detect_holds(result) -> list[np.ndarray]:
    """Get detected hold polygons, with bounding-box polygons as fallback."""
    if result.masks is not None and result.masks.xy:
        polygons = [
            np.asarray(polygon, dtype=np.float32)
            for polygon in result.masks.xy
            if len(polygon) >= 3
        ]
        if polygons:
            return polygons

    if result.boxes is None:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    return [
        np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        for x1, y1, x2, y2 in boxes
    ]


def detect_pose(
    result, min_confidence: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Select the most confident valid person and return its points and confidences."""
    keypoints = result.keypoints
    if keypoints is None or len(keypoints) == 0:
        return None

    coordinates = keypoints.xy.cpu().numpy()
    confidences = (
        keypoints.conf.cpu().numpy()
        if keypoints.conf is not None
        else np.ones(coordinates.shape[:2], dtype=float)
    )
    person_index = int(np.argmax(confidences.sum(axis=1)))
    body = coordinates[person_index]
    required = slice(5, 17)
    if (
        body.shape != (17, 2)
        or not np.isfinite(body[required]).all()
        or not np.isfinite(confidences[person_index, required]).all()
        or np.any(confidences[person_index, required] < min_confidence)
    ):
        return None
    return body.astype(float), confidences[person_index].astype(float)


def infer_labels(
    keypoints: np.ndarray, centers: np.ndarray, tolerance: float
) -> tuple[list[bool], list[float]]:
    """Initialize a label if either arm's IK solution can reach the hold center."""
    ik = ClimbingIK(keypoints)
    labels: list[bool] = []
    errors: list[float] = []
    for center in centers:
        left = ik.check_reachability(center, side="left", tolerance=tolerance)
        right = ik.check_reachability(center, side="right", tolerance=tolerance)
        labels.append(bool(left["reachable"] or right["reachable"]))
        errors.append(float(min(left["error"], right["error"])))
    return labels, errors


def load_existing_labels(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    """Load prior rows so manual reachable values survive re-running the tool."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"image", "hold_index", "reachable"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"Existing annotation file {path} must have columns "
                f"{', '.join(sorted(required))}"
            )
        return {
            (row["image"], int(row["hold_index"])): row
            for row in reader
        }


def save_annotations(path: Path, rows: dict[tuple[str, int], dict[str, str]]) -> None:
    """Write all generated and manually corrected labels in model-training format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "image",
        "hold_index",
        "hold_x",
        "hold_y",
        "ik_reachable",
        "ik_error",
        *FEATURE_NAMES,
        "reachable",
    )
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: rows[key].get(field, "") for field in fields}
            for key in sorted(rows)
        )
    temporary_path.replace(path)


def save_reach_comparison(
    path: Path, rows: dict[tuple[str, int], dict[str, str]]
) -> None:
    """Save raw pose and hold geometry needed to evaluate reach.py."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keypoint_fields = tuple(
        field
        for index in range(17)
        for field in (f"keypoint_{index}_x", f"keypoint_{index}_y", f"keypoint_{index}_conf")
    )
    fields = (
        "image",
        "hold_index",
        "hold_x",
        "hold_y",
        "hold_radius",
        "reachable",
        *keypoint_fields,
    )
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: rows[key].get(field, "") for field in fields}
            for key in sorted(rows)
        )
    temporary_path.replace(path)


def make_row(
    image_name: str,
    hold_index: int,
    center: np.ndarray,
    keypoints: np.ndarray,
    ik_label: bool,
    ik_error: float,
    label: bool,
) -> dict[str, str]:
    values = distances_to_hold(keypoints, center)
    return {
        "image": image_name,
        "hold_index": str(hold_index),
        "hold_x": f"{center[0]:.3f}",
        "hold_y": f"{center[1]:.3f}",
        "ik_reachable": str(int(ik_label)),
        "ik_error": f"{ik_error:.6f}",
        **{
            feature: f"{value:.6f}"
            for feature, value in zip(FEATURE_NAMES, values)
        },
        "reachable": str(int(label)),
    }


def make_reach_comparison_row(
    image_name: str,
    hold_index: int,
    polygon: np.ndarray,
    keypoints: np.ndarray,
    confidences: np.ndarray,
    label: bool,
) -> dict[str, str]:
    radius = np.sqrt(max(cv2.contourArea(polygon.astype(np.float32)), 1.0) / np.pi)
    center = hold_center(polygon)
    row = {
        "image": image_name,
        "hold_index": str(hold_index),
        "hold_x": f"{center[0]:.3f}",
        "hold_y": f"{center[1]:.3f}",
        "hold_radius": f"{radius:.6f}",
        "reachable": str(int(label)),
    }
    for index in range(17):
        row[f"keypoint_{index}_x"] = f"{keypoints[index, 0]:.6f}"
        row[f"keypoint_{index}_y"] = f"{keypoints[index, 1]:.6f}"
        row[f"keypoint_{index}_conf"] = f"{confidences[index]:.6f}"
    return row


def draw_frame(
    image: np.ndarray,
    polygons: list[np.ndarray],
    labels: list[bool],
    keypoints: np.ndarray | None,
    selected: int,
    image_index: int,
    image_count: int,
    pose_available: bool,
) -> np.ndarray:
    output = image.copy()
    for index, (polygon, label) in enumerate(zip(polygons, labels)):
        color = COLOR_SELECTED if index == selected else (
            COLOR_REACHABLE if label else COLOR_UNREACHABLE
        )
        points = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(output, [points], True, color, 3, cv2.LINE_AA)
        center = np.round(hold_center(polygon)).astype(int)
        cv2.circle(output, tuple(center), 5, color, -1, cv2.LINE_AA)
        cv2.putText(
            output,
            str(index),
            tuple(center + np.array([7, -7])),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if keypoints is not None:
        for start, end in SKELETON_EDGES:
            p1 = tuple(np.round(keypoints[start]).astype(int))
            p2 = tuple(np.round(keypoints[end]).astype(int))
            cv2.line(output, p1, p2, COLOR_KEYPOINT, 2, cv2.LINE_AA)
        for index in BODY_KEYPOINT_INDICES:
            point = tuple(np.round(keypoints[index]).astype(int))
            cv2.circle(output, point, 5, COLOR_KEYPOINT, -1, cv2.LINE_AA)
            cv2.putText(
                output,
                str(index),
                (point[0] + 6, point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                COLOR_TEXT,
                1,
                cv2.LINE_AA,
            )

    status = (
        f"Image {image_index + 1}/{image_count} | "
        f"Hold {selected + 1}/{len(polygons)} | "
        f"Label: {'REACHABLE' if labels[selected] else 'NOTHING'}"
        if polygons
        else f"Image {image_index + 1}/{image_count} | No holds detected"
    )
    cv2.rectangle(output, (0, 0), (output.shape[1], 100), (0, 0, 0), -1)
    cv2.putText(
        output, status, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        COLOR_TEXT, 2, cv2.LINE_AA,
    )
    pose_text = "Pose: OK" if pose_available else "Pose: missing/low confidence"
    cv2.putText(
        output,
        f"{pose_text} | Click: select  Space/R: toggle  N/P: next/previous  S: save  Q: quit",
        (12, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        "Blue lines/dots: body keypoints; numbers are COCO IDs 5-16",
        (12, 83),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        COLOR_KEYPOINT,
        1,
        cv2.LINE_AA,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reach-output",
        type=Path,
        default=DEFAULT_REACH_OUTPUT,
        help="separate CSV containing raw pose/hold geometry for reach.py evaluation",
    )
    parser.add_argument("--hold-weights", type=Path, default=DEFAULT_HOLD_WEIGHTS)
    parser.add_argument("--pose-weights", type=Path, default=DEFAULT_POSE_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--pose-conf", type=float, default=0.3)
    parser.add_argument("--ik-tolerance", type=float, default=5.0)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 or cpu")
    args = parser.parse_args()

    if not args.images.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {args.images}")
    for weights in (args.hold_weights, args.pose_weights):
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights do not exist: {weights}")

    image_paths = sorted(
        path for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No supported images found in {args.images}")

    hold_model = YOLO(str(args.hold_weights))
    pose_model = YOLO(str(args.pose_weights))
    rows = load_existing_labels(args.output)
    reach_rows = load_existing_labels(args.reach_output)
    frame_cache: dict[
        Path,
        tuple[
            np.ndarray,
            list[np.ndarray],
            np.ndarray | None,
            np.ndarray | None,
            list[bool],
            list[float],
        ],
    ] = {}
    image_index = 0
    selected = 0

    def mouse_callback(event, x, y, *_):
        nonlocal selected
        if event != cv2.EVENT_LBUTTONDOWN or image_paths[image_index] not in frame_cache:
            return
        _, polygons, _, _, _, _ = frame_cache[image_paths[image_index]]
        for index, polygon in enumerate(polygons):
            if cv2.pointPolygonTest(
                polygon.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), False
            ) >= 0:
                selected = index
                break

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)
    try:
        while 0 <= image_index < len(image_paths):
            image_path = image_paths[image_index]
            if image_path not in frame_cache:
                image = cv2.imread(str(image_path))
                if image is None:
                    raise OSError(f"Could not read image: {image_path}")
                prediction_options = {
                    "imgsz": args.imgsz,
                    "conf": args.conf,
                    "verbose": False,
                }
                if args.device is not None:
                    prediction_options["device"] = args.device
                hold_result = hold_model.predict(str(image_path), **prediction_options)[0]
                pose_result = pose_model.predict(
                    str(image_path),
                    imgsz=args.imgsz,
                    conf=args.pose_conf,
                    verbose=False,
                    **({"device": args.device} if args.device is not None else {}),
                )[0]
                polygons = detect_holds(hold_result)
                pose_data = detect_pose(pose_result, args.pose_conf)
                keypoints = pose_data[0] if pose_data is not None else None
                confidences = pose_data[1] if pose_data is not None else None
                centers = np.array([hold_center(poly) for poly in polygons], dtype=float)
                if keypoints is not None and len(centers):
                    auto_labels, errors = infer_labels(
                        keypoints, centers, args.ik_tolerance
                    )
                else:
                    auto_labels = [False] * len(polygons)
                    errors = [float("nan")] * len(polygons)

                labels = []
                for hold_index, (center, ik_label, error) in enumerate(
                    zip(centers, auto_labels, errors)
                ):
                    previous = rows.get((image_path.name, hold_index))
                    label = (
                        previous["reachable"].strip().lower() in {"1", "true"}
                        if previous is not None
                        else ik_label
                    )
                    labels.append(label)
                    if keypoints is not None:
                        rows[(image_path.name, hold_index)] = make_row(
                            image_path.name,
                            hold_index,
                            center,
                            keypoints,
                            ik_label,
                            error,
                            label,
                        )
                        assert confidences is not None
                        reach_rows[(image_path.name, hold_index)] = (
                            make_reach_comparison_row(
                                image_path.name,
                                hold_index,
                                polygons[hold_index],
                                keypoints,
                                confidences,
                                label,
                            )
                        )
                frame_cache[image_path] = (
                    image, polygons, keypoints, confidences, labels, errors
                )
                selected = min(selected, max(len(polygons) - 1, 0))

            image, polygons, keypoints, _, labels, _ = frame_cache[image_path]
            shown = draw_frame(
                image,
                polygons,
                labels,
                keypoints,
                selected,
                image_index,
                len(image_paths),
                keypoints is not None,
            )
            cv2.imshow(WINDOW_NAME, shown)
            key = cv2.waitKeyEx(30)

            if key in (ord("q"), 27):
                save_annotations(args.output, rows)
                save_reach_comparison(args.reach_output, reach_rows)
                break
            if key in (ord("s"),):
                save_annotations(args.output, rows)
                save_reach_comparison(args.reach_output, reach_rows)
            elif key in (ord("r"), ord(" ")):
                if labels and keypoints is not None:
                    labels[selected] = not labels[selected]
                    row_key = (image_path.name, selected)
                    if row_key in rows:
                        rows[row_key]["reachable"] = str(int(labels[selected]))
                    if row_key in reach_rows:
                        reach_rows[row_key]["reachable"] = str(int(labels[selected]))
                    save_annotations(args.output, rows)
                    save_reach_comparison(args.reach_output, reach_rows)
            elif key in (ord("n"), 83, 65363, 2555904):
                save_annotations(args.output, rows)
                save_reach_comparison(args.reach_output, reach_rows)
                image_index = min(image_index + 1, len(image_paths) - 1)
                selected = 0
            elif key in (ord("p"), 81, 65361, 2424832):
                save_annotations(args.output, rows)
                save_reach_comparison(args.reach_output, reach_rows)
                image_index = max(image_index - 1, 0)
                selected = 0
            elif key in (ord("]"),):
                if labels:
                    selected = (selected + 1) % len(labels)
            elif key in (ord("["),):
                if labels:
                    selected = (selected - 1) % len(labels)
    finally:
        cv2.destroyAllWindows()

    print(f"Saved {len(rows)} hold annotations to {args.output}")
    print(f"Saved {len(reach_rows)} reach.py comparison rows to {args.reach_output}")


if __name__ == "__main__":
    main()