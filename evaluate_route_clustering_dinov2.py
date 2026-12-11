#!/usr/bin/env python3
"""Evaluate DINOv2 + color + position route clustering against VIA route_id labels.

The VIA polygons are used directly as hold masks for DINOv2 embedding extraction.
No YOLO model is needed for this evaluation script.

Usage:
    python evaluate_route_clustering_dinov2.py annotations.json path/to/images

Optional:
    python evaluate_route_clustering_dinov2.py annotations.json path/to/images \
        --csv results.csv --distance-threshold 0.24 --device cuda
    python evaluate_route_clustering_dinov2.py annotations.json path/to/images \
        --color-only

Keep this file and group_routes_dinov2.py in the same directory.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
)

import group_routes_dinov2 as dino


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_image_index(images_dir):
    index = {}
    for path in images_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(path.name, []).append(path)
    return index


def find_image(filename, images_dir, image_index):
    direct_path = images_dir / filename
    if direct_path.is_file():
        return direct_path

    matches = image_index.get(Path(filename).name, [])
    if len(matches) > 1:
        raise ValueError(
            f"Multiple images named {Path(filename).name!r} under {images_dir}; "
            "use an image root that resolves the annotation filenames uniquely"
        )
    return matches[0] if matches else None


def polygon_from_region(region):
    shape = region.get("shape_attributes", {})
    if shape.get("name") != "polygon":
        return None

    x_coords = shape.get("all_points_x", [])
    y_coords = shape.get("all_points_y", [])
    if len(x_coords) != len(y_coords) or len(x_coords) < 3:
        return None

    polygon = np.asarray(list(zip(x_coords, y_coords)), dtype=np.float32)
    return polygon if np.isfinite(polygon).all() else None


def route_id_from_region(region):
    value = region.get("region_attributes", {}).get("route_id")
    if value is None or not str(value).strip():
        return None
    return str(value).strip()


def compute_metrics(true_labels, predicted_labels):
    return {
        "grouped_coverage": float(np.mean(predicted_labels >= 0)),
        "ari": float(adjusted_rand_score(true_labels, predicted_labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, predicted_labels)),
        "homogeneity": float(homogeneity_score(true_labels, predicted_labels)),
        "completeness": float(completeness_score(true_labels, predicted_labels)),
    }


def evaluate_image(
    image, regions, model, device, use_dino=True, use_spatial=True
):
    """Cluster all annotated polygons, then score the route-labeled subset.

    Polygons without route_id are still included in clustering, if present,
    because they may provide useful visual/spatial context. Only polygons
    carrying route_id contribute to the evaluation metrics.
    """
    polygons = []
    route_ids = []
    labeled_indices = []

    for region in regions:
        polygon = polygon_from_region(region)
        if polygon is None:
            continue

        polygon_index = len(polygons)
        polygons.append(polygon)

        route_id = route_id_from_region(region)
        if route_id is not None:
            labeled_indices.append(polygon_index)
            route_ids.append(route_id)

    if not labeled_indices:
        return None

    true_labels = np.asarray(route_ids)
    route_count = len(np.unique(true_labels))

    predicted_all = dino.group_holds(
        image,
        polygons,
        model,
        device,
        use_dino=use_dino,
        use_spatial=use_spatial,
    )
    predicted_labeled = predicted_all[labeled_indices]

    return {
        "route_labeled_holds": len(true_labels),
        "routes": route_count,
        **compute_metrics(true_labels, predicted_labeled),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DINOv2 route clustering using VIA route_id annotations."
    )
    parser.add_argument(
        "annotations",
        type=Path,
        help="VIA JSON export containing _via_img_metadata and region route_id values",
    )
    parser.add_argument(
        "images_dir",
        type=Path,
        help="root directory containing the images referenced by the VIA export",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="optional path to save per-image metrics as CSV",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="DINOv2 device, e.g. cuda or cpu (default: automatic)",
    )
    parser.add_argument(
        "--no-dino",
        action="store_true",
        help="evaluate color and spatial clustering without loading DINOv2",
    )
    parser.add_argument(
        "--color-only",
        action="store_true",
        help="evaluate using HSV color only, without DINOv2 or spatial features",
    )
    parser.add_argument(
        "--algorithm",
        choices=("agglomerative", "hdbscan"),
        default=dino.CLUSTERING_ALGORITHM,
        help="clustering algorithm (default: agglomerative)",
    )
    parser.add_argument(
        "--distance-threshold",
        "--eps",
        dest="distance_threshold",
        type=float,
        default=None,
        help=(
            "agglomerative distance threshold; --eps is a backward-compatible "
            f"alias (default: {dino.AGGLOMERATIVE_DISTANCE_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=None,
        help=(
            "minimum HDBSCAN cluster size and minimum retained group size "
            f"(default: {dino.MIN_GROUP_SIZE})"
        ),
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="HDBSCAN core-point density (default: min-group-size)",
    )
    args = parser.parse_args()

    if not args.annotations.is_file():
        raise FileNotFoundError(f"VIA annotations not found: {args.annotations}")
    if not args.images_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {args.images_dir}")
    if args.min_group_size is not None and args.min_group_size < 2:
        parser.error("--min-group-size must be at least 2")
    if args.min_samples is not None and args.min_samples < 1:
        parser.error("--min-samples must be at least 1")
    if args.algorithm == "agglomerative" and args.distance_threshold is not None:
        if args.distance_threshold <= 0:
            parser.error("--distance-threshold must be greater than 0")

    # Override the imported DINOv2 clustering configuration from CLI arguments.
    dino.CLUSTERING_ALGORITHM = args.algorithm
    if args.distance_threshold is not None:
        dino.AGGLOMERATIVE_DISTANCE_THRESHOLD = args.distance_threshold
    if args.min_group_size is not None:
        dino.MIN_GROUP_SIZE = args.min_group_size
    dino.HDBSCAN_MIN_SAMPLES = args.min_samples

    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")

    via_data = json.loads(args.annotations.read_text(encoding="utf-8"))
    metadata = via_data.get("_via_img_metadata")
    if not isinstance(metadata, dict):
        raise ValueError(
            f"{args.annotations} is not a VIA export with _via_img_metadata"
        )

    image_index = build_image_index(args.images_dir)
    records_to_process = []
    missing_images = []
    invalid_images = []

    for record in metadata.values():
        regions = record.get("regions", [])
        if not any(route_id_from_region(region) is not None for region in regions):
            continue

        filename = record.get("filename")
        if not filename:
            invalid_images.append("<missing filename>")
            continue

        image_path = find_image(filename, args.images_dir, image_index)
        if image_path is None:
            missing_images.append(filename)
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            invalid_images.append(str(image_path))
            continue

        records_to_process.append((filename, image, regions))

    if missing_images:
        print(f"Route-annotated images not found: {len(missing_images)}")
        for filename in missing_images:
            print(f"  {filename}")
    if invalid_images:
        print(f"Unreadable or invalid annotation images: {len(invalid_images)}")
        for filename in invalid_images:
            print(f"  {filename}")
    if not records_to_process:
        raise ValueError(
            "No route-annotated images could be evaluated. Check the VIA JSON "
            "and images directory."
        )

    model = None
    use_dino = not (args.no_dino or args.color_only)
    if not use_dino:
        if args.color_only:
            print("Using HSV color features only.")
        else:
            print("Using color and spatial features only.")
    else:
        # Load DINOv2 once and reuse it for every image.
        print(f"Using device: {device}")
        model = dino.load_dinov2(device)

    results = []
    evaluation_times = []
    for index, (filename, image, regions) in enumerate(records_to_process, start=1):
        print(f"[{index}/{len(records_to_process)}] Evaluating {filename} ...")
        started = time.perf_counter()
        metrics = evaluate_image(
            image,
            regions,
            model,
            device,
            use_dino=use_dino,
            use_spatial=not args.color_only,
        )
        elapsed = time.perf_counter() - started
        if metrics is not None:
            elapsed_ms = elapsed * 1000
            results.append(
                {"image": filename, "evaluation_time_ms": elapsed_ms, **metrics}
            )
            evaluation_times.append(elapsed_ms)

    if not results:
        raise ValueError("No images contained valid route_id polygons.")

    feature_method = (
        "HSV color only"
        if args.color_only
        else (
            "HSV color + spatial distance"
            if args.no_dino
            else "DINOv2 + HSV color + spatial distance"
        )
    )
    method = f"{args.algorithm.upper()}, {feature_method} "
    if args.algorithm == "agglomerative":
        method += (
            f"(linkage=complete, "
            f"distance_threshold={dino.AGGLOMERATIVE_DISTANCE_THRESHOLD:g}, "
        )
    else:
        method += (
            f"(min_cluster_size={dino.MIN_GROUP_SIZE}, "
            f"min_samples={dino.HDBSCAN_MIN_SAMPLES or dino.MIN_GROUP_SIZE}, "
        )
    method += f"color={dino.COLOR_WEIGHT:g}, "
    if use_dino:
        method += f"dino={dino.DINO_WEIGHT:g}, "
    spatial_weight = 0.0 if args.color_only else dino.SPATIAL_WEIGHT
    method += f"spatial={spatial_weight:g})"

    print(f"\nClustering method: {method}")
    print(
        f"{'Image':40} {'Time (ms)':>10} {'Holds':>7} {'Routes':>7} {'Coverage':>10} "
        f"{'ARI':>8} {'NMI':>8} {'Homog.':>8} {'Compl.':>8}"
    )
    for row in results:
        scores = [
            f"{row[key]:.3f}"
            for key in ("ari", "nmi", "homogeneity", "completeness")
        ]
        print(
            f"{row['image'][:40]:40} {row['evaluation_time_ms']:10.2f} "
            f"{row['route_labeled_holds']:7d} "
            f"{row['routes']:7d} {row['grouped_coverage']:9.1%} "
            f"{scores[0]:>8} {scores[1]:>8} {scores[2]:>8} {scores[3]:>8}"
        )

    print(
        f"\nEvaluation time: {sum(evaluation_times):.2f} ms total, "
        f"{np.mean(evaluation_times):.2f} ms/image average"
    )
    print(f"\nMacro average over {len(results)} route-annotated images:")
    for metric, label in (
        ("ari", "Adjusted Rand index"),
        ("nmi", "Normalized mutual information"),
        ("homogeneity", "Homogeneity"),
        ("completeness", "Completeness"),
        ("grouped_coverage", "Grouped route-hold coverage"),
    ):
        mean_score = np.mean([row[metric] for row in results])
        print(f"  {label}: {mean_score:.3f}")

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        columns = [
            "image",
            "method",
            "evaluation_time_ms",
            "route_labeled_holds",
            "routes",
            "grouped_coverage",
            "ari",
            "nmi",
            "homogeneity",
            "completeness",
        ]
        with args.csv.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=columns)
            writer.writeheader()
            for row in results:
                writer.writerow({"method": method, **row})
        print(f"\nSaved per-image metrics to {args.csv}")


if __name__ == "__main__":
    main()
