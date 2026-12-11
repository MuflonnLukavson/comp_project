#!/usr/bin/env python3
"""Evaluate route clustering against route_id polygons in a VIA JSON export.

Example:
    python evaluate_route_clustering.py annotations.json path/to/images

    /home/lucky/venvs/holds/bin/python evaluate_route_clustering.py ~/ru_erasmus/data/comp/project/data/annotations/bh-annotation.json ~/ru_erasmus/data/comp/project/data/images/ --csv route-clustering-results.csv

"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
)

from group_routes import group_holds_by_color_and_position, hold_color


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


def color_only_kmeans(image, polygons, n_clusters):
    """Cluster polygons by the existing HSV color features, without position."""
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    features = []
    valid_indices = []

    for index, polygon in enumerate(polygons):
        color = hold_color(hsv_image, polygon)
        if color is None:
            continue

        hue, saturation, value = color
        if hue < 0:
            hue_x = hue_y = saturation_term = 0.0
            achromatic_offset = 45.0
        else:
            angle = hue * (2 * np.pi / 180)
            saturation_fraction = saturation / 255.0
            hue_x = 40 * saturation_fraction * np.cos(angle)
            hue_y = 40 * saturation_fraction * np.sin(angle)
            saturation_term = 0.15 * saturation
            achromatic_offset = 0.0

        features.append(
            [
                hue_x,
                hue_y,
                saturation_term,
                0.08 * value,
                achromatic_offset,
            ]
        )
        valid_indices.append(index)

    labels = np.full(len(polygons), -1, dtype=int)
    if len(features) >= n_clusters:
        labels[valid_indices] = KMeans(
            n_clusters=n_clusters,
            n_init=10,
            random_state=0,
        ).fit_predict(np.asarray(features, dtype=np.float32))
    return labels


def compute_metrics(true_labels, predicted_labels):
    return {
        "grouped_coverage": float(np.mean(predicted_labels >= 0)),
        "ari": float(adjusted_rand_score(true_labels, predicted_labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, predicted_labels)),
        "homogeneity": float(homogeneity_score(true_labels, predicted_labels)),
        "completeness": float(completeness_score(true_labels, predicted_labels)),
    }


def evaluate_image(image, regions, algorithm):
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
    if algorithm == "kmeans":
        predicted_labels = color_only_kmeans(
            image,
            [polygons[index] for index in labeled_indices],
            n_clusters=route_count,
        )
    else:
        _, predicted = group_holds_by_color_and_position(
            image, polygons, algorithm=algorithm
        )
        predicted_labels = predicted[labeled_indices]
    return {
        "route_labeled_holds": len(true_labels),
        "routes": route_count,
        **compute_metrics(true_labels, predicted_labels),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate group_routes clustering using VIA route_id annotations."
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
        "--algorithm",
        choices=("kmeans", "dbscan", "agglomerative"),
        default="dbscan",
        help="clustering algorithm to evaluate (default: dbscan)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="optional path to save per-image metrics as CSV",
    )
    args = parser.parse_args()

    if not args.annotations.is_file():
        raise FileNotFoundError(f"VIA annotations not found: {args.annotations}")
    if not args.images_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {args.images_dir}")

    via_data = json.loads(args.annotations.read_text(encoding="utf-8"))
    metadata = via_data.get("_via_img_metadata")
    if not isinstance(metadata, dict):
        raise ValueError(
            f"{args.annotations} is not a VIA export with _via_img_metadata"
        )

    image_index = build_image_index(args.images_dir)
    results = []
    evaluation_times = []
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

        started = time.perf_counter()
        metrics = evaluate_image(image, regions, algorithm=args.algorithm)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if metrics is not None:
            results.append(
                {"image": filename, "evaluation_time_ms": elapsed_ms, **metrics}
            )
            evaluation_times.append(elapsed_ms)

    if missing_images:
        print(f"Route-annotated images not found: {len(missing_images)}")
        for filename in missing_images:
            print(f"  {filename}")
    if invalid_images:
        print(f"Unreadable or invalid annotation images: {len(invalid_images)}")
        for filename in invalid_images:
            print(f"  {filename}")
    if not results:
        raise ValueError(
            "No route-annotated images could be evaluated. Check the VIA JSON "
            "and images directory."
        )

    method_names = {
        "kmeans": "KMeans (color only; oracle K)",
        "dbscan": "DBSCAN (color + position)",
        "agglomerative": "Agglomerative (color + position)",
    }
    method = method_names[args.algorithm]
    if args.algorithm == "kmeans":
        print(
            "\nKMeans uses K equal to the ground-truth route count per image "
            "(oracle K)."
        )
    print(f"\nClustering algorithm: {method}")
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
            "algorithm",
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
                writer.writerow(
                    {
                        "image": row["image"],
                        "algorithm": method,
                        **row,
                    }
                )
        print(f"\nSaved per-image metrics to {args.csv}")


if __name__ == "__main__":
    main()
