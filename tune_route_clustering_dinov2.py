#!/usr/bin/env python3
"""Randomly tune DINOv2 route-clustering parameters against VIA annotations.

Example:
    python tune_route_clustering_dinov2.py \
        ~/ru_erasmus/data/comp/project/data/annotations/bh-annotation.json \
        ~/ru_erasmus/data/comp/project/data/images/ \
        --trials 100 --seed 42 \
        --results-csv dinov2-tuning-results.csv \
        --best-json dinov2-best-params.json

    Add --algorithm hdbscan to tune HDBSCAN instead of agglomerative clustering.

The default search ranges are distance threshold [0.1, 0.8], color/dino/spatial
weights [0, 2], minimum group size [2, 10], and HDBSCAN min_samples [1, 10].
DINOv2 embeddings are extracted once and reused for all trials.
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np

import evaluate_route_clustering_dinov2 as evaluator
import group_routes_dinov2 as dino


METRICS = (
    "ari",
    "nmi",
    "homogeneity",
    "completeness",
    "grouped_coverage",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Randomly tune DINOv2 route-clustering parameters."
    )
    parser.add_argument("annotations", type=Path, help="VIA annotations JSON")
    parser.add_argument("images_dir", type=Path, help="image root directory")
    parser.add_argument("--trials", type=int, default=100, help="number of trials")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--algorithm",
        choices=("agglomerative", "hdbscan"),
        default="agglomerative",
        help="clustering algorithm to tune (default: agglomerative)",
    )
    parser.add_argument(
        "--metric",
        choices=METRICS,
        default="ari",
        help="macro-average metric to maximize (default: ari)",
    )
    parser.add_argument("--device", default=None, help="DINOv2 device, e.g. cuda or cpu")
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=Path("dinov2-tuning-results.csv"),
        help="path for per-trial metrics CSV",
    )
    parser.add_argument(
        "--best-json",
        type=Path,
        default=Path("dinov2-best-params.json"),
        help="path for best parameters and score JSON",
    )
    parser.add_argument(
        "--distance-threshold-range",
        "--eps-range",
        dest="distance_threshold_range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(0.1, 0.8),
        help=(
            "uniform sampling range for agglomerative distance threshold "
            "(--eps-range is a backward-compatible alias)"
        ),
    )
    parser.add_argument(
        "--color-weight-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(0.0, 2.0),
        help="uniform sampling range for color weight",
    )
    parser.add_argument(
        "--dino-weight-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(0.0, 0.0),
        help="uniform sampling range for DINOv2 weight",
    )
    parser.add_argument(
        "--spatial-weight-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(0.0, 2.0),
        help="uniform sampling range for spatial weight",
    )
    parser.add_argument(
        "--min-group-size-range",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(2, 10),
        help="inclusive integer range for minimum retained cluster size",
    )
    parser.add_argument(
        "--min-samples-range",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(1, 10),
        help="inclusive integer search range for HDBSCAN min_samples",
    )
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1")
    ranges_to_validate = [
        "color_weight_range",
        "dino_weight_range",
        "spatial_weight_range",
    ]
    if args.algorithm == "agglomerative":
        ranges_to_validate.append("distance_threshold_range")
    for name in ranges_to_validate:
        lower, upper = getattr(args, name)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
            parser.error(f"--{name.replace('_', '-')} must be finite and MIN <= MAX")
    if (
        args.algorithm == "agglomerative"
        and args.distance_threshold_range[0] <= 0
    ):
        parser.error("--distance-threshold-range values must be greater than 0")
    if any(
        lower < 0
        for lower, _ in (
            args.color_weight_range,
            args.dino_weight_range,
            args.spatial_weight_range,
        )
    ):
        parser.error("weight ranges must be non-negative")
    if (
        args.min_group_size_range[0] < 2
        or args.min_group_size_range[0] > args.min_group_size_range[1]
    ):
        parser.error("--min-group-size-range must satisfy 2 <= MIN <= MAX")
    if (
        args.min_samples_range[0] < 1
        or args.min_samples_range[0] > args.min_samples_range[1]
    ):
        parser.error("--min-samples-range must satisfy 1 <= MIN <= MAX")
    return args


def prepare_images(annotations, images_dir, model, device):
    via_data = json.loads(annotations.read_text(encoding="utf-8"))
    metadata = via_data.get("_via_img_metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{annotations} is not a VIA export with _via_img_metadata")

    image_index = evaluator.build_image_index(images_dir)
    prepared = []
    missing_images = []
    invalid_images = []

    for record in metadata.values():
        regions = record.get("regions", [])
        if not any(
            evaluator.route_id_from_region(region) is not None for region in regions
        ):
            continue

        filename = record.get("filename")
        if not filename:
            invalid_images.append("<missing filename>")
            continue

        image_path = evaluator.find_image(filename, images_dir, image_index)
        if image_path is None:
            missing_images.append(filename)
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            invalid_images.append(str(image_path))
            continue

        polygons = []
        route_ids = []
        labeled_indices = []
        for region in regions:
            polygon = evaluator.polygon_from_region(region)
            if polygon is None:
                continue
            polygon_index = len(polygons)
            polygons.append(polygon)
            route_id = evaluator.route_id_from_region(region)
            if route_id is not None:
                labeled_indices.append(polygon_index)
                route_ids.append(route_id)

        if not labeled_indices:
            continue

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        colors_all = [dino.hold_color(hsv, polygon) for polygon in polygons]
        embeddings, embedding_indices = dino.extract_dinov2_embeddings(
            image, polygons, model, device
        )
        valid = [index for index in embedding_indices if colors_all[index] is not None]
        embedding_positions = {
            polygon_index: embedding_index
            for embedding_index, polygon_index in enumerate(embedding_indices)
        }
        valid_positions = {polygon_index: i for i, polygon_index in enumerate(valid)}

        if valid:
            valid_embeddings = np.asarray(
                [embeddings[embedding_positions[index]] for index in valid],
                dtype=np.float32,
            )
            dino.COLOR_WEIGHT = 1.0
            dino.DINO_WEIGHT = 1.0
            dino.SPATIAL_WEIGHT = 1.0
            _, color_dist, dino_dist, spatial_dist = dino.pairwise_distances(
                [colors_all[index] for index in valid],
                valid_embeddings,
                [polygons[index].mean(axis=0) for index in valid],
                image.shape,
            )
        else:
            color_dist = dino_dist = spatial_dist = np.empty((0, 0), dtype=np.float32)
        labeled_feature_indices = np.asarray(
            [valid_positions.get(index, -1) for index in labeled_indices],
            dtype=int,
        )
        prepared.append(
            {
                "image": filename,
                "true_labels": np.asarray(route_ids),
                "labeled_feature_indices": labeled_feature_indices,
                "color_dist": color_dist,
                "dino_dist": dino_dist,
                "spatial_dist": spatial_dist,
            }
        )

    for filename in missing_images:
        print(f"Route-annotated image not found: {filename}")
    for filename in invalid_images:
        print(f"Unreadable or invalid annotation image: {filename}")
    if not prepared:
        raise ValueError(
            "No route-annotated images could be prepared. Check the VIA JSON "
            "and images directory."
        )
    return prepared


def evaluate_trial(prepared_images, params):
    image_metrics = []
    min_group_size = params["min_group_size"]

    for image_data in prepared_images:
        color_dist = image_data["color_dist"]
        if len(color_dist) < min_group_size:
            predicted = np.full(len(color_dist), -1, dtype=int)
        else:
            distances = dino.combine_distance_matrices(
                color_dist,
                image_data["dino_dist"],
                image_data["spatial_dist"],
                color_weight=params["color_weight"],
                dino_weight=params["dino_weight"],
                spatial_weight=params["spatial_weight"],
            )
            predicted = dino.cluster_from_distances(
                distances,
                distance_threshold=params.get(
                    "distance_threshold", dino.AGGLOMERATIVE_DISTANCE_THRESHOLD
                ),
                min_group_size=min_group_size,
                algorithm=params["algorithm"],
                min_samples=params["min_samples"],
            )

        feature_indices = image_data["labeled_feature_indices"]
        predicted_labeled = np.full(len(feature_indices), -1, dtype=int)
        has_features = feature_indices >= 0
        predicted_labeled[has_features] = predicted[feature_indices[has_features]]
        image_metrics.append(
            evaluator.compute_metrics(image_data["true_labels"], predicted_labeled)
        )

    return {
        metric: float(np.mean([row[metric] for row in image_metrics]))
        for metric in METRICS
    }


def sample_params(rng, args):
    params = {
        "algorithm": args.algorithm,
        "color_weight": rng.uniform(*args.color_weight_range),
        "dino_weight": rng.uniform(*args.dino_weight_range),
        "spatial_weight": rng.uniform(*args.spatial_weight_range),
        "min_group_size": rng.randint(*args.min_group_size_range),
        "min_samples": (
            rng.randint(*args.min_samples_range)
            if args.algorithm == "hdbscan"
            else None
        ),
    }
    if args.algorithm == "agglomerative":
        params["distance_threshold"] = rng.uniform(*args.distance_threshold_range)
    return params


def main():
    args = parse_args()
    if not args.annotations.is_file():
        raise FileNotFoundError(f"VIA annotations not found: {args.annotations}")
    if not args.images_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {args.images_dir}")

    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    model_name = dino.DINOV2_MODEL
    print(f"Using DINOv2 model: {model_name}")
    print(f"Using device: {device}")
    model_load_started = time.perf_counter()
    model = dino.load_dinov2(device)
    model_load_seconds = time.perf_counter() - model_load_started
    preparation_started = time.perf_counter()
    prepared_images = prepare_images(args.annotations, args.images_dir, model, device)
    preparation_seconds = time.perf_counter() - preparation_started
    print(
        f"Prepared {len(prepared_images)} route-annotated images; "
        f"running {args.trials} trials (maximize macro-average {args.metric}). "
        f"Model load: {model_load_seconds:.2f}s; image/embedding preparation: "
        f"{preparation_seconds:.2f}s."
    )

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    args.best_json.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "trial",
        "seed",
        "dinov2_model",
        "algorithm",
        "distance_threshold",
        "color_weight",
        "dino_weight",
        "spatial_weight",
        "min_group_size",
        "min_samples",
        *[f"mean_{metric}" for metric in METRICS],
        "score_metric",
        "score",
        "trial_seconds",
        "mean_seconds_per_image",
        "model_load_seconds",
        "preparation_seconds",
    ]
    rng = random.Random(args.seed)
    best = None

    with args.results_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for trial in range(1, args.trials + 1):
            params = sample_params(rng, args)
            trial_started = time.perf_counter()
            metrics = evaluate_trial(prepared_images, params)
            trial_seconds = time.perf_counter() - trial_started
            mean_seconds_per_image = trial_seconds / len(prepared_images)
            score = metrics[args.metric]
            row = {
                "trial": trial,
                "seed": args.seed,
                "dinov2_model": model_name,
                **params,
                **{f"mean_{metric}": metrics[metric] for metric in METRICS},
                "score_metric": args.metric,
                "score": score,
                "trial_seconds": trial_seconds,
                "mean_seconds_per_image": mean_seconds_per_image,
                "model_load_seconds": model_load_seconds,
                "preparation_seconds": preparation_seconds,
            }
            writer.writerow(row)
            csv_file.flush()

            if best is None or score > best["score"]:
                best = {
                    "trial": trial,
                    "seed": args.seed,
                    "dinov2_model": model_name,
                    "score_metric": args.metric,
                    "score": score,
                    "metrics": metrics,
                    "params": params,
                    "timing": {
                        "trial_seconds": trial_seconds,
                        "mean_seconds_per_image": mean_seconds_per_image,
                        "model_load_seconds": model_load_seconds,
                        "preparation_seconds": preparation_seconds,
                    },
                }
                args.best_json.write_text(
                    json.dumps(best, indent=2) + "\n", encoding="utf-8"
                )
            print(
                f"Trial {trial}/{args.trials}: {args.metric}={score:.4f}; "
                f"best={best['score']:.4f}; time={trial_seconds:.3f}s "
                f"({mean_seconds_per_image:.4f}s/image)"
            )

    print(f"\nSaved trial results to {args.results_csv}")
    print(f"Saved best parameters to {args.best_json}")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
