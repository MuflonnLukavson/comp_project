#!/usr/bin/env python3
"""Detect climbing holds and group them by color + spatial position.

Usage:
    python group_routes.py weights.pt wall.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO


CONFIDENCE = 0.3
COLOR_DISTANCE = 34.0
DBSCAN_EPS = 1.0              # distance in standardized feature space
COLOR_WEIGHT = 1.0
SPATIAL_WEIGHT = 0.6          # try 0.4 – 0.7
MIN_GROUP_SIZE = 4            # drop groups with 3 or fewer holds


def hold_color(hsv_image, polygon):
    """Return a representative HSV color from the inside of a hold polygon.
    
    Returns np.array([hue, sat, val]) or None.
    hue = -1 means achromatic (black / dark grey).
    """
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int)
    x1, y1 = np.ceil(polygon.max(axis=0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, hsv_image.shape[1]), min(y1, hsv_image.shape[0])

    if x1 - x0 < 3 or y1 - y0 < 3:
        return None

    local_polygon = np.rint(polygon - [x0, y0]).astype(np.int32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [local_polygon], 255)

    # Light erosion to avoid edge pixels
    erosion = min(3, (min(x1 - x0, y1 - y0) - 1) // 6)
    if erosion > 0:
        kernel = np.ones((2 * erosion + 1, 2 * erosion + 1), dtype=np.uint8)
        interior = cv2.erode(mask, kernel)
        if np.count_nonzero(interior) >= 10:
            mask = interior

    pixels = hsv_image[y0:y1, x0:x1][mask > 0].astype(np.float32)
    if len(pixels) < 5:
        return None

    # Reject extreme highlights / shadows
    value = pixels[:, 2]
    low, high = np.percentile(value, [10, 90])
    in_range = (value >= low) & (value <= high)
    if not np.any(in_range):
        in_range = np.ones(len(pixels), dtype=bool)

    h = pixels[in_range, 0]
    s = pixels[in_range, 1]
    v = pixels[in_range, 2]

    median_s = float(np.median(s))
    median_v = float(np.median(v))

    # Achromatic / black detection
    if median_s < 28 or median_v < 40:
        return np.array([-1.0, median_s, median_v])

    # Circular mean of hue weighted by saturation
    hue_radians = h * (2 * np.pi / 180)
    if np.any(s > 0):
        hue_x = np.average(np.cos(hue_radians), weights=s)
        hue_y = np.average(np.sin(hue_radians), weights=s)
        hue = (np.arctan2(hue_y, hue_x) % (2 * np.pi)) * (180 / (2 * np.pi))
    else:
        hue = 0.0

    return np.array([hue, median_s, median_v])


def group_holds_by_color_and_position(
    image,
    polygons,
    color_weight=COLOR_WEIGHT,
    spatial_weight=SPATIAL_WEIGHT,
    algorithm="dbscan",
):
    """Cluster holds by color and position with DBSCAN or agglomerative clustering."""
    if algorithm not in {"dbscan", "agglomerative"}:
        raise ValueError("algorithm must be 'dbscan' or 'agglomerative'")

    h, w = image.shape[:2]
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    colors = []
    centers = []
    valid_indices = []

    for i, polygon in enumerate(polygons):
        color = hold_color(hsv_image, polygon)
        if color is None:
            continue
        center = polygon.mean(axis=0)
        colors.append(color)
        centers.append(center)
        valid_indices.append(i)

    group_ids = np.full(len(polygons), -1, dtype=int)

    if len(valid_indices) == 0:
        return colors, group_ids
    if len(valid_indices) <= 1:
        return colors, group_ids

    features = []
    for color, (cx, cy) in zip(colors, centers):
        hue, sat, val = color

        if hue < 0:  # achromatic
            hx, hy = 0.0, 0.0
            sat_term = 0.0
            val_term = 0.08 * val
            achromatic_offset = 45.0
        else:
            angle = hue * (2 * np.pi / 180)
            sat_frac = sat / 255.0
            hx = 40 * sat_frac * np.cos(angle)
            hy = 40 * sat_frac * np.sin(angle)
            sat_term = 0.15 * sat
            val_term = 0.08 * val
            achromatic_offset = 0.0

        # Spatial features (normalized)
        x_norm = (cx / w) * 100
        y_norm = (cy / h) * 100

        features.append([
            hx,
            hy,
            sat_term,
            val_term,
            x_norm,
            y_norm,
            achromatic_offset,
        ])

    features = np.asarray(features, dtype=np.float32)

    if algorithm == "dbscan":
        features = StandardScaler().fit_transform(features)
        features[:, :4] *= color_weight
        features[:, 4:6] *= spatial_weight
        features[:, 6] *= color_weight
        labels = DBSCAN(
            eps=DBSCAN_EPS,
            min_samples=MIN_GROUP_SIZE,
        ).fit_predict(features)
    else:
        features[:, :4] *= color_weight
        features[:, 4:6] *= spatial_weight
        features[:, 6] *= color_weight
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=COLOR_DISTANCE,
            linkage="average",
        ).fit_predict(features)

    counts = np.bincount(labels[labels >= 0])
    retained_labels = [
        label
        for label in np.unique(labels[labels >= 0])
        if counts[label] >= MIN_GROUP_SIZE
    ]
    for new_id, label in enumerate(retained_labels):
        members = np.asarray(valid_indices)[labels == label]
        group_ids[members] = new_id
    return colors, group_ids


def group_color(group_id):
    """Generate a distinct BGR color for a group id."""
    hue = int(((group_id * 0.618034) % 1) * 179)
    hsv = np.uint8([[[hue, 255, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_color_groups(image, polygons, group_ids):
    output = image.copy()
    overlay = image.copy()

    for polygon, group_id in zip(polygons, group_ids):
        points = np.rint(polygon).astype(np.int32)
        color = group_color(group_id) if group_id >= 0 else (128, 128, 128)
        cv2.fillPoly(overlay, [points], color)

    output = cv2.addWeighted(overlay, 0.25, output, 0.75, 0)
    thickness = max(2, int(max(output.shape[:2]) / 600))

    for polygon, group_id in zip(polygons, group_ids):
        points = np.rint(polygon).astype(np.int32)
        color = group_color(group_id) if group_id >= 0 else (128, 128, 128)
        cv2.polylines(output, [points], True, color, thickness)

        if group_id >= 0:
            center = np.rint(polygon.mean(axis=0)).astype(int)
            cv2.putText(
                output,
                str(group_id + 1),
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.5, thickness * 0.4),
                color,
                thickness,
                cv2.LINE_AA,
            )

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Detect climbing holds and group them by color + position."
    )
    parser.add_argument("weights", type=Path, help="YOLO model weights")
    parser.add_argument("image", type=Path, help="Wall image to process")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    result = YOLO(str(args.weights)).predict(
        image,
        conf=CONFIDENCE,
        retina_masks=True,
        verbose=False,
    )[0]

    if result.masks is None:
        raise ValueError(f"No holds detected in {args.image}")

    polygons = [
        np.asarray(polygon, dtype=np.float32)
        for polygon in result.masks.xy
        if len(polygon) >= 3
    ]
    if not polygons:
        raise ValueError(f"No hold polygons detected in {args.image}")

    _, group_ids = group_holds_by_color_and_position(image, polygons)
    output = draw_color_groups(image, polygons, group_ids)

    output_path = args.image.with_name(f"{args.image.stem}_colors.jpg")
    if not cv2.imwrite(str(output_path), output):
        raise OSError(f"Could not write result image: {output_path}")

    print(f"Detected {len(polygons)} holds; color groups:")
    for group_id in sorted(set(group_ids[group_ids >= 0])):
        count = int(np.count_nonzero(group_ids == group_id))
        print(f"  Group {group_id + 1}: {count} holds")

    unknown_count = int(np.count_nonzero(group_ids < 0))
    if unknown_count:
        print(f"  Ungrouped (unreadable color or group <= 3 holds): {unknown_count}")
    print(f"Saved grouped image to {output_path}")


if __name__ == "__main__":
    main()