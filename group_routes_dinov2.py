#!/usr/bin/env python3
"""
Detect climbing holds with YOLO, extract DINOv2 visual embeddings, and cluster
holds using color + appearance + spatial proximity.

Usage:
    python group_routes_dinov2.py weights.pt wall.jpg

Dependencies:
    pip install ultralytics opencv-python numpy scikit-learn torch torchvision

The first run downloads the pretrained DINOv2 weights through torch.hub.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from ultralytics import YOLO


#   "params": {
#     "algorithm": "agglomerative",
#     "color_weight": 1.9215578065489007,
#     "dino_weight": 0.0,
#     "spatial_weight": 0.3716499219614464,
#     "min_group_size": 3,
#     "min_samples": null,
#     "distance_threshold": 0.5726487875228632
#   }
# }




# --------------------------- Configuration ---------------------------

CONFIDENCE = 0.3
MIN_GROUP_SIZE = 3

# Pairwise distance weights. Increase SPATIAL_WEIGHT to split same-color
# routes that are spatially separated. Increase DINO_WEIGHT if hold appearance
# is useful for distinguishing routes.
# COLOR_WEIGHT = 1.3445631686064785
# DINO_WEIGHT = 0.5390220519341078
# SPATIAL_WEIGHT = 0.08046334628923235

# # Agglomerative distance threshold in the combined pairwise distance space.
# # Smaller values produce more/smaller groups; larger values merge more holds.
# AGGLOMERATIVE_DISTANCE_THRESHOLD = 0.4293505762761435
CLUSTERING_ALGORITHM = "agglomerative"
HDBSCAN_MIN_SAMPLES = None

# DINOv2 model: "dinov2_vits14" is the smaller/faster option.
# Alternatives include "dinov2_vitb14", "dinov2_vitl14".
DINOV2_MODEL = "dinov2_vits14"
INPUT_SIZE = 224
BATCH_SIZE = 32
CROP_PADDING = 0.20



COLOR_WEIGHT = 1.9215578065489007
DINO_WEIGHT = 0.0
SPATIAL_WEIGHT = 0.3716499219614464

AGGLOMERATIVE_DISTANCE_THRESHOLD = 0.5726487875228632




# --------------------------- Hold color ---------------------------

def hold_color(hsv_image, polygon):
    """Estimate a representative HSV color from the inside of a hold polygon.

    Returns [hue, saturation, value]. Hue=-1 denotes an achromatic hold.
    OpenCV hue is in [0, 179].
    """
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int)
    x1, y1 = np.ceil(polygon.max(axis=0)).astype(int) + 1

    h_img, w_img = hsv_image.shape[:2]
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, w_img), min(y1, h_img)

    if x1 - x0 < 3 or y1 - y0 < 3:
        return None

    local_polygon = np.rint(polygon - [x0, y0]).astype(np.int32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [local_polygon], 255)

    # Erode slightly to reduce contamination from the wall around the hold.
    erosion = min(3, (min(x1 - x0, y1 - y0) - 1) // 6)
    if erosion > 0:
        kernel = np.ones((2 * erosion + 1, 2 * erosion + 1), dtype=np.uint8)
        interior = cv2.erode(mask, kernel)
        if np.count_nonzero(interior) >= 10:
            mask = interior

    pixels = hsv_image[y0:y1, x0:x1][mask > 0].astype(np.float32)
    if len(pixels) < 5:
        return None

    # Ignore the most extreme highlights and shadows when estimating color.
    value = pixels[:, 2]
    low, high = np.percentile(value, [10, 90])
    keep = (value >= low) & (value <= high)
    if not np.any(keep):
        keep = np.ones(len(pixels), dtype=bool)

    h = pixels[keep, 0]
    s = pixels[keep, 1]
    v = pixels[keep, 2]

    median_s = float(np.median(s))
    median_v = float(np.median(v))

    if median_s < 28 or median_v < 40:
        return np.array([-1.0, median_s, median_v], dtype=np.float32)

    # Circular mean because hue is periodic (179 is close to 0).
    angles = h * (2.0 * np.pi / 180.0)
    hue_x = np.average(np.cos(angles), weights=np.maximum(s, 1.0))
    hue_y = np.average(np.sin(angles), weights=np.maximum(s, 1.0))
    hue = (np.arctan2(hue_y, hue_x) % (2.0 * np.pi)) * (180.0 / (2.0 * np.pi))

    return np.array([hue, median_s, median_v], dtype=np.float32)


def color_distance(c1, c2):
    """A roughly normalized distance between two HSV hold-color estimates."""
    achromatic1 = c1[0] < 0
    achromatic2 = c2[0] < 0

    if achromatic1 != achromatic2:
        # Keep black/grey/white holds distinct from saturated colored holds.
        return 1.0

    sat_dist = abs(float(c1[1] - c2[1])) / 255.0
    val_dist = abs(float(c1[2] - c2[2])) / 255.0

    if achromatic1:
        return float(np.sqrt(0.35 * sat_dist**2 + 0.65 * val_dist**2))

    hue_diff = abs(float(c1[0] - c2[0]))
    hue_diff = min(hue_diff, 180.0 - hue_diff) / 90.0
    return float(np.sqrt(0.70 * hue_diff**2 +
                         0.20 * sat_dist**2 +
                         0.10 * val_dist**2))


# --------------------------- DINOv2 embeddings ---------------------------

def load_dinov2(device):
    """Load a pretrained DINOv2 model from the official torch.hub repository."""
    print(f"Loading {DINOV2_MODEL} on {device} ...")
    model = torch.hub.load("facebookresearch/dinov2", DINOV2_MODEL)
    model.eval().to(device)
    return model


def make_hold_crop(image_rgb, polygon, padding=CROP_PADDING):
    """Create a square crop containing the segmented hold on a neutral background.

    The polygon mask prevents most wall/background pixels from entering the
    embedding. Some context is retained around the hold to preserve its shape.
    """
    img_h, img_w = image_rgb.shape[:2]
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int)
    x1, y1 = np.ceil(polygon.max(axis=0)).astype(int) + 1

    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img_w, x1), min(img_h, y1)
    if x1 <= x0 or y1 <= y0:
        return None

    width, height = x1 - x0, y1 - y0
    side = max(width, height)
    pad = int(round(side * padding))
    side = side + 2 * pad

    center_x = (x0 + x1) // 2
    center_y = (y0 + y1) // 2
    sx0 = center_x - side // 2
    sy0 = center_y - side // 2
    sx1, sy1 = sx0 + side, sy0 + side

    # Neutral grey background. Copy only pixels inside the hold polygon.
    crop = np.full((side, side, 3), 127, dtype=np.uint8)

    # Intersect square crop with the source image.
    ix0, iy0 = max(0, sx0), max(0, sy0)
    ix1, iy1 = min(img_w, sx1), min(img_h, sy1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None

    local_poly = np.rint(polygon - [sx0, sy0]).astype(np.int32)
    local_mask = np.zeros((side, side), dtype=np.uint8)
    cv2.fillPoly(local_mask, [local_poly], 255)

    source = image_rgb[iy0:iy1, ix0:ix1]
    mask_part = local_mask[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0]
    target = crop[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0]
    target[mask_part > 0] = source[mask_part > 0]

    crop = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return crop


def extract_dinov2_embeddings(image, polygons, model, device):
    """Extract one L2-normalized DINOv2 embedding per hold polygon."""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    device_type = torch.device(device).type
    use_cuda_autocast = device_type == "cuda"

    # DINOv2 uses ImageNet normalization.
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    crops = []
    valid_indices = []
    for i, polygon in enumerate(polygons):
        crop = make_hold_crop(image_rgb, polygon)
        if crop is not None:
            crops.append(crop)
            valid_indices.append(i)

    if not crops:
        return np.empty((0, 0), dtype=np.float32), []

    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(crops), BATCH_SIZE):
            batch_np = np.stack(crops[start:start + BATCH_SIZE])
            batch = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32)
            batch = batch.permute(0, 3, 1, 2) / 255.0
            batch = (batch - mean) / std

            if use_cuda_autocast:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    features = model(batch)
                features = features.float()
            else:
                features = model(batch)
            features = torch.nn.functional.normalize(features, p=2, dim=1)
            embeddings.append(features.cpu().numpy())

    return np.concatenate(embeddings, axis=0).astype(np.float32), valid_indices


# --------------------------- Clustering ---------------------------

def combine_distance_matrices(
    color_dist,
    dino_dist,
    spatial_dist,
    color_weight=None,
    dino_weight=None,
    spatial_weight=None,
):
    """Combine component distance matrices using the configured weights."""
    color_weight = COLOR_WEIGHT if color_weight is None else color_weight
    dino_weight = DINO_WEIGHT if dino_weight is None else dino_weight
    spatial_weight = SPATIAL_WEIGHT if spatial_weight is None else spatial_weight
    combined = np.sqrt(
        (color_weight * color_dist) ** 2
        + (dino_weight * dino_dist) ** 2
        + (spatial_weight * spatial_dist) ** 2
    )
    np.fill_diagonal(combined, 0.0)
    return combined


def pairwise_distances(colors, embeddings, centers, image_shape, use_spatial=True):
    """Build component and weighted distances from color, DINOv2, and position."""
    n = len(colors)

    if embeddings is None:
        dino_dist = np.zeros((n, n), dtype=np.float32)
    else:
        # Cosine distance for L2-normalized DINOv2 embeddings.
        cosine_similarity = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
        dino_dist = 1.0 - cosine_similarity

    color_dist = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = color_distance(colors[i], colors[j])
            color_dist[i, j] = color_dist[j, i] = d

    if use_spatial:
        h, w = image_shape[:2]
        xy = np.asarray(centers, dtype=np.float32)
        xy[:, 0] /= max(w, 1)
        xy[:, 1] /= max(h, 1)
        spatial_dist = np.linalg.norm(
            xy[:, None, :] - xy[None, :, :], axis=2
        )
    else:
        spatial_dist = np.zeros((n, n), dtype=np.float32)

    combined = combine_distance_matrices(
        color_dist, dino_dist, spatial_dist
    )
    return combined, color_dist, dino_dist, spatial_dist


def cluster_from_distances(
    distances,
    distance_threshold=AGGLOMERATIVE_DISTANCE_THRESHOLD,
    min_group_size=MIN_GROUP_SIZE,
    algorithm=CLUSTERING_ALGORITHM,
    min_samples=HDBSCAN_MIN_SAMPLES,
):
    """Cluster a precomputed distance matrix and discard undersized groups."""
    group_ids = np.full(len(distances), -1, dtype=int)
    if len(distances) < min_group_size:
        return group_ids

    if algorithm == "agglomerative":
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            linkage="complete",
            metric="precomputed",
        ).fit_predict(distances)
    elif algorithm == "hdbscan":
        if min_samples is not None and min_samples > len(distances):
            return group_ids
        labels = HDBSCAN(
            min_cluster_size=min_group_size,
            min_samples=min_samples,
            metric="precomputed",
            copy=False,
        ).fit_predict(distances)
    else:
        raise ValueError(f"Unsupported clustering algorithm: {algorithm}")

    retained = [
        label
        for label in sorted(set(labels))
        if np.count_nonzero(labels == label) >= min_group_size
    ]
    for new_id, old_label in enumerate(retained):
        group_ids[labels == old_label] = new_id
    return group_ids


def group_holds(
    image, polygons, model, device, use_dino=True, use_spatial=True
):
    """Cluster holds, optionally omitting DINOv2 and spatial features."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    colors_all = [hold_color(hsv, polygon) for polygon in polygons]
    group_ids = np.full(len(polygons), -1, dtype=int)
    color_valid = [idx for idx, color in enumerate(colors_all) if color is not None]
    if len(color_valid) < MIN_GROUP_SIZE:
        return group_ids

    if use_dino:
        if model is None:
            raise ValueError("A loaded DINOv2 model is required when use_dino=True")
        embeddings, embedding_indices = extract_dinov2_embeddings(
            image, [polygons[idx] for idx in color_valid], model, device
        )
        valid = [color_valid[idx] for idx in embedding_indices]
        if len(valid) < MIN_GROUP_SIZE:
            return group_ids
        valid_embeddings = embeddings
    else:
        valid = color_valid
        valid_embeddings = None

    colors = [colors_all[i] for i in valid]
    centers = [polygons[i].mean(axis=0) for i in valid] if use_spatial else None

    distances, _, _, _ = pairwise_distances(
        colors,
        valid_embeddings,
        centers,
        image.shape,
        use_spatial=use_spatial,
    )

    group_ids[np.asarray(valid)] = cluster_from_distances(
        distances,
        distance_threshold=AGGLOMERATIVE_DISTANCE_THRESHOLD,
        min_group_size=MIN_GROUP_SIZE,
        algorithm=CLUSTERING_ALGORITHM,
        min_samples=HDBSCAN_MIN_SAMPLES,
    )
    return group_ids


# --------------------------- Visualization / main ---------------------------

def group_color(group_id):
    """Generate a distinct BGR color for a group ID."""
    hue = int(((group_id * 0.618034) % 1.0) * 179)
    hsv = np.uint8([[[hue, 255, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_groups(image, polygons, group_ids):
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
                output, str(group_id + 1), tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.5, thickness * 0.4),
                (0, 0, 0), thickness + 2, cv2.LINE_AA
            )
            cv2.putText(
                output, str(group_id + 1), tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.5, thickness * 0.4),
                (255, 255, 255), thickness, cv2.LINE_AA
            )

    return output


def main():
    global AGGLOMERATIVE_DISTANCE_THRESHOLD, CLUSTERING_ALGORITHM
    global HDBSCAN_MIN_SAMPLES, MIN_GROUP_SIZE

    parser = argparse.ArgumentParser(
        description="Group YOLO-detected climbing holds using DINOv2, color, and position."
    )
    parser.add_argument("--weights", type=Path, 
                        default='runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt', 
                        help="YOLO segmentation model weights")
    parser.add_argument("image", type=Path, help="Climbing wall image")
    parser.add_argument(
        "--device", default=None,
        help="DINOv2 device, e.g. 'cuda' or 'cpu' (default: automatic)"
    )
    parser.add_argument(
        "--no-dino",
        action="store_true",
        help="cluster using color and position only; skip DINOv2 model loading",
    )
    parser.add_argument(
        "--algorithm",
        choices=("agglomerative", "hdbscan"),
        default=CLUSTERING_ALGORITHM,
        help="clustering algorithm (default: agglomerative)",
    )
    parser.add_argument(
        "--distance-threshold",
        "--eps",
        dest="distance_threshold",
        type=float,
        default=AGGLOMERATIVE_DISTANCE_THRESHOLD,
        help=(
            "agglomerative distance threshold; --eps is a backward-compatible "
            f"alias (default: {AGGLOMERATIVE_DISTANCE_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=MIN_GROUP_SIZE,
        help=f"minimum cluster size (default: {MIN_GROUP_SIZE})",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="HDBSCAN core-point density; defaults to min-group-size",
    )
    args = parser.parse_args()

    AGGLOMERATIVE_DISTANCE_THRESHOLD = args.distance_threshold
    CLUSTERING_ALGORITHM = args.algorithm
    MIN_GROUP_SIZE = args.min_group_size
    HDBSCAN_MIN_SAMPLES = args.min_samples

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if args.no_dino:
        print("Using color and spatial features only.")
    else:
        print(f"Using device: {device}")
        model = load_dinov2(device)

    print("Running YOLO hold segmentation ...")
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

    group_ids = group_holds(
        image, polygons, model, device, use_dino=not args.no_dino
    )
    output = draw_groups(image, polygons, group_ids)

    output_path = args.image.with_name(f"{args.image.stem}_dinov2_routes.jpg")
    if not cv2.imwrite(str(output_path), output):
        raise OSError(f"Could not write result image: {output_path}")

    print(f"\nDetected {len(polygons)} holds.")
    for group_id in sorted(set(group_ids[group_ids >= 0])):
        count = int(np.count_nonzero(group_ids == group_id))
        print(f"  Route/group {group_id + 1}: {count} holds")

    ungrouped = int(np.count_nonzero(group_ids < 0))
    if ungrouped:
        print(f"  Ungrouped/noise: {ungrouped} holds")

    print(f"Saved result to: {output_path}")


if __name__ == "__main__":
    main()
