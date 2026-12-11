"""Train and use a gradient-boosted classifier for climbing-hold reachability.

Training CSV format: one pose/hold pair per row, with the 12 body-keypoint
``distance_*`` columns below and a binary ``reachable`` column (1 = reachable,
0 = not reachable). The annotation CSV's ``image`` column is used to keep rows
from the same image together during tuning and holdout evaluation.

Examples
--------
Train a model::

    python -m reachability.grad_boost train labeled_pairs.csv reachability.joblib
    python -m reachability.grad_boost train reachability_annotations.csv reachability/reachability_best.joblib --reach-csv reachability_reach_comparison.csv

Predict from a JSON file containing one pose and hold centers::

    python -m reachability.grad_boost predict reachability.joblib frame.json

The JSON format is ``{"keypoints": [[x, y], ...17 points...],
"holds": [[x, y], ...]}``. From an Ultralytics pose result, pass
``pose_result.keypoints.xy[person_index].cpu().numpy()`` to
``predict_holds``. Convert detected hold polygons to centers first if needed.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from joblib import dump, load
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from reachability.reach import LimbTracker, reachable_holds

BODY_KEYPOINT_START = 5
COCO_KEYPOINT_COUNT = 17
KEYPOINT_NAMES = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
FEATURE_NAMES = tuple(f"distance_{name}" for name in KEYPOINT_NAMES)
TARGET_NAME = "reachable"
IK_TARGET_NAME = "ik_reachable"
GROUP_NAME = "image"
PARAMETER_GRID = {
    "classifier__n_estimators": (50, 100, 200),
    "classifier__learning_rate": (0.1, 0.05, 0.01),
    "classifier__max_depth": (1, 2, 5),
    "classifier__min_samples_leaf": (1, 3, 5),
}


def distances_to_hold(keypoints: np.ndarray, hold_center: np.ndarray) -> np.ndarray:
    """Return distances to the 12 body keypoints (COCO indices 5 through 16)."""
    points = np.asarray(keypoints, dtype=float)
    center = np.asarray(hold_center, dtype=float)
    if points.shape != (COCO_KEYPOINT_COUNT, 2):
        raise ValueError(f"keypoints must have shape (17, 2), got {points.shape}")
    if np.isinf(points).any():
        raise ValueError("keypoints cannot contain infinite coordinates")
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("hold_center must contain two finite coordinates")
    return np.linalg.norm(points[BODY_KEYPOINT_START:] - center, axis=1)


def make_model() -> Pipeline:
    """Create the imputation and gradient-boosting pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("classifier", GradientBoostingClassifier(random_state=42)),
        ]
    )


def _read_training_csv(
    csv_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]]:
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or ())
        required = set(FEATURE_NAMES) | {TARGET_NAME}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(f"Training CSV is missing columns: {', '.join(missing)}")

        features: list[list[float]] = []
        labels: list[int] = []
        ik_labels: list[int] = []
        groups: list[str] = []
        sample_ids: list[tuple[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            try:
                values = [
                    float(row[name]) if row[name] not in (None, "") else float("nan")
                    for name in FEATURE_NAMES
                ]
            except ValueError as error:
                raise ValueError(
                    f"Invalid distance value in {csv_path}, line {line_number}"
                ) from error
            if any(np.isinf(values)) or any(
                np.isfinite(value) and value < 0 for value in values
            ):
                raise ValueError(
                    f"Distances must be non-negative and finite in "
                    f"{csv_path}, line {line_number}"
                )

            label = (row[TARGET_NAME] or "").strip().lower()
            if label not in {"0", "1", "false", "true"}:
                raise ValueError(
                    f"{TARGET_NAME} must be 0/1 or false/true in "
                    f"{csv_path}, line {line_number}"
                )
            features.append(values)
            labels.append(int(label in {"1", "true"}))
            ik_label = (row.get(IK_TARGET_NAME) or "").strip().lower()
            ik_labels.append(
                int(ik_label in {"1", "true"})
                if ik_label in {"0", "1", "false", "true"}
                else -1
            )
            group = (row.get(GROUP_NAME) or "").strip()
            group = group or f"row-{line_number}"
            groups.append(group)
            sample_ids.append((group, (row.get("hold_index") or str(line_number)).strip()))

    if not features:
        raise ValueError(f"Training CSV contains no samples: {csv_path}")
    if len(set(labels)) != 2:
        raise ValueError("Training data must contain both reachable and unreachable samples")
    return (
        np.asarray(features, dtype=float),
        np.asarray(labels, dtype=int),
        np.asarray(groups, dtype=str),
        np.asarray(ik_labels, dtype=int),
        sample_ids,
    )


def _minimum_class_groups(labels: np.ndarray, groups: np.ndarray) -> int:
    """Count the smaller number of distinct image groups containing either class."""
    return min(
        len(np.unique(groups[labels == class_label]))
        for class_label in (0, 1)
    )


def _search_model(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> GridSearchCV:
    """Tune model parameters using stratified, image-grouped CV."""
    cross_validation = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=42
    )
    search = GridSearchCV(
        make_model(),
        PARAMETER_GRID,
        scoring="f1",
        cv=cross_validation,
        n_jobs=1,
        refit=True,
    )
    search.fit(features, labels, groups=groups)
    return search


def _predict_holdout_by_image(
    model: Pipeline, features: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, float]:
    """Predict all holds grouped by image and return mean model time per image."""
    predictions = np.empty(len(features), dtype=int)
    elapsed_by_image: list[float] = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        image_features = features[indices]
        started = time.perf_counter()
        predictions[indices] = model.predict(image_features)
        model.predict_proba(image_features)
        elapsed_by_image.append(time.perf_counter() - started)
    return predictions, float(np.mean(elapsed_by_image))


def _compare_reach_baseline(
    comparison_csv: Path,
    sample_ids: list[tuple[str, str]],
    truth: np.ndarray,
    model_predictions: np.ndarray,
) -> None:
    """Compare reach.py geometry with gradient boosting on common holdout rows."""
    required = {
        GROUP_NAME,
        "hold_index",
        "hold_x",
        "hold_y",
        "hold_radius",
        TARGET_NAME,
        *(
            field
            for index in range(COCO_KEYPOINT_COUNT)
            for field in (
                f"keypoint_{index}_x",
                f"keypoint_{index}_y",
                f"keypoint_{index}_conf",
            )
        ),
    }
    with comparison_csv.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(
                f"Reach comparison CSV is missing columns: {', '.join(missing)}"
            )
        geometry_rows = {
            ((row[GROUP_NAME] or "").strip(), (row["hold_index"] or "").strip()): row
            for row in reader
        }

    holdout_positions = {
        sample_id: index for index, sample_id in enumerate(sample_ids)
    }
    selected_ids = [
        sample_id for sample_id in sample_ids if sample_id in holdout_positions
    ]
    rows_by_image: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for sample_id in selected_ids:
        row = geometry_rows.get(sample_id)
        if row is not None:
            rows_by_image.setdefault(sample_id[0], []).append(
                (holdout_positions[sample_id], row)
            )

    compared_truth: list[int] = []
    reach_predictions: list[int] = []
    gb_predictions: list[int] = []
    for image_name, indexed_rows in rows_by_image.items():
        try:
            pose = np.array(
                [
                    [
                        float(indexed_rows[0][1][f"keypoint_{index}_x"]),
                        float(indexed_rows[0][1][f"keypoint_{index}_y"]),
                    ]
                    for index in range(COCO_KEYPOINT_COUNT)
                ],
                dtype=float,
            )
            confidence = np.array(
                [
                    float(indexed_rows[0][1][f"keypoint_{index}_conf"])
                    for index in range(COCO_KEYPOINT_COUNT)
                ],
                dtype=float,
            )
            centers = np.array(
                [
                    [
                        float(row["hold_x"]),
                        float(row["hold_y"]),
                    ]
                    for _, row in indexed_rows
                ],
                dtype=float,
            )
            radii = np.array(
                [float(row["hold_radius"]) for _, row in indexed_rows],
                dtype=float,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid pose or hold geometry in reach comparison row for {image_name}"
            ) from error

        if (
            not np.isfinite(pose[BODY_KEYPOINT_START:]).all()
            or not np.isfinite(confidence[BODY_KEYPOINT_START:]).all()
            or not np.isfinite(centers).all()
            or not np.isfinite(radii).all()
            or np.any(radii < 0)
        ):
            raise ValueError(f"Non-finite or invalid geometry in image {image_name}")

        tracker = LimbTracker()
        tracker.update(pose, confidence)
        limb_slack = reachable_holds(
            pose, confidence, centers, radii, tracker
        )
        predictions = np.zeros(len(indexed_rows), dtype=bool)
        has_limb_prediction = np.zeros(len(indexed_rows), dtype=bool)
        for hand in ("left_hand", "right_hand"):
            values = limb_slack[hand]
            if values is not None:
                predictions |= values >= 0
                has_limb_prediction[:] = True

        for local_index, (holdout_index, row) in enumerate(indexed_rows):
            if not has_limb_prediction[local_index]:
                continue
            row_label = (row[TARGET_NAME] or "").strip().lower()
            if row_label not in {"0", "1", "false", "true"}:
                raise ValueError(
                    f"Invalid {TARGET_NAME} label in reach comparison CSV "
                    f"for {image_name}, hold {row['hold_index']}"
                )
            manual_label = int(row_label in {"1", "true"})
            if manual_label != int(truth[holdout_index]):
                raise ValueError(
                    "Reach comparison CSV labels do not match the model training "
                    f"CSV for {image_name}, hold {row['hold_index']}"
                )
            compared_truth.append(manual_label)
            reach_predictions.append(int(predictions[local_index]))
            gb_predictions.append(int(model_predictions[holdout_index]))

    if not compared_truth:
        print(
            "No matching holdout rows had usable reach.py predictions; "
            "skipping geometric baseline comparison."
        )
        return
    print(
        f"Same-holdout comparison with reach.py ({len(compared_truth)} holds):"
    )
    print(
        "  Gradient boosting: "
        f"accuracy={accuracy_score(compared_truth, gb_predictions):.3f}, "
        f"reachable precision={precision_score(compared_truth, gb_predictions, zero_division=0):.3f}, "
        f"reachable recall={recall_score(compared_truth, gb_predictions, zero_division=0):.3f}, "
        f"reachable F1={f1_score(compared_truth, gb_predictions, zero_division=0):.3f}"
    )
    print(
        "  reach.py:          "
        f"accuracy={accuracy_score(compared_truth, reach_predictions):.3f}, "
        f"reachable precision={precision_score(compared_truth, reach_predictions, zero_division=0):.3f}, "
        f"reachable recall={recall_score(compared_truth, reach_predictions, zero_division=0):.3f}, "
        f"reachable F1={f1_score(compared_truth, reach_predictions, zero_division=0):.3f}"
    )


def _save_training_validation_curve(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    best_params: dict[str, object],
    curve_path: Path,
) -> None:
    """Plot reachable F1 by boosting stage on a grouped train/validation split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve_model = make_model()
    curve_params = dict(best_params)
    curve_params["classifier__n_estimators"] = max(
        PARAMETER_GRID["classifier__n_estimators"]
    )
    curve_model.set_params(**curve_params)
    curve_model.fit(train_features, train_labels)

    imputer = curve_model.named_steps["imputer"]
    classifier = curve_model.named_steps["classifier"]
    train_transformed = imputer.transform(train_features)
    validation_transformed = imputer.transform(validation_features)
    stages = np.arange(1, classifier.n_estimators + 1)
    train_f1 = [
        f1_score(train_labels, predictions, zero_division=0)
        for predictions in classifier.staged_predict(train_transformed)
    ]
    validation_f1 = [
        f1_score(validation_labels, predictions, zero_division=0)
        for predictions in classifier.staged_predict(validation_transformed)
    ]

    curve_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(stages, train_f1, label="Training F1", linewidth=2)
    axis.plot(stages, validation_f1, label="Validation F1", linewidth=2)
    axis.set(
        xlabel="Boosting stage (number of trees)",
        ylabel="F1 score for reachable",
        title="Training and validation F1 during final model selection",
        ylim=(0, 1.05),
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(curve_path, dpi=150)
    plt.close(figure)
    print(f"Saved training/validation curve to {curve_path}")


def train_model(
    csv_path: Path,
    model_path: Path,
    test_size: float = 0.2,
    curve_path: Path | None = None,
    reach_csv: Path | None = None,
) -> Pipeline:
    """Tune gradient boosting, evaluate by image where possible, and save the best model."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1")
    features, labels, groups, ik_labels, sample_ids = _read_training_csv(csv_path)
    minimum_groups = _minimum_class_groups(labels, groups)
    if curve_path is None:
        curve_path = model_path.with_name(
            f"{model_path.stem}_training_validation.png"
        )

    if minimum_groups >= 3:
        outer_splits = min(5, max(2, round(1 / test_size)), minimum_groups)
        outer_cv = StratifiedGroupKFold(
            n_splits=outer_splits, shuffle=True, random_state=42
        )
        train_indices, test_indices = next(
            outer_cv.split(features, labels, groups)
        )
        train_x, test_x = features[train_indices], features[test_indices]
        train_y, test_y = labels[train_indices], labels[test_indices]
        train_groups = groups[train_indices]
        test_groups = groups[test_indices]
        inner_splits = min(5, _minimum_class_groups(train_y, train_groups))
        search = _search_model(train_x, train_y, train_groups, inner_splits)
        _save_training_validation_curve(
            train_x,
            train_y,
            test_x,
            test_y,
            search.best_params_,
            curve_path,
        )
        predictions, mean_image_seconds = _predict_holdout_by_image(
            search.best_estimator_, test_x, test_groups
        )
        print(f"Best parameters: {search.best_params_}")
        print(f"Best CV reachable F1: {search.best_score_:.3f}")
        print(
            "Average whole-image prediction time "
            f"(all holds, model only): {mean_image_seconds * 1000:.3f} ms/image"
        )
        print(f"Grouped holdout accuracy: {accuracy_score(test_y, predictions):.3f}")
        print(f"Grouped holdout reachable F1: {f1_score(test_y, predictions):.3f}")
        print(
            "Grouped holdout balanced accuracy: "
            f"{balanced_accuracy_score(test_y, predictions):.3f}"
        )
        print(
            classification_report(
                test_y,
                predictions,
                labels=[0, 1],
                target_names=["nothing", "reachable"],
                zero_division=0,
            )
        )
        test_ik_labels = ik_labels[test_indices]
        has_ik_label = np.isin(test_ik_labels, [0, 1])
        if has_ik_label.any():
            comparison_y = test_y[has_ik_label]
            comparison_predictions = predictions[has_ik_label]
            ik_predictions = test_ik_labels[has_ik_label]
            print(
                f"Same-holdout comparison with saved IK labels "
                f"({int(has_ik_label.sum())}/{len(test_y)} rows):"
            )
            print(
                "  Gradient boosting: "
                f"accuracy={accuracy_score(comparison_y, comparison_predictions):.3f}, "
                f"reachable F1={f1_score(comparison_y, comparison_predictions, zero_division=0):.3f}"
            )
            print(
                "  IK baseline:       "
                f"accuracy={accuracy_score(comparison_y, ik_predictions):.3f}, "
                f"reachable F1={f1_score(comparison_y, ik_predictions, zero_division=0):.3f}"
            )
        else:
            print(
                f"No valid '{IK_TARGET_NAME}' values in grouped holdout; "
                "skipping IK comparison."
            )
        if reach_csv is not None:
            if not reach_csv.is_file():
                raise FileNotFoundError(f"Reach comparison CSV does not exist: {reach_csv}")
            holdout_sample_ids = [sample_ids[index] for index in test_indices]
            _compare_reach_baseline(
                reach_csv, holdout_sample_ids, test_y, predictions
            )
        best_model = search.best_estimator_
    elif minimum_groups >= 2:
        cv_splits = min(5, minimum_groups)
        search = _search_model(features, labels, groups, cv_splits)
        curve_splitter = StratifiedGroupKFold(
            n_splits=cv_splits, shuffle=True, random_state=42
        )
        curve_train_indices, curve_validation_indices = next(
            curve_splitter.split(features, labels, groups)
        )
        curve_train_labels = labels[curve_train_indices]
        curve_validation_labels = labels[curve_validation_indices]
        if len(np.unique(curve_train_labels)) == 2 and len(
            np.unique(curve_validation_labels)
        ) == 2:
            _save_training_validation_curve(
                features[curve_train_indices],
                curve_train_labels,
                features[curve_validation_indices],
                curve_validation_labels,
                search.best_params_,
                curve_path,
            )
        else:
            print(
                "Could not save training/validation curve: grouped split "
                "does not contain both classes in each partition."
            )
        print(
            "Best CV reachable F1 "
            f"(no separate holdout available): {search.best_score_:.3f}"
        )
        print(f"Best parameters: {search.best_params_}")
        best_model = search.best_estimator_
    else:
        print(
            "Skipping hyperparameter tuning: each class must occur in at least "
            "two distinct images for grouped cross-validation."
        )
        print(
            "Could not save training/validation curve: need reachable and "
            "nothing examples in at least two distinct images each."
        )
        best_model = make_model()

    best_model.fit(features, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(best_model, model_path)
    print(f"Saved model to {model_path}")
    return best_model


def predict_holds(
    model: Pipeline, keypoints: np.ndarray, hold_centers: np.ndarray
) -> list[dict[str, float | bool]]:
    """Predict reachability for each hold center from one COCO-17 pose."""
    centers = np.asarray(hold_centers, dtype=float)
    if centers.size == 0:
        return []
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
        raise ValueError("hold_centers must have shape (N, 2) with finite coordinates")

    features = np.vstack([distances_to_hold(keypoints, center) for center in centers])
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    positive_class = int(np.flatnonzero(model.classes_ == 1)[0])
    return [
        {
            "reachable": bool(prediction),
            "probability": float(probability[positive_class]),
        }
        for prediction, probability in zip(predictions, probabilities)
    ]


def _train_command(args: argparse.Namespace) -> None:
    train_model(
        args.csv, args.model, args.test_size, args.curve_output, args.reach_csv
    )


def _predict_command(args: argparse.Namespace) -> None:
    with args.input.open(encoding="utf-8") as file:
        data = json.load(file)
    if "keypoints" not in data or "holds" not in data:
        raise ValueError("Prediction JSON must contain 'keypoints' and 'holds'")

    model = load(args.model)
    started = time.perf_counter()
    results = predict_holds(model, data["keypoints"], data["holds"])
    prediction_seconds = time.perf_counter() - started
    output = [
        {"hold_index": index, **result}
        for index, result in enumerate(results)
    ]
    print(
        f"Whole-image prediction time (features + model, "
        f"{len(results)} holds): {prediction_seconds * 1000:.3f} ms"
    )
    serialized = json.dumps(output, indent=2)
    if args.output is None:
        print(serialized)
    else:
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"Saved predictions to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train from a labeled distance CSV")
    train_parser.add_argument("csv", type=Path)
    train_parser.add_argument("model", type=Path)
    train_parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="approximate grouped holdout fraction (default: 0.2)",
    )
    train_parser.add_argument(
        "--curve-output",
        type=Path,
        default=None,
        help="path for the training/validation F1 plot (default: alongside the model)",
    )
    train_parser.add_argument(
        "--reach-csv",
        type=Path,
        default=None,
        help="separate raw pose/hold CSV from create_annotations for reach.py comparison",
    )
    train_parser.set_defaults(run=_train_command)

    predict_parser = commands.add_parser("predict", help="predict holds from keypoints JSON")
    predict_parser.add_argument("model", type=Path)
    predict_parser.add_argument("input", type=Path)
    predict_parser.add_argument("--output", type=Path)
    predict_parser.set_defaults(run=_predict_command)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()