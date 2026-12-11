import cv2
import random
import mediapipe as mp
from ultralytics import YOLO
import numpy as np
from pathlib import Path

from reachability.inverse_kinematics import ClimbingIK


# ============================================================
# MODELS
# ============================================================

hold_model = YOLO(
    "runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt"
)


PROJECT_DIR = Path(__file__).resolve().parent
POSE_MODEL = str(PROJECT_DIR / "models" / "pose_landmarker_full.task")

src = "/home/lucky/ru_erasmus/comp/project/IMG_1010.jpg"
out = "pred_pose_img.jpg"

predict_options = {
    "imgsz": 640,
    "conf": 0.15,
    "max_det": 300,
    "device": 0
}


# ============================================================
# MEDIAPIPE POSE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def mediapipe_to_coco(landmarks, width, height):
    """
    Convert MediaPipe's 33 landmarks into YOLO's 17 COCO keypoints.
    """

    mapping = {
        0: 0,       # Nose
        1: 2,       # Left eye
        2: 5,       # Right eye
        3: 7,       # Left ear
        4: 8,       # Right ear
        5: 11,      # Left shoulder
        6: 12,      # Right shoulder
        7: 13,      # Left elbow
        8: 14,      # Right elbow
        9: 15,      # Left wrist
        10: 16,     # Right wrist
        11: 23,     # Left hip
        12: 24,     # Right hip
        13: 25,     # Left knee
        14: 26,     # Right knee
        15: 27,     # Left ankle
        16: 28,     # Right ankle
    }

    keypoints = np.zeros((17, 2), dtype=np.float32)

    for coco_idx, mp_idx in mapping.items():
        landmark = landmarks[mp_idx]

        keypoints[coco_idx] = [
            landmark.x * width,
            landmark.y * height
        ]

    return keypoints


def draw_mediapipe_pose(img, landmarks, width, height):
    points = []

    for lm in landmarks:
        points.append((
            int(lm.x * width),
            int(lm.y * height)
        ))

    connections = [
        (11, 12),
        (11, 13), (13, 15),
        (12, 14), (14, 16),
        (11, 23), (12, 24),
        (23, 24),
        (23, 25), (25, 27),
        (24, 26), (26, 28)
    ]

    for start, end in connections:
        cv2.line(
            img,
            points[start],
            points[end],
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    for idx in range(11, 29):
        cv2.circle(
            img,
            points[idx],
            4,
            (0, 0, 255),
            -1,
            cv2.LINE_AA
        )

    return img


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def polygon_centroid(poly):
    moments = cv2.moments(poly.astype(np.float32))

    if abs(moments["m00"]) < 1e-6:
        return None

    x = moments["m10"] / moments["m00"]
    y = moments["m01"] / moments["m00"]

    return np.array([x, y], dtype=np.float32)


def closest_point_on_polygon(point, polygon):
    polygon = np.asarray(polygon, dtype=float)
    point = np.asarray(point, dtype=float)

    best_point = None
    min_distance = float("inf")

    for i in range(len(polygon)):
        a = polygon[i]
        b = polygon[(i + 1) % len(polygon)]

        ab = b - a

        t = np.dot(point - a, ab) / (
            np.dot(ab, ab) + 1e-8
        )

        t = np.clip(t, 0.0, 1.0)

        candidate = a + t * ab
        d = np.linalg.norm(point - candidate)

        if d < min_distance:
            min_distance = d
            best_point = candidate

    return best_point


def is_touching(wrist, hold_center, threshold=35):
    return np.linalg.norm(wrist - hold_center) < threshold


# ============================================================
# DRAW REACHABLE SKELETON
# ============================================================

def draw_reachable_skeleton(output, configuration, ik, side):

    points = {
        "lh": configuration["lh"],
        "rh": configuration["rh"],
        "lk": configuration["lk"],
        "rk": configuration["rk"],
        "ls": configuration["ls"],
        "rs": configuration["rs"],

        "left_elbow": configuration["elbow"]
        if side == "left"
        else configuration["anchor_elbow"],

        "right_elbow": configuration["elbow"]
        if side == "right"
        else configuration["anchor_elbow"],

        "left_wrist": configuration["wrist"]
        if side == "left"
        else ik.initial_wrists["left"],

        "right_wrist": configuration["wrist"]
        if side == "right"
        else ik.initial_wrists["right"],

        "left_foot": ik.feet["left"],
        "right_foot": ik.feet["right"]
    }

    bones = [
        ("ls", "rs"),
        ("lh", "rh"),
        ("lh", "ls"),
        ("rh", "rs"),
        ("ls", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("rs", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("lh", "lk"),
        ("lk", "left_foot"),
        ("rh", "rk"),
        ("rk", "right_foot")
    ]

    color = {
        "left": (255, 0, 255),
        "right": (255, 255, 0)
    }[side]

    for start, end in bones:
        start_point = tuple(np.rint(points[start]).astype(int))
        end_point = tuple(np.rint(points[end]).astype(int))

        cv2.line(
            output,
            start_point,
            end_point,
            color,
            2,
            cv2.LINE_AA
        )

    for point in points.values():
        center = tuple(np.rint(point).astype(int))

        cv2.circle(
            output,
            center,
            3,
            color,
            -1,
            cv2.LINE_AA
        )


# ============================================================
# LOAD IMAGE AND DETECT HOLDS
# ============================================================

img = cv2.imread(src)

if img is None:
    raise FileNotFoundError(f"Could not read image: {src}")

height, width = img.shape[:2]

hold_result = hold_model.predict(
    src,
    retina_masks=True,
    **predict_options
)[0]


# ============================================================
# MEDIAPIPE INFERENCE
# ============================================================

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=POSE_MODEL
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
)

with PoseLandmarker.create_from_options(options) as landmarker:
    pose_result = landmarker.detect(mp_image)


if not pose_result.pose_landmarks:
    raise RuntimeError("MediaPipe did not detect a person.")

mp_landmarks = pose_result.pose_landmarks[0]

# Check visibility of important joints
required_landmarks = [
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28
]

for idx in required_landmarks:
    if mp_landmarks[idx].visibility < 0.5:
        print(f"Warning: Landmark {idx} has low visibility.")


# Convert to COCO format for existing IK implementation
keypoints = mediapipe_to_coco(
    mp_landmarks,
    width,
    height
)

ik = ClimbingIK(keypoints)

output = draw_mediapipe_pose(
    img.copy(),
    mp_landmarks,
    width,
    height
)


# ============================================================
# INVERSE KINEMATICS REACHABILITY
# ============================================================

reachable_solutions = []

for hold_id, poly in enumerate(hold_result.masks.xy):

    if len(poly) < 3:
        continue

    center = polygon_centroid(poly)

    if center is None:
        continue

    left_wrist = keypoints[9]
    right_wrist = keypoints[10]

    left_touching = is_touching(left_wrist, center)
    right_touching = is_touching(right_wrist, center)

    left_result = None
    right_result = None

    if left_touching or right_touching:

        color = (0, 255, 0)
        label = "REACHABLE"

        if left_touching and right_touching:
            arm = "BOTH"
        elif left_touching:
            arm = "LEFT"
        else:
            arm = "RIGHT"

    else:

        left_target = closest_point_on_polygon(
            left_wrist, poly
        )

        right_target = closest_point_on_polygon(
            right_wrist, poly
        )

        left_result = ik.check_reachability(
            left_target,
            side="left"
        )

        right_result = ik.check_reachability(
            right_target,
            side="right"
        )

        left_reachable = left_result["reachable"]
        right_reachable = right_result["reachable"]

    # Determine classification
    if left_touching or right_touching:
        pass

    elif left_reachable or right_reachable:

        color = (0, 255, 0)
        label = "REACHABLE"

        if left_reachable and right_reachable:
            arm = "BOTH"
        elif left_reachable:
            arm = "LEFT"
        else:
            arm = "RIGHT"

    else:

        color = (0, 0, 255)
        label = "UNREACHABLE"
        arm = "-"

    # Save reachable configurations
    for side, result in (
        ("left", left_result),
        ("right", right_result)
    ):
        if result is not None and result["reachable"]:
            reachable_solutions.append(
                (result["configuration"], side)
            )

    # Draw hold
    pts = poly.astype(np.int32)

    cv2.polylines(
        output,
        [pts],
        True,
        color,
        3
    )

    center_int = tuple(center.astype(int))

    cv2.circle(
        output,
        center_int,
        5,
        color,
        -1
    )


# ============================================================
# DRAW RANDOM REACHABLE CONFIGURATION
# ============================================================

if reachable_solutions:

    configuration, side = random.choice(
        reachable_solutions
    )

    draw_reachable_skeleton(
        output,
        configuration,
        ik,
        side
    )


# ============================================================
# SAVE OUTPUT
# ============================================================

if not cv2.imwrite(out, output):
    raise OSError(f"Could not save prediction image to {out}")

print(f"Saved hold and pose predictions to {out}")
