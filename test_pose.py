import cv2
import random
from ultralytics import YOLO
import numpy as np
from reachability.inverse_kinematics import ClimbingIK


hold_model = YOLO("runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt")
pose_model = YOLO("yolo11n-pose.pt")

src = "/home/lucky/ru_erasmus/comp/project/IMG_1010.jpg"
out = "pred_pose_img.jpg"

# src = "people_finetune_dataset/images/val/IMG_1023.png"

predict_options = {"imgsz": 640, "conf": 0.15, "max_det": 300, "device": 0}
hold_result = hold_model.predict(src, retina_masks=True, **predict_options)[0]
pose_result = pose_model.predict(src, **predict_options)[0]

img = cv2.imread(src)
if img is None:
    raise FileNotFoundError(f"Could not read image: {src}")

keypoints = pose_result.keypoints.xy[0].cpu().numpy()
ik = ClimbingIK(keypoints)


output = pose_result.plot(img=img)






def polygon_centroid(poly):
    """
    Calculate the centroid of a polygon.

    Parameters:
        poly: NumPy array of polygon vertices (N, 2).

    Returns:
        NumPy array [x, y], or None if invalid.
    """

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


def draw_reachability_boundaries(output, ik, keypoints, grid_step=40):
    height, width = output.shape[:2]
    grid_height = int(np.ceil(height / grid_step))
    grid_width = int(np.ceil(width / grid_step))
    person_points = keypoints[5:17]
    max_arm_reach = max(
        lengths["upper"] + lengths["lower"] + ik.hand_lengths[side]
        for side, lengths in ik.arm_lengths.items()
    )

    x_min = max(0, int(np.min(person_points[:, 0]) - max_arm_reach))
    x_max = min(width, int(np.max(person_points[:, 0]) + max_arm_reach))
    y_min = max(0, int(np.min(person_points[:, 1]) - max_arm_reach))
    y_max = min(height, int(np.max(person_points[:, 1]) + max_arm_reach))

    masks = {
        "left": np.zeros((grid_height, grid_width), dtype=np.uint8),
        "right": np.zeros((grid_height, grid_width), dtype=np.uint8),
    }

    for y in range(y_min, y_max, grid_step):
        grid_y = y // grid_step
        for x in range(x_min, x_max, grid_step):
            grid_x = x // grid_step
            target = np.array([x, y], dtype=float)

            for side in masks:
                if ik.check_reachability(target, side=side)["reachable"]:
                    masks[side][grid_y, grid_x] = 255

    # left: magenta , right: cyan
    colors = {"left": (255, 0, 255), "right": (255, 255, 0)}
    for side, grid_mask in masks.items():
        full_mask = cv2.resize(
            grid_mask, (width, height), interpolation=cv2.INTER_LINEAR
        )
        full_mask = cv2.GaussianBlur(full_mask, (9, 9), 0)
        _, full_mask = cv2.threshold(full_mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(output, contours, -1, colors[side], 2)


def draw_reachable_skeleton(output, configuration, ik, side):
    anchor_side = "right" if side == "left" else "left"
    points = {
        "lh": configuration["lh"],
        "rh": configuration["rh"],
        "lk": configuration["lk"],
        "rk": configuration["rk"],
        "ls": configuration["ls"],
        "rs": configuration["rs"],
        "left_elbow": configuration["elbow"] if side == "left" else configuration["anchor_elbow"],
        "right_elbow": configuration["elbow"] if side == "right" else configuration["anchor_elbow"],
        "left_wrist": configuration["wrist"] if side == "left" else ik.initial_wrists["left"],
        "right_wrist": configuration["wrist"] if side == "right" else ik.initial_wrists["right"],
        "left_foot": ik.feet["left"],
        "right_foot": ik.feet["right"]
    }
    bones = [
        ("ls", "rs"), ("lh", "rh"), ("lh", "ls"), ("rh", "rs"),
        ("ls", "left_elbow"), ("left_elbow", "left_wrist"),
        ("rs", "right_elbow"), ("right_elbow", "right_wrist"),
        ("lh", "lk"), ("lk", "left_foot"),
        ("rh", "rk"), ("rk", "right_foot")
    ]
    color = {"left": (255, 0, 255), "right": (255, 255, 0)}[side]

    for start, end in bones:
        start_point = tuple(np.rint(points[start]).astype(int))
        end_point = tuple(np.rint(points[end]).astype(int))
        cv2.line(output, start_point, end_point, color, 2, cv2.LINE_AA)

    for point in points.values():
        center = tuple(np.rint(point).astype(int))
        cv2.circle(output, center, 3, color, -1, cv2.LINE_AA)




# ============================================================
# INVERSE KINEMATICS REACHABILITY
# ============================================================

# draw_reachability_boundaries(output, ik, keypoints)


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
        left_target = closest_point_on_polygon(left_wrist, poly)
        right_target = closest_point_on_polygon(right_wrist, poly)

        left_result = ik.check_reachability(left_target, side="left")
        right_result = ik.check_reachability(right_target, side="right")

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

    for side, result in (("left", left_result), ("right", right_result)):
        if result is not None and result["reachable"]:
            reachable_solutions.append((result["configuration"], side))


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

    # cv2.putText(
    #     output,
    #     f"H{hold_id}: {label} ({arm})",
    #     (center_int[0] + 5, center_int[1] - 5),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     0.45,
    #     color,
    #     2
    # ), 4

if reachable_solutions:
    configuration, side = random.choice(reachable_solutions)
    draw_reachable_skeleton(output, configuration, ik, side)

if not cv2.imwrite(out, output):
    raise OSError(f"Could not save prediction image to {out}")
print(f"Saved hold and pose predictions to {out}")
