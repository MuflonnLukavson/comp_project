import numpy as np
from scipy.optimize import least_squares


# COCO keypoint indices
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10

LEFT_HIP = 11
RIGHT_HIP = 12

LEFT_KNEE = 13
RIGHT_KNEE = 14

LEFT_ANKLE = 15
RIGHT_ANKLE = 16

HAND_FOREARM_RATIO = 0.65
MAX_CHEST_ROTATION = np.deg2rad(80)


def distance(a, b):
    return np.linalg.norm(a - b)


def angle(a, b, c):
    """
    Calculate angle ABC in radians.
    """
    v1 = a - b
    v2 = c - b

    denominator = np.linalg.norm(v1) * np.linalg.norm(v2)

    if denominator < 1e-8:
        return 0.0

    cosine = np.dot(v1, v2) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.arccos(cosine)


def angle_penalty(value, minimum, maximum):
    """
    Return zero when an angle is within its allowed range.
    """
    return max(0.0, minimum - value) + max(0.0, value - maximum)


class ClimbingIK:

    def __init__(self, keypoints, foot_contacts=None):
        """
        Parameters
        ----------
        keypoints:
            YOLO-Pose keypoints, shape (17, 2).

        foot_contacts:
            Optional dictionary:
            {
                "left": np.array([x, y]),
                "right": np.array([x, y])
            }

            If omitted, ankle positions are used as
            approximations of foot contact positions.
        """

        self.kp = np.asarray(keypoints, dtype=float)

        # Initial body configuration
        self.initial = {
            "lh": self.kp[LEFT_HIP].copy(),
            "rh": self.kp[RIGHT_HIP].copy(),

            "lk": self.kp[LEFT_KNEE].copy(),
            "rk": self.kp[RIGHT_KNEE].copy(),

            "ls": self.kp[LEFT_SHOULDER].copy(),
            "rs": self.kp[RIGHT_SHOULDER].copy(),
        }

        # Fixed foot contact points
        if foot_contacts is None:
            self.feet = {
                "left": self.kp[LEFT_ANKLE].copy(),
                "right": self.kp[RIGHT_ANKLE].copy()
            }
        else:
            self.feet = {
                "left": np.asarray(
                    foot_contacts["left"], dtype=float
                ),
                "right": np.asarray(
                    foot_contacts["right"], dtype=float
                )
            }

        # Measure segment lengths from initial pose
        self.lengths = {
            "left_upper_leg": distance(
                self.initial["lh"], self.initial["lk"]
            ),

            "left_lower_leg": distance(
                self.initial["lk"], self.feet["left"]
            ),

            "right_upper_leg": distance(
                self.initial["rh"], self.initial["rk"]
            ),

            "right_lower_leg": distance(
                self.initial["rk"], self.feet["right"]
            ),

            "torso": distance(
                (self.initial["lh"] + self.initial["rh"]) / 2,
                (self.initial["ls"] + self.initial["rs"]) / 2
            ),

            "hip_width": distance(
                self.initial["lh"], self.initial["rh"]
            ),

            "shoulder_width": distance(
                self.initial["ls"], self.initial["rs"]
            ),
        }

        self.initial_elbows = {
            "left": self.kp[LEFT_ELBOW].copy(),
            "right": self.kp[RIGHT_ELBOW].copy()
        }

        self.initial_wrists = {
            "left": self.kp[LEFT_WRIST].copy(),
            "right": self.kp[RIGHT_WRIST].copy()
        }

        self.arm_lengths = {}

        for side in ("left", "right"):
            shoulder = self.kp[
                LEFT_SHOULDER if side == "left"
                else RIGHT_SHOULDER
            ]

            elbow = self.kp[
                LEFT_ELBOW if side == "left"
                else RIGHT_ELBOW
            ]

            wrist = self.kp[
                LEFT_WRIST if side == "left"
                else RIGHT_WRIST
            ]

            self.arm_lengths[side] = {
                "upper": distance(shoulder, elbow),
                "lower": distance(elbow, wrist)
            }

        # Estimate hand length relative to forearm length
        self.hand_lengths = {
            side: HAND_FOREARM_RATIO * self.arm_lengths[side]["lower"]
            for side in ("left", "right")
        }         

    def _pack_initial(self, side):
        anchor_side = "right" if side == "left" else "left"
        values = [
            self.initial["lh"],
            self.initial["rh"],
            self.initial["lk"],
            self.initial["rk"],
            self.initial["ls"],
            self.initial["rs"],
            self.initial_elbows[side],
            self.initial_wrists[side],
            self.initial_elbows[anchor_side]
        ]
        return np.concatenate(values)

    def _unpack(self, x):
        points = x.reshape(9, 2)
        return {
            "lh": points[0],
            "rh": points[1],
            "lk": points[2],
            "rk": points[3],
            "ls": points[4],
            "rs": points[5],
            "elbow": points[6],
            "wrist": points[7],
            "anchor_elbow": points[8]
        }

    def _chest_rotation(self, left_shoulder, right_shoulder):
        initial_axis = self.initial["rs"] - self.initial["ls"]
        current_axis = right_shoulder - left_shoulder
        cross = initial_axis[0] * current_axis[1] - initial_axis[1] * current_axis[0]
        dot = np.dot(initial_axis, current_axis)
        return abs(np.arctan2(cross, dot))

    def _residuals(self, x, target, side):
        p = self._unpack(x)
        lh, rh = p["lh"], p["rh"]
        lk, rk = p["lk"], p["rk"]
        ls, rs = p["ls"], p["rs"]
        elbow, wrist = p["elbow"], p["wrist"]
        anchor_elbow = p["anchor_elbow"]

        left_foot, right_foot = self.feet["left"], self.feet["right"]
        anchor_side = "right" if side == "left" else "left"
        shoulder = ls if side == "left" else rs
        anchor_shoulder = rs if anchor_side == "right" else ls
        anchor_wrist = self.initial_wrists[anchor_side]
        arm = self.arm_lengths[side]
        anchor_arm = self.arm_lengths[anchor_side]

        residuals = [
            distance(lh, lk) - self.lengths["left_upper_leg"],
            distance(lk, left_foot) - self.lengths["left_lower_leg"],
            distance(rh, rk) - self.lengths["right_upper_leg"],
            distance(rk, right_foot) - self.lengths["right_lower_leg"],
            distance((lh + rh) / 2, (ls + rs) / 2) - self.lengths["torso"],
            distance(lh, rh) - self.lengths["hip_width"],
            distance(ls, rs) - self.lengths["shoulder_width"],
            distance(shoulder, elbow) - arm["upper"],
            distance(elbow, wrist) - arm["lower"],
            distance(anchor_shoulder, anchor_elbow) - anchor_arm["upper"],
            distance(anchor_elbow, anchor_wrist) - anchor_arm["lower"],
            max(0.0, distance(wrist, target) - self.hand_lengths[side]),
            100 * angle_penalty(
                self._chest_rotation(ls, rs), 0.0, MAX_CHEST_ROTATION
            )
        ]

        left_knee_angle = angle(lh, lk, left_foot)
        right_knee_angle = angle(rh, rk, right_foot)
        elbow_angle = angle(shoulder, elbow, wrist)
        anchor_elbow_angle = angle(
            anchor_shoulder, anchor_elbow, anchor_wrist
        )
        min_knee, max_knee = np.deg2rad(35), np.deg2rad(175)
        min_elbow, max_elbow = np.deg2rad(25), np.deg2rad(175)

        residuals.extend([
            100 * angle_penalty(left_knee_angle, min_knee, max_knee),
            100 * angle_penalty(right_knee_angle, min_knee, max_knee),
            100 * angle_penalty(elbow_angle, min_elbow, max_elbow),
            100 * angle_penalty(anchor_elbow_angle, min_elbow, max_elbow)
        ])
        return np.asarray(residuals)

    def check_reachability(self, target, side="left", tolerance=5.0):
        target = np.asarray(target, dtype=float)
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")

        result = least_squares(
            self._residuals,
            self._pack_initial(side),
            args=(target, side),
            max_nfev=150,
            ftol=1e-5,
            xtol=1e-5,
            gtol=1e-5
        )
        p = self._unpack(result.x)

        anchor_side = "right" if side == "left" else "left"
        shoulder = p["ls"] if side == "left" else p["rs"]
        anchor_shoulder = p["rs"] if anchor_side == "right" else p["ls"]
        anchor_wrist = self.initial_wrists[anchor_side]
        arm = self.arm_lengths[side]
        anchor_arm = self.arm_lengths[anchor_side]

        errors = [
            abs(distance(p["lh"], p["lk"]) - self.lengths["left_upper_leg"]),
            abs(distance(p["lk"], self.feet["left"]) - self.lengths["left_lower_leg"]),
            abs(distance(p["rh"], p["rk"]) - self.lengths["right_upper_leg"]),
            abs(distance(p["rk"], self.feet["right"]) - self.lengths["right_lower_leg"]),
            abs(distance((p["lh"] + p["rh"]) / 2,
                         (p["ls"] + p["rs"]) / 2) - self.lengths["torso"]),
            abs(distance(p["lh"], p["rh"]) - self.lengths["hip_width"]),
            abs(distance(p["ls"], p["rs"]) - self.lengths["shoulder_width"]),
            abs(distance(shoulder, p["elbow"]) - arm["upper"]),
            abs(distance(p["elbow"], p["wrist"]) - arm["lower"]),
            abs(distance(anchor_shoulder, p["anchor_elbow"]) - anchor_arm["upper"]),
            abs(distance(p["anchor_elbow"], anchor_wrist) - anchor_arm["lower"]),
            max(0.0, distance(p["wrist"], target) - self.hand_lengths[side])
        ]
        max_error = max(errors)

        left_knee_angle = angle(p["lh"], p["lk"], self.feet["left"])
        right_knee_angle = angle(p["rh"], p["rk"], self.feet["right"])
        elbow_angle = angle(shoulder, p["elbow"], p["wrist"])
        anchor_elbow_angle = angle(
            anchor_shoulder, p["anchor_elbow"], anchor_wrist
        )
        chest_rotation = self._chest_rotation(p["ls"], p["rs"])
        angles_valid = (
            np.deg2rad(35) <= left_knee_angle <= np.deg2rad(175)
            and np.deg2rad(35) <= right_knee_angle <= np.deg2rad(175)
            and np.deg2rad(25) <= elbow_angle <= np.deg2rad(175)
            and np.deg2rad(25) <= anchor_elbow_angle <= np.deg2rad(175)
            and chest_rotation <= MAX_CHEST_ROTATION
        )
        reachable = result.success and max_error <= tolerance and angles_valid
        return {
            "reachable": reachable,
            "error": max_error,
            "configuration": p,
            "optimized_points": p,
            "angles_valid": angles_valid,
            "chest_rotation_degrees": np.rad2deg(chest_rotation)
        }

