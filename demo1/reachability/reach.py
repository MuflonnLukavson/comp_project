"""
Fast reachability of holds from COCO-17 pose keypoints (2D, image plane).

For a two-link arm the yes/no reach question is closed form: a hand can reach a point if it is within
(upper arm + forearm + a bit of hand) of the shoulder. That is one vectorised distance comparison for
ALL holds, no iterative solver.

    from reach import LimbTracker, hold_geometry, pick_person, reachable_holds

    tracker = LimbTracker()                       # create once, keep across frames
    centroids, radii = hold_geometry(holds)       # holds = list of (N,2) polygons

    kxy = pose_result.keypoints.xy.cpu().numpy()
    kcf = pose_result.keypoints.conf.cpu().numpy()
    i = pick_person(kxy, kcf)
    if i is not None:
        tracker.update(kxy[i], kcf[i])
        slack = reachable_holds(kxy[i], kcf[i], centroids, radii, tracker, margin=1.15)
        reachable_right_hand = slack["right_hand"] >= 0      # bool per hold, None if the limb is not visible

`slack` is (reach - distance) / reach: 1 = at the shoulder, 0 = exactly at the limit, <0 = out of reach.
It is also a good feature if you later learn reachability on top of geometry.

Limitations: 2D only. It assumes the wall faces the camera roughly, since an arm pointing toward the camera
looks shorter. Limb lengths are therefore a high percentile over recent frames, not the current frame.
"""
from collections import deque

import cv2
import numpy as np

L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP = 11, 12

# name: (root, mid, end, upper segment, lower segment)
CHAINS = {
    "left_hand": (L_SHO, L_ELB, L_WRI, "upper_arm", "forearm"),
    "right_hand": (R_SHO, R_ELB, R_WRI, "upper_arm", "forearm"),
}

# Rough anthropometric priors in torso lengths (shoulder midpoint to hip midpoint). Only used until real
# limb lengths have been observed. Approximate, tune them if you like.
PRIOR = {"upper_arm": 0.62, "forearm": 0.49}
# What the hand adds beyond the wrist keypoint, as a fraction of (upper + lower) length
EXT_FRAC = 0.16


class LimbTracker:
    """Keeps a running estimate of limb segment lengths (pooled left+right) for one climber."""

    def __init__(self, window=90, min_obs=15, pct=90, min_conf=0.4):
        self.hist = {k: deque(maxlen=window) for k in PRIOR}
        self.min_obs, self.pct, self.min_conf = min_obs, pct, min_conf

    def update(self, kxy, kconf):
        for _, (a, b, c, up, lo) in CHAINS.items():
            if min(kconf[a], kconf[b], kconf[c]) >= self.min_conf:
                self.hist[up].append(np.linalg.norm(kxy[b] - kxy[a]))
                self.hist[lo].append(np.linalg.norm(kxy[c] - kxy[b]))

    def torso(self, kxy, kconf):
        idx = [L_SHO, R_SHO, L_HIP, R_HIP]
        if (kconf[idx] >= self.min_conf).all():
            return float(np.linalg.norm(kxy[[L_SHO, R_SHO]].mean(0) - kxy[[L_HIP, R_HIP]].mean(0)))
        return None

    def lengths(self, name, kxy, kconf):
        """(upper, lower) segment length in pixels, or None if nothing to estimate from."""
        _, _, _, up, lo = CHAINS[name]
        if len(self.hist[up]) >= self.min_obs and len(self.hist[lo]) >= self.min_obs:
            return (float(np.percentile(self.hist[up], self.pct)),
                    float(np.percentile(self.hist[lo], self.pct)))
        t = self.torso(kxy, kconf)
        return None if t is None else (PRIOR[up] * t, PRIOR[lo] * t)


def hold_geometry(polys):
    """centroids (N,2) and equivalent radii (N,) of hold polygons."""
    if not polys:
        return np.zeros((0, 2)), np.zeros(0)
    c = np.array([(p.min(0) + p.max(0)) / 2 for p in polys])
    r = np.array([np.sqrt(max(cv2.contourArea(p.astype(np.float32)), 1.0) / np.pi) for p in polys])
    return c, r


def pick_person(kxy, kconf):
    """Index of the most confidently detected person, or None."""
    return int(np.argmax(kconf.sum(1))) if len(kxy) else None


def reachable_holds(kxy, kconf, centroids, radii, tracker, margin=1.15, min_conf=0.4):
    """Normalised slack per hold for each hand: (reach - distance_to_hold_edge) / reach.
    margin > 1 allows for leaning / shifting the torso; 1.0 = shoulder stays put.
    A hand whose shoulder is not visible gives None."""
    out = {}
    for name, (root, _, _, _, _) in CHAINS.items():
        if kconf[root] < min_conf:
            out[name] = None
            continue
        L = tracker.lengths(name, kxy, kconf)
        if L is None:
            out[name] = None
            continue
        ext = EXT_FRAC * (L[0] + L[1])
        reach = (L[0] + L[1] + ext) * margin
        d = np.linalg.norm(centroids - kxy[root], axis=1) - radii       # to the hold's edge, not its centre
        out[name] = (reach - d) / reach
    return out


def two_link_elbow(root, target, l1, l2, bend=1):
    """Closed-form planar IK: elbow (or knee) position that puts the end on `target`, or None if out of reach.
    bend = +1 / -1 picks which side the elbow points to. Only needed for drawing the pose, not for reachability."""
    v = np.asarray(target, float) - np.asarray(root, float)
    d = np.linalg.norm(v)
    if d == 0 or d > l1 + l2 or d < abs(l1 - l2):
        return None
    a = (l1**2 - l2**2 + d**2) / (2 * d)
    h = np.sqrt(max(l1**2 - a**2, 0.0))
    return np.asarray(root, float) + v * (a / d) + bend * h * np.array([-v[1], v[0]]) / d