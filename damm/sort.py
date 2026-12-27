"""SORT: Simple Online and Realtime Tracking (Bewley et al., 2016).

Written from the description in the paper: predict with a constant-velocity
Kalman filter, match with the Hungarian algorithm on IoU, then update.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), axis=1)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match(a, b, threshold):
    """Hungarian matching; returns index pairs whose IoU reaches the threshold."""
    if not len(a) or not len(b):
        return []
    iou = iou_matrix(a, b)
    rows, cols = linear_sum_assignment(-iou)
    return [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= threshold]


def box_to_z(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w * h, w / max(h, 1e-6)])


def x_to_box(x):
    w = np.sqrt(max(x[2] * x[3], 1e-6))
    h = x[2] / w
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


class Track:
    """State: centre x, centre y, area, aspect ratio and the first three velocities."""

    F = np.eye(7) + np.diag([1, 1, 1], k=4)[:7, :7]
    H = np.eye(4, 7)
    R = np.diag([1.0, 1.0, 10.0, 10.0])
    Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001])

    def __init__(self, box, track_id):
        self.id = track_id
        self.x = np.concatenate([box_to_z(box), np.zeros(3)])
        self.P = np.diag([10.0] * 4 + [10000.0] * 3)
        self.hits, self.missed = 1, 0

    @property
    def box(self):
        return x_to_box(self.x)

    def predict(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.missed += 1

    def update(self, box):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (box_to_z(box) - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.hits += 1
        self.missed = 0


class Sort:
    def __init__(self, max_age=25, min_hits=3, iou_threshold=0.3, max_tracks=None):
        self.max_age, self.min_hits = max_age, min_hits
        self.iou_threshold, self.max_tracks = iou_threshold, max_tracks
        self.tracks, self.next_id, self.frame = [], 1, 0

    def update(self, detections):
        """Take an (N, 4) array of boxes, return a list of (track id, box)."""
        self.frame += 1
        detections = np.asarray(detections, float).reshape(-1, 4)
        for t in self.tracks:
            t.predict()
        pairs = match([t.box for t in self.tracks], detections, self.iou_threshold)
        for r, c in pairs:
            self.tracks[r].update(detections[c])
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        matched = {c for _, c in pairs}
        for c in range(len(detections)):
            if c not in matched and (self.max_tracks is None or len(self.tracks) < self.max_tracks):
                self.tracks.append(Track(detections[c], self.next_id))
                self.next_id += 1
        return [(t.id, t.box) for t in self.tracks if t.missed == 0
                and (t.hits >= self.min_hits or self.frame <= self.min_hits)]


def single_object_accuracy(truth, predicted, threshold=0.5):
    """TA = correctly tracked frames / annotated frames (IoU > 0.5)."""
    correct = sum(1 for f, gt in truth.items()
                  if match([b for _, b in gt], [b for _, b in predicted.get(f, [])], threshold))
    return 100 * correct / max(1, len(truth))


def multi_object_accuracy(truth, predicted, threshold=0.5):
    """MOTA = 1 - (misses + false positives + identity switches) / ground truth."""
    misses = false_positives = switches = total = 0
    last = {}
    for f in sorted(truth):
        gt, pr = truth[f], predicted.get(f, [])
        total += len(gt)
        # Keep last frame's correspondences when they are still valid (CLEAR MOT).
        iou = iou_matrix([b for _, b in gt], [b for _, b in pr])
        pairs = [(g, p) for g, (gid, _) in enumerate(gt) for p, (pid, _) in enumerate(pr)
                 if last.get(gid) == pid and iou[g, p] >= threshold]
        used_g, used_p = {g for g, _ in pairs}, {p for _, p in pairs}
        free_g = [g for g in range(len(gt)) if g not in used_g]
        free_p = [p for p in range(len(pr)) if p not in used_p]
        for r, c in match([gt[g][1] for g in free_g], [pr[p][1] for p in free_p], threshold):
            g, p = free_g[r], free_p[c]
            switches += gt[g][0] in last and last[gt[g][0]] != pr[p][0]
            pairs.append((g, p))
        for g, p in pairs:
            last[gt[g][0]] = pr[p][0]
        misses += len(gt) - len(pairs)
        false_positives += len(pr) - len(pairs)
    return {"MOTA": 100 * (1 - (misses + false_positives + switches) / max(1, total)),
            "misses": misses, "false_positives": false_positives,
            "id_switches": int(switches), "ground_truth": total}
