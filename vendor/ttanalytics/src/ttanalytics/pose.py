"""Player pose estimation (optional dependency).

Uses RTMPose through rtmlib (Apache-2.0). Install with `pip install -e .[pose]`.
The first run downloads the ONNX models (a few hundred MB) from OpenMMLab.

Each sampled frame yields up to two players, chosen by where they stand relative to the
table: the near player is the person behind the near end, the far player the person behind
the far end. A person's position is their hip midpoint mapped onto the table plane; hips are
roughly at table height, so this mapping is close to where they stand. The umpire sits beside
the net and spectators or players at other tables stand off to the side or far away, so they
fall outside both end zones. "near" and "far" are ends, not people: players change ends
between games.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .table import TABLE_LENGTH_CM, TABLE_WIDTH_CM, TableCalibration

# End zones in table cm (x along the table from the near end, y across it).
OVER_TABLE_CM = 50.0  # a player may lean or step this far over their end line
BEHIND_TABLE_CM = 450.0  # and stand up to this far back
SIDE_MARGIN_CM = 120.0  # and this far out past the sidelines
LEFT_HIP, RIGHT_HIP = 11, 12

COCO_KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


@dataclass
class PlayerPose:
    frame: int
    t: float
    player: str  # "near" or "far"
    keypoints: np.ndarray  # (17, 2) pixels
    scores: np.ndarray  # (17,)

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "t": round(self.t, 3),
            "player": self.player,
            "keypoints": np.round(self.keypoints, 1).tolist(),
            "scores": np.round(self.scores, 3).tolist(),
        }


def available() -> bool:
    try:
        import rtmlib  # noqa: F401
        return True
    except ImportError:
        return False


class PoseEstimator:
    def __init__(self, mode: str = "balanced", device: str = "cpu") -> None:
        from rtmlib import Body

        self._body = Body(mode=mode, backend="onnxruntime", device=device, to_openpose=False)

    def players(self, frame_idx: int, t: float, frame: np.ndarray, cal: TableCalibration | None,
                H_to_ref: np.ndarray | None = None) -> list[PlayerPose]:
        """Poses of the two players, keypoints in reference-frame pixels (frame pixels if no H)."""
        keypoints, scores = self._body(frame)
        if keypoints is None or len(keypoints) == 0:
            return []
        kps = [np.asarray(k, dtype=np.float32) for k in keypoints]
        if H_to_ref is not None:
            from .camera import apply

            kps = [apply(H_to_ref, k).astype(np.float32) for k in kps]
        scs = [np.asarray(s, dtype=np.float32) for s in scores]
        if cal is None:
            return choose_single_player(frame_idx, t, kps, scs)
        return choose_players(frame_idx, t, kps, scs, cal)


def end_of(hip_cm: np.ndarray) -> tuple[str, float] | None:
    """Which end zone a table-plane position is in, and its distance to that end's centre."""
    x, y = float(hip_cm[0]), float(hip_cm[1])
    if abs(y - TABLE_WIDTH_CM / 2) > TABLE_WIDTH_CM / 2 + SIDE_MARGIN_CM:
        return None
    if -BEHIND_TABLE_CM <= x <= OVER_TABLE_CM:
        return "near", float(np.hypot(x, y - TABLE_WIDTH_CM / 2))
    if TABLE_LENGTH_CM - OVER_TABLE_CM <= x <= TABLE_LENGTH_CM + BEHIND_TABLE_CM:
        return "far", float(np.hypot(x - TABLE_LENGTH_CM, y - TABLE_WIDTH_CM / 2))
    return None


def choose_players(frame_idx: int, t: float, keypoints: list[np.ndarray], scores: list[np.ndarray],
                   cal: TableCalibration | None, min_score: float = 0.3) -> list[PlayerPose]:
    """Pick at most one person per end: the one closest to that end of the table."""
    if cal is None:
        raise ValueError("Choosing players needs the table calibration")
    best: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    for kp, sc in zip(keypoints, scores):
        if (sc > min_score).sum() < 6 or min(sc[LEFT_HIP], sc[RIGHT_HIP]) < min_score:
            continue
        hip_px = (kp[LEFT_HIP] + kp[RIGHT_HIP]) / 2
        zone = end_of(cal.to_table(hip_px[None])[0])
        if zone is None:
            continue
        end, dist = zone
        if end not in best or dist < best[end][0]:
            best[end] = (dist, kp, sc)
    return [PlayerPose(frame_idx, t, end, best[end][1], best[end][2]) for end in ("near", "far") if end in best]


def choose_single_player(frame_idx, t, keypoints, scores):
    """Uncalibrated, fixed-camera solo practice. Reject ambiguous detections."""
    if len(keypoints) != 1 or len(scores) != 1:
        return []
    kp, sc = np.asarray(keypoints[0]), np.asarray(scores[0])
    if kp.shape != (17, 2) or sc.shape != (17,):
        return []
    visible = np.isfinite(kp).all(axis=1) & np.isfinite(sc) & (sc >= .5)
    if visible.sum() < 6 or not visible[[5, 6, 11, 12]].all():
        return []
    # Reuse the first report slot; the API labels it as solo, not a table end.
    return [PlayerPose(frame_idx, t, "near", kp, sc)]
