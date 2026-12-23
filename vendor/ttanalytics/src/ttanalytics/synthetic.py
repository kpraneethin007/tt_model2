"""Render a synthetic rally video with known ground truth.

Used by the tests and as a smoke test of the pipeline before real club footage arrives.
The camera sits behind and above the near end line, the usual club tripod position.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .table import NET_X_CM, TABLE_LENGTH_CM, TABLE_WIDTH_CM

G = 981.0  # cm/s^2
RESTITUTION = 0.85


@dataclass
class Camera:
    width: int = 1280
    height: int = 720
    focal: float = 1000.0
    position: tuple[float, float, float] = (-450.0, TABLE_WIDTH_CM / 2, 480.0)
    target: tuple[float, float, float] = (170.0, TABLE_WIDTH_CM / 2, 0.0)

    def __post_init__(self) -> None:
        c = np.array(self.position, dtype=np.float64)
        fwd = np.array(self.target, dtype=np.float64) - c
        fwd /= np.linalg.norm(fwd)
        up_world = np.array([0.0, 0.0, 1.0])
        # World y grows to the camera's right when seen from behind the near end.
        right = np.cross(up_world, fwd)
        right /= np.linalg.norm(right)
        down = np.cross(right, fwd)
        self._R = np.stack([right, down, fwd])
        self._c = c

    def project(self, pts: np.ndarray) -> np.ndarray:
        p = (np.asarray(pts, dtype=np.float64).reshape(-1, 3) - self._c) @ self._R.T
        u = self.focal * p[:, 0] / p[:, 2] + self.width / 2
        v = self.focal * p[:, 1] / p[:, 2] + self.height / 2
        return np.stack([u, v], axis=1)


@dataclass
class SyntheticRally:
    video: Path
    fps: float
    corners_px: np.ndarray  # near-left, near-right, far-right, far-left
    bounce_frames: list[int] = field(default_factory=list)
    bounce_cm: list[tuple[float, float]] = field(default_factory=list)
    ball_px: dict[int, tuple[float, float]] = field(default_factory=dict)
    shake_px: float = 0.0

    @property
    def corners_arg(self) -> str:
        return ";".join(f"{x:.1f},{y:.1f}" for x, y in self.corners_px)


def _flight(p0: np.ndarray, target: np.ndarray, t_flight: float) -> np.ndarray:
    return (target - p0 - 0.5 * np.array([0, 0, -G]) * t_flight**2) / t_flight


def simulate_rally(shots: int, fps: float, seed: int = 0, gap_s: float = 0.8) -> tuple[np.ndarray, list[int], list[tuple[float, float]]]:
    """Return per-frame 3D ball positions (NaN when no ball), bounce frames and bounce points."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    pos: list[np.ndarray] = [np.full(3, np.nan)] * int(gap_s * fps)
    bounces_f: list[int] = []
    bounces_cm: list[tuple[float, float]] = []
    hit = np.array([-25.0, rng.uniform(40, 110), 25.0])
    for s in range(shots):
        to_far = s % 2 == 0
        bx = rng.uniform(NET_X_CM + 30, TABLE_LENGTH_CM - 15) if to_far else rng.uniform(15, NET_X_CM - 30)
        by = rng.uniform(15, TABLE_WIDTH_CM - 15)
        bounce = np.array([bx, by, 0.0])
        t1 = rng.uniform(0.38, 0.5)
        v = _flight(hit, bounce, t1)
        p = hit.copy()
        t = 0.0
        while t < t1 - 1e-9:
            pos.append(p + v * t + 0.5 * np.array([0, 0, -G]) * t * t)
            t += dt
        bounces_f.append(len(pos))
        bounces_cm.append((bx, by))
        # After the bounce: reflect vertical velocity and fly on to the receiver.
        vb = v + np.array([0, 0, -G]) * t1
        vb[2] = -vb[2] * RESTITUTION
        vb[:2] *= 0.9
        t2 = rng.uniform(0.25, 0.35)
        # first post-bounce frame lands slightly after the bounce instant
        t = (len(pos) * dt) - (bounces_f[-1] * dt)
        while t < t2:
            pos.append(bounce + vb * t + 0.5 * np.array([0, 0, -G]) * t * t)
            t += dt
        hit = pos[-1].copy()
        hit[2] = max(hit[2], 15.0)
    # ball drops away after the last shot (point ends)
    pos.extend([np.full(3, np.nan)] * int(gap_s * fps))
    return np.array(pos), bounces_f, bounces_cm


def render(out_path: str | Path, shots: int = 8, fps: float = 60.0, seed: int = 0,
           cam: Camera | None = None, noise: float = 4.0, ball_radius_cm: float = 2.0,
           shake_px: float = 0.0) -> SyntheticRally:
    """Render a rally. `shake_px` adds handheld camera motion: a random walk of that step size.

    Ground truth (`ball_px`, `corners_px`) stays in the first frame's pixels, which is the
    reference frame the analysis reports in.
    """
    cam = cam or Camera()
    out_path = Path(out_path)
    traj, bounce_frames, bounce_cm = simulate_rally(shots, fps, seed)
    rng = np.random.default_rng(seed + 1)

    corners3 = np.array([[0, 0, 0], [0, TABLE_WIDTH_CM, 0], [TABLE_LENGTH_CM, TABLE_WIDTH_CM, 0], [TABLE_LENGTH_CM, 0, 0]], float)
    corners = cam.project(corners3).astype(np.float32)

    # Static background drawn once.
    bg = np.full((cam.height, cam.width, 3), (60, 55, 50), np.uint8)
    # Static clutter (barriers, other tables, floor marks) so the scene has texture, like a real hall.
    trng = np.random.default_rng(seed + 7)
    for _ in range(60):
        x, y = int(trng.integers(0, cam.width)), int(trng.integers(0, cam.height))
        w, h = int(trng.integers(20, 160)), int(trng.integers(8, 60))
        color = tuple(int(c) for c in trng.integers(30, 110, 3))
        cv2.rectangle(bg, (x, y), (x + w, y + h), color, -1)
    cv2.fillConvexPoly(bg, corners.astype(np.int32), (120, 60, 20))
    cv2.polylines(bg, [corners.astype(np.int32)], True, (235, 235, 235), 2)
    mid = cam.project(np.array([[0, TABLE_WIDTH_CM / 2, 0], [TABLE_LENGTH_CM, TABLE_WIDTH_CM / 2, 0]])).astype(int)
    cv2.line(bg, tuple(mid[0]), tuple(mid[1]), (235, 235, 235), 1)
    net = cam.project(np.array([[NET_X_CM, -15, 0], [NET_X_CM, TABLE_WIDTH_CM + 15, 0],
                                [NET_X_CM, TABLE_WIDTH_CM + 15, 15.25], [NET_X_CM, -15, 15.25]])).astype(np.int32)
    cv2.fillConvexPoly(bg, net, (40, 40, 40))

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (cam.width, cam.height))
    ball_px: dict[int, tuple[float, float]] = {}
    # Handheld shake: a mean-reverting random walk, so the camera wanders but stays on the table.
    shake = np.zeros((len(traj), 2))
    for i in range(1, len(traj)):
        shake[i] = 0.97 * shake[i - 1] + rng.normal(0, shake_px, 2)
    for i, p in enumerate(traj):
        frame = bg.copy()
        # Two "players" swaying side to side behind each end: big moving blobs to ignore.
        for end_x, phase in ((-80.0, 0.0), (TABLE_LENGTH_CM + 80.0, 1.7)):
            cy = TABLE_WIDTH_CM / 2 + 50 * np.sin(i / fps * 2.2 + phase)
            box = cam.project(np.array([[end_x, cy - 25, 0], [end_x, cy + 25, 0], [end_x, cy + 25, 150], [end_x, cy - 25, 150]]))
            cv2.fillConvexPoly(frame, box.astype(np.int32), (70, 90, 160))
        if not np.isnan(p).any():
            uv = cam.project(p[None])[0]
            edge = cam.project((p + np.array([0, ball_radius_cm, 0]))[None])[0]
            r = max(2, int(round(abs(edge[0] - uv[0]))))
            cv2.circle(frame, (int(round(uv[0])), int(round(uv[1]))), r, (245, 245, 245), -1, cv2.LINE_AA)
            ball_px[i] = (float(uv[0]), float(uv[1]))
        if shake_px:
            m = np.float32([[1, 0, shake[i, 0]], [0, 1, shake[i, 1]]])
            frame = cv2.warpAffine(frame, m, (cam.width, cam.height), borderMode=cv2.BORDER_REPLICATE)
        if noise:
            n = rng.normal(0, noise, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + n, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()
    return SyntheticRally(out_path, fps, corners, bounce_frames, bounce_cm, ball_px, shake_px)
