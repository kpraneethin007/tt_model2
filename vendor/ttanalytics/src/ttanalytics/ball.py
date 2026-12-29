"""Ball detection and tracking.

Phase 0 ships a classical baseline: motion + colour + blob shape give candidates per
frame, which are linked into tracklets; fast, long tracklets are kept as the ball. It needs no GPU and no training data, so it tells us quickly how hard club
footage is. A learned detector (TTNet / TOTNet style) can replace it behind the same
`BallDetector` interface once we have labelled club frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class BallObservation:
    frame: int
    t: float
    x: float  # pixels in the original frame
    y: float
    score: float
    interpolated: bool = False


class BallDetector:
    """Interface: feed frames in order, get every ball-like candidate per frame.

    Picking the real ball among candidates is done afterwards by `link_tracklets` and
    `select_ball_track`, so a learned detector only has to implement `candidates`.
    """

    def candidates(self, frame_idx: int, t: float, frame: np.ndarray) -> list[BallObservation]:
        raise NotImplementedError


@dataclass
class ClassicalBallDetector(BallDetector):
    fast_rally: bool = False
    ball_color: str = "any"  # "white", "orange" or "any"
    work_width: int = 960  # frames are downscaled to this width for detection
    min_area_frac: float = 2e-6  # blob area limits as a fraction of the work frame area
    max_area_frac: float = 6e-4
    diff_threshold: int = 18
    search_mask: np.ndarray | None = None  # optional uint8 mask at original resolution, reference frame
    reject_bodies: bool = True  # ignore blobs on or next to large moving regions (players)
    bright_level: int = 150  # grey level above which a pixel counts as already bright

    _prev: deque = field(default_factory=lambda: deque(maxlen=2), init=False, repr=False)
    _scale: float = field(default=1.0, init=False, repr=False)
    _mask_small: np.ndarray | None = field(default=None, init=False, repr=False)
    _H: np.ndarray = field(default_factory=lambda: np.eye(3), init=False, repr=False)

    def _S(self) -> np.ndarray:
        return np.diag([self._scale, self._scale, 1.0])

    def _prep(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        self._scale = min(1.0, self.work_width / w)
        if self._scale < 1.0:
            small = cv2.resize(frame, (int(w * self._scale), int(h * self._scale)), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        if self.search_mask is not None and self._mask_small is None:
            self._mask_small = cv2.resize(self.search_mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        return small, gray

    def _color_mask(self, small: np.ndarray) -> np.ndarray | None:
        if self.ball_color == "any":
            return None
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 170), (180, 70, 255))
        orange = cv2.inRange(hsv, (3, 110, 130), (25, 255, 255))
        return white if self.ball_color == "white" else orange

    @staticmethod
    def _warp(img: np.ndarray, M: np.ndarray) -> np.ndarray:
        if np.allclose(M, np.eye(3), atol=1e-4):
            return img
        return cv2.warpPerspective(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    def _candidates(self, small: np.ndarray, gray: np.ndarray, Hw: np.ndarray) -> list[tuple[float, float, float]]:
        if len(self._prev) < 2:
            return []
        (p1, H1), (p2, H2) = self._prev[-1], self._prev[-2]
        to_cur = np.linalg.inv(Hw)
        # Bring the previous frames into this frame's view before differencing:
        # previous frame -> reference -> current frame.
        p1 = self._warp(p1, to_cur @ H1)
        p2 = self._warp(p2, to_cur @ H2)
        if self.ball_color == "white":
            # A white ball only ever makes a pixel brighter than it was.
            d1 = cv2.threshold(cv2.subtract(gray, p1), self.diff_threshold, 255, cv2.THRESH_BINARY)[1]
            d2 = cv2.threshold(cv2.subtract(gray, p2), self.diff_threshold, 255, cv2.THRESH_BINARY)[1]
        else:
            d1 = cv2.threshold(cv2.absdiff(gray, p1), self.diff_threshold, 255, cv2.THRESH_BINARY)[1]
            d2 = cv2.threshold(cv2.absdiff(gray, p2), self.diff_threshold, 255, cv2.THRESH_BINARY)[1]
        motion = cv2.bitwise_and(d1, d2)

        area_total = gray.shape[0] * gray.shape[1]
        amin = max(2.0, self.min_area_frac * area_total)
        amax = self.max_area_frac * area_total

        body = None
        if self.reject_bodies:
            # People move as big connected regions; the ball is a small isolated one.
            closed = cv2.morphologyEx(d1, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
            nb, lab, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
            big = np.zeros_like(closed)
            for i in range(1, nb):
                if st[i, cv2.CC_STAT_AREA] > 3 * amax:
                    big[lab == i] = 255
            body = cv2.dilate(big, np.ones((3, 3), np.uint8))

        # Bright things that were already there a frame or two ago (table lines, bibs, shoes,
        # lights) are not the ball: the ball moves several of its own widths per frame, so the
        # spot it now covers was dark before.
        was_bright = cv2.bitwise_and(
            cv2.threshold(p1, self.bright_level, 255, cv2.THRESH_BINARY)[1],
            cv2.threshold(p2, self.bright_level, 255, cv2.THRESH_BINARY)[1],
        )
        was_bright = cv2.dilate(was_bright, np.ones((3, 3), np.uint8))

        cm = self._color_mask(small)
        if cm is not None:
            motion = cv2.bitwise_and(motion, cv2.dilate(cm, None))
        if self._mask_small is not None:
            motion = cv2.bitwise_and(motion, self._warp(self._mask_small, to_cur))
        if not self.fast_rally:
            motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        n, _, stats, cents = cv2.connectedComponentsWithStats(motion, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if not (amin <= area <= amax):
                continue
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > (6.0 if self.fast_rally else 3.5):  # motion blur stretches the ball, but not into a long line
                continue
            fill = area / float(w * h)
            if fill < 0.3:
                continue
            cx, cy = float(cents[i][0]), float(cents[i][1])
            if body is not None and body[int(cy), int(cx)]:
                continue
            if was_bright[int(cy), int(cx)]:
                continue
            out.append((cx, cy, float(fill / aspect)))
        return out

    def candidates(self, frame_idx: int, t: float, frame: np.ndarray,
                   H_to_ref: np.ndarray | None = None) -> list[BallObservation]:
        """All ball-like moving blobs in this frame, in reference-frame pixels.

        `H_to_ref` maps this frame's original pixels to the reference frame's (from
        `camera.CameraTracker`); None means the camera has not moved.
        """
        small, gray = self._prep(frame)
        S = self._S()
        Hw = np.eye(3) if H_to_ref is None else S @ H_to_ref @ np.linalg.inv(S)
        cands = self._candidates(small, gray, Hw)
        self._prev.append((gray, Hw))
        if not cands:
            return []
        pts = cv2.perspectiveTransform(np.float64([[c[0], c[1]] for c in cands]).reshape(-1, 1, 2), Hw).reshape(-1, 2)
        inv = 1.0 / self._scale
        return [BallObservation(frame_idx, t, float(x) * inv, float(y) * inv, c[2]) for (x, y), c in zip(pts, cands)]

    def reset(self) -> None:
        """Forget previous frames (after a camera cut or a frame that could not be placed)."""
        self._prev.clear()


@dataclass
class _Tracklet:
    obs: list[BallObservation]
    misses: int = 0

    def predict(self, frame: int) -> tuple[float, float]:
        last = self.obs[-1]
        if len(self.obs) == 1:
            return last.x, last.y
        prev = self.obs[-2]
        k = (frame - last.frame) / max(1, last.frame - prev.frame)
        return last.x + (last.x - prev.x) * k, last.y + (last.y - prev.y) * k

    def median_speed(self) -> float:
        if len(self.obs) < 2:
            return 0.0
        v = [
            np.hypot(b.x - a.x, b.y - a.y) / max(1, b.frame - a.frame)
            for a, b in zip(self.obs, self.obs[1:])
        ]
        return float(np.median(v))


def suppress_static(
    cands_by_frame: dict[int, list[BallObservation]],
    cell_px: float = 12.0,
    max_share: float = 0.03,
) -> dict[int, list[BallObservation]]:
    """Drop candidates at places that light up again and again.

    Positions are in reference-frame pixels, so a fixed spot in the hall (a scoreboard, a
    table line that flickers with the camera, a reflection) keeps the same cell. The ball
    passes through any one cell only now and then.
    """
    n = max(1, len(cands_by_frame))
    counts: dict[tuple[int, int], int] = {}
    for cands in cands_by_frame.values():
        seen = {(int(c.x // cell_px), int(c.y // cell_px)) for c in cands}
        for key in seen:
            counts[key] = counts.get(key, 0) + 1
    limit = max(10, int(max_share * n))
    hot = {k for k, v in counts.items() if v > limit}
    # A cell next to a hot cell is hot too (positions jitter across cell borders).
    hot |= {(x + dx, y + dy) for x, y in hot for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    return {
        f: [c for c in cands if (int(c.x // cell_px), int(c.y // cell_px)) not in hot]
        for f, cands in cands_by_frame.items()
    }


def link_tracklets(
    cands_by_frame: dict[int, list[BallObservation]],
    gate_px: float,
    max_coast: int = 4,
) -> list[list[BallObservation]]:
    """Greedily link per-frame candidates into tracklets with a constant-velocity prediction."""
    active: list[_Tracklet] = []
    done: list[_Tracklet] = []
    for f in sorted(cands_by_frame):
        cands = list(cands_by_frame[f])
        pairs = []
        for ti, tr in enumerate(active):
            px, py = tr.predict(f)
            g = gate_px * (1.0 if len(tr.obs) > 1 else 1.6) * (1 + 0.5 * tr.misses)
            for ci, c in enumerate(cands):
                d = float(np.hypot(c.x - px, c.y - py))
                if d <= g:
                    pairs.append((d, ti, ci))
        used_t, used_c = set(), set()
        for d, ti, ci in sorted(pairs):
            if ti in used_t or ci in used_c:
                continue
            active[ti].obs.append(cands[ci])
            active[ti].misses = 0
            used_t.add(ti)
            used_c.add(ci)
        still = []
        for ti, tr in enumerate(active):
            if ti not in used_t:
                tr.misses += 1
            (done if tr.misses > max_coast else still).append(tr)
        active = still
        for ci, c in enumerate(cands):
            if ci not in used_c:
                active.append(_Tracklet([c]))
    done.extend(active)
    return [t.obs for t in done]


def ballistic_error(tr: list[BallObservation], window: int = 5) -> float:
    """How far a tracklet strays from smooth flight, in pixels (median over short windows).

    Between bounces and hits a ball follows a parabola, so five consecutive positions fit a
    quadratic in time to within a pixel or two. Chains of unrelated blobs (a shoe, then a
    shirt, then a hand) jump around and fit badly.
    """
    if len(tr) < window:
        return 0.0
    errs = []
    for k in range(len(tr) - window + 1):
        w = tr[k: k + window]
        t = np.array([o.frame for o in w], dtype=np.float64)
        t -= t.mean()
        A = np.stack([t * t, t, np.ones_like(t)], axis=1)
        res = 0.0
        for v in (np.array([o.x for o in w]), np.array([o.y for o in w])):
            coef, *_ = np.linalg.lstsq(A, v, rcond=None)
            res += float(np.mean((A @ coef - v) ** 2))
        errs.append(np.sqrt(res))
    return float(np.median(errs))


def select_ball_track(
    tracklets: list[list[BallObservation]],
    min_len: int = 4,
    min_speed_px: float = 4.0,
    max_curve_px: float | None = None,
) -> list[BallObservation]:
    """Keep fast, long tracklets (a ball in flight) and resolve overlaps frame by frame.

    Slow movers such as players' arms, shirts or a shadow creeping along a table edge
    rarely keep up ball speed for several frames, so speed is the main filter.
    """
    scored = []
    for tr in tracklets:
        if len(tr) < min_len:
            continue
        sp = _Tracklet(tr).median_speed()
        if sp < min_speed_px:
            continue
        if max_curve_px is not None and ballistic_error(tr) > max_curve_px:
            continue
        scored.append((len(tr) * min(sp, 4 * min_speed_px), tr))
    best: dict[int, tuple[float, BallObservation]] = {}
    for score, tr in scored:
        for o in tr:
            cur = best.get(o.frame)
            if cur is None or score > cur[0]:
                best[o.frame] = (score, o)
    return [best[f][1] for f in sorted(best)]


def remove_spikes(obs: list[BallObservation], min_px: float = 12.0) -> list[BallObservation]:
    """Drop single-frame jumps: a point far from the midpoint of its two neighbours.

    A real ball path bends at bounces and hits, but never jumps away and straight back.
    """
    if len(obs) < 3:
        return list(obs)
    keep = [obs[0]]
    for a, b, c in zip(obs, obs[1:], obs[2:]):
        if c.frame - a.frame == 2:
            mx, my = (a.x + c.x) / 2, (a.y + c.y) / 2
            dev = float(np.hypot(b.x - mx, b.y - my))
            span = float(np.hypot(c.x - a.x, c.y - a.y))
            if dev > max(min_px, span):
                continue
        keep.append(b)
    keep.append(obs[-1])
    return keep


def track_ball(
    detector: "ClassicalBallDetector",
    frames,
    gate_px: float,
    min_speed_px: float,
) -> list[BallObservation]:
    """Convenience: run the detector over (idx, t, frame) tuples and return the ball track."""
    cands: dict[int, list[BallObservation]] = {}
    for idx, t, frame in frames:
        cands[idx] = detector.candidates(idx, t, frame)
    return remove_spikes(select_ball_track(link_tracklets(cands, gate_px), min_speed_px=min_speed_px))


def fill_gaps(obs: list[BallObservation], fps: float, max_gap: int = 4) -> list[BallObservation]:
    """Linearly interpolate short gaps between detections."""
    if not obs:
        return []
    out = [obs[0]]
    for a, b in zip(obs, obs[1:]):
        gap = b.frame - a.frame
        if 1 < gap <= max_gap + 1:
            for k in range(1, gap):
                f = k / gap
                fr = a.frame + k
                out.append(
                    BallObservation(fr, fr / fps, a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, 0.0, True)
                )
        out.append(b)
    return out
