"""Follow a moving camera: estimate where each frame sits relative to a reference frame.

For every frame we estimate a homography H that maps that frame's pixels into the reference
frame's pixels (the frame the table corners were read from). A homography is exact for a
camera that only rotates and zooms (panning on a phone, a broadcast camera) and for any
camera looking at a plane, so it fits the floor and the table well.

Frames are matched to the previous frame (many shared features, small motion) and the
chain is re-anchored to keyframes whose position is known, so drift does not build up.
Moving people are outliers to RANSAC and are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class _Keyframe:
    frame: int
    kps: tuple
    desc: np.ndarray
    H: np.ndarray  # keyframe (work px) -> reference (work px)


@dataclass
class CameraTracker:
    work_width: int = 960
    n_features: int = 2000
    min_inliers: int = 25
    keyframe_every: int = 15  # frames between re-anchoring attempts
    max_keyframes: int = 40

    _orb: cv2.ORB = field(init=False, repr=False)
    _matcher: cv2.BFMatcher = field(init=False, repr=False)
    _scale: float = field(default=1.0, init=False, repr=False)
    _prev: tuple | None = field(default=None, init=False, repr=False)  # (kps, desc, H)
    _keys: list = field(default_factory=list, init=False, repr=False)
    lost_frames: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._orb = cv2.ORB_create(nfeatures=self.n_features, fastThreshold=12)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    # -- helpers -------------------------------------------------------------------------

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        self._scale = min(1.0, self.work_width / w)
        if self._scale < 1.0:
            frame = cv2.resize(frame, (int(w * self._scale), int(h * self._scale)), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Smooth sensor noise so corners come from the scene, not from grain.
        return cv2.GaussianBlur(g, (5, 5), 0)

    def _features(self, gray: np.ndarray):
        kps, desc = self._orb.detectAndCompute(gray, None)
        return kps, desc

    def _match(self, a, b) -> np.ndarray | None:
        """Homography mapping points of `a` into `b` (both (kps, desc)), or None."""
        ka, da = a[0], a[1]
        kb, db = b[0], b[1]
        if da is None or db is None or len(ka) < 8 or len(kb) < 8:
            return None
        pairs = self._matcher.knnMatch(da, db, k=2)
        good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
        if len(good) < self.min_inliers:
            return None
        src = np.float32([ka[m.queryIdx].pt for m in good])
        dst = np.float32([kb[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None or inl is None or int(inl.sum()) < self.min_inliers:
            return None
        if not _plausible(H):
            return None
        return H

    def _to_original(self, H_work: np.ndarray) -> np.ndarray:
        S = np.diag([self._scale, self._scale, 1.0])
        return np.linalg.inv(S) @ H_work @ S

    # -- public --------------------------------------------------------------------------

    def set_reference(self, frame: np.ndarray, frame_idx: int = -1, corners=None) -> None:
        g = self._gray(frame)
        kps, desc = self._features(g)
        self._reference_corners = None if corners is None else np.asarray(corners,dtype=float)*self._scale
        self._reference_shape = g.shape
        self._keys = [_Keyframe(frame_idx, kps, desc, np.eye(3))]
        self._prev = None

    def update(self, frame_idx: int, frame: np.ndarray) -> np.ndarray | None:
        """Homography mapping this frame's original pixels into the reference frame's.

        Returns None when the frame can't be placed (a cut, heavy blur, the camera pointing
        away). Tracking recovers as soon as a frame matches a keyframe again.
        """
        g = self._gray(frame)
        kps, desc = self._features(g)
        cur = (kps, desc)
        H = None

        # 1. Chain from the previous frame (small motion, most reliable).
        if self._prev is not None:
            Hp = self._match(cur, self._prev)
            if Hp is not None:
                H = self._prev[2] @ Hp

        # 2. Re-anchor to the nearest keyframes every few frames, or when the chain broke.
        if H is None or frame_idx % self.keyframe_every == 0:
            for key in self._keys[:1] + list(reversed(self._keys[1:][-6:])):
                Hk = self._match(cur, (key.kps, key.desc))
                if Hk is not None:
                    H = key.H @ Hk
                    break

        if H is None:
            self.lost_frames += 1
            self._prev = None
            return None

        if not np.isfinite(H).all() or abs(H[2,2])<1e-9:
            self._prev=None
            self.lost_frames+=1
            return None
        H = H / H[2, 2]
        if not _plausible(H) or not valid_table_projection(H,getattr(self,"_reference_corners",None),g.shape):
            self._prev=None
            self.lost_frames+=1
            return None
        self._prev = (kps, desc, H)
        if frame_idx % self.keyframe_every == 0:
            self._keys.append(_Keyframe(frame_idx, kps, desc, H))
            if len(self._keys) > self.max_keyframes:
                # Keep the reference frame and the most recent keyframes.
                self._keys = self._keys[:1] + self._keys[-(self.max_keyframes - 1):]
        return self._to_original(H)


    def pair_homography(self, img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray | None:
        """Homography mapping img_a's original pixels into img_b's, or None."""
        fa = self._features(self._gray(img_a))
        fb = self._features(self._gray(img_b))
        H = self._match(fa, fb)
        return None if H is None else self._to_original(H / H[2, 2])


def _plausible(H: np.ndarray) -> bool:
    """Reject degenerate fits: mirror images, huge zooms, or strong perspective flips."""
    H = H / H[2, 2]
    det = np.linalg.det(H[:2, :2])
    if not (0.25 < det < 4.0):
        return False
    if np.abs(H[2, :2]).max() > 0.005:
        return False
    return True


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def valid_table_projection(H,corners,shape):
    """Reject grossly invalid table projections; not a measured drift guarantee."""
    if corners is None: return True
    try: p=apply(np.linalg.inv(H),corners)
    except (np.linalg.LinAlgError,cv2.error): return False
    if not np.isfinite(p).all(): return False
    q=p.astype(np.float32)
    if not cv2.isContourConvex(q): return False
    area=abs(cv2.contourArea(q))
    ref=abs(cv2.contourArea(np.asarray(corners,dtype=np.float32)))
    h,w=shape[:2]
    return bool(ref>0 and .4*ref<area<2.5*ref and np.all(p[:,0]>=0) and np.all(p[:,0]<w) and np.all(p[:,1]>=0) and np.all(p[:,1]<h))
