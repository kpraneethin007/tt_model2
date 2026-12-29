"""Learned ball detector: a small heatmap network over three aligned frames.

The design follows TrackNet / TTNet: stack the current frame with the two before it, so the
network sees both what the ball looks like and how it moves, and predict a heatmap with a
peak where the ball is. Two changes for handheld club video:

* The previous frames are warped into the current view with the camera tracker's
  homographies first, so camera motion does not look like ball motion.
* The network is small enough (about 0.3 M parameters) to train on a laptop CPU from a few
  hundred labelled frames, and to run at several frames per second without a GPU.

Install with `pip install -e .[learned]` (PyTorch).
"""

from __future__ import annotations

import json
import random
from collections import deque
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .ball import BallDetector, BallObservation

IN_W, IN_H = 640, 360  # network input size
HEATMAP_SIGMA = 2.5  # px at network resolution


def _torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("The learned detector needs PyTorch: pip install -e .[learned]") from e
    return torch, nn


# ---------------------------------------------------------------------------------------
# Input preparation (shared by training and inference)
# ---------------------------------------------------------------------------------------

def prepare_triplet(frames: list[np.ndarray], to_cur: list[np.ndarray | None]) -> np.ndarray:
    """Stack [frame t-2, t-1, t] as a (9, IN_H, IN_W) float32 array in [0, 1].

    `to_cur[k]` maps frame k's original pixels into frame t's (None = identity). Frame t
    itself is never warped, so labels in frame t's pixels stay valid.
    """
    h, w = frames[-1].shape[:2]
    sx, sy = IN_W / w, IN_H / h
    S = np.diag([sx, sy, 1.0])
    chans = []
    for f, M in zip(frames, to_cur):
        if M is not None and not np.allclose(M, np.eye(3), atol=1e-4):
            # Original pixels of frame k -> frame t's pixels -> network resolution.
            small = cv2.warpPerspective(f, S @ M, (IN_W, IN_H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
        else:
            small = cv2.resize(f, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        chans.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    x = np.concatenate(chans, axis=2).astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def gaussian_heatmap(x: float | None, y: float | None, src_w: int, src_h: int) -> np.ndarray:
    """Target heatmap at network resolution for a ball at (x, y) in source pixels."""
    hm = np.zeros((IN_H, IN_W), dtype=np.float32)
    if x is None or y is None:
        return hm
    cx, cy = x * IN_W / src_w, y * IN_H / src_h
    r = int(3 * HEATMAP_SIGMA) + 1
    x0, x1 = max(0, int(cx) - r), min(IN_W, int(cx) + r + 1)
    y0, y1 = max(0, int(cy) - r), min(IN_H, int(cy) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return hm
    gx = np.arange(x0, x1) - cx
    gy = np.arange(y0, y1) - cy
    hm[y0:y1, x0:x1] = np.exp(-(gy[:, None] ** 2 + gx[None, :] ** 2) / (2 * HEATMAP_SIGMA**2))
    return hm


def heatmap_peaks(hm: np.ndarray, threshold: float = 0.5, max_peaks: int = 3) -> list[tuple[float, float, float]]:
    """Local maxima above `threshold` as (x, y, score) at network resolution, sub-pixel."""
    dil = cv2.dilate(hm, np.ones((7, 7), np.uint8))
    ys, xs = np.where((hm >= dil) & (hm >= threshold))
    peaks = []
    for y, x in sorted(zip(ys, xs), key=lambda p: -hm[p[0], p[1]])[:max_peaks]:
        y0, y1 = max(0, y - 2), min(hm.shape[0], y + 3)
        x0, x1 = max(0, x - 2), min(hm.shape[1], x + 3)
        patch = hm[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1]
        s = float(patch.sum()) or 1.0
        peaks.append((float((gx * patch).sum() / s), float((gy * patch).sum() / s), float(hm[y, x])))
    return peaks


# ---------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------

def build_model():
    torch, nn = _torch()

    def block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    class BallNet(nn.Module):
        """A small U-Net: 9 input channels (3 RGB frames) -> 1 heatmap logit channel."""

        def __init__(self, c: int = 16) -> None:
            super().__init__()
            self.e1, self.e2, self.e3, self.e4 = block(9, c), block(c, 2 * c), block(2 * c, 4 * c), block(4 * c, 8 * c)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.d3, self.d2, self.d1 = block(12 * c, 4 * c), block(6 * c, 2 * c), block(3 * c, c)
            self.head = nn.Conv2d(c, 1, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            e4 = self.e4(self.pool(e3))
            d3 = self.d3(torch.cat([self.up(e4), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            return self.head(d1)

    return BallNet()


def load_model(path: str | Path):
    torch, _ = _torch()
    model = build_model()
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    return model


# ---------------------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def cached_model(path, device):
    return load_model(path).to(device)


@dataclass
class LearnedBallDetector(BallDetector):
    model_path: str
    threshold: float = 0.8  # best F1 on held-out real club frames (Indore, Dec 2026)
    device: str = "cpu"

    _model: object = field(default=None, init=False, repr=False)
    _prev: deque = field(default_factory=lambda: deque(maxlen=2), init=False, repr=False)

    def __post_init__(self) -> None:
        torch, _ = _torch()
        self._torch = torch
        self._model = cached_model(self.model_path, self.device)

    def reset(self) -> None:
        self._prev.clear()

    def candidates(self, frame_idx: int, t: float, frame: np.ndarray,
                   H_to_ref: np.ndarray | None = None) -> list[BallObservation]:
        H = np.eye(3) if H_to_ref is None else H_to_ref
        prev = list(self._prev)
        self._prev.append((frame, H))
        if len(prev) < 2:
            return []
        to_cur = [np.linalg.inv(H) @ Hp for _, Hp in prev] + [None]
        x = prepare_triplet([p for p, _ in prev] + [frame], to_cur)
        with self._torch.no_grad():
            logits = self._model(self._torch.from_numpy(x)[None].to(self.device))
            hm = self._torch.sigmoid(logits)[0, 0].cpu().numpy()
        h, w = frame.shape[:2]
        out = []
        for px, py, score in heatmap_peaks(hm, self.threshold):
            fx, fy = px * w / IN_W, py * h / IN_H
            rx, ry = cv2.perspectiveTransform(np.float64([[[fx, fy]]]), H)[0, 0]
            out.append(BallObservation(frame_idx, t, float(rx), float(ry), score))
        return out


# ---------------------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------------------

@dataclass
class Sample:
    frames: list[Path]  # [t-2, t-1, t] images
    x: float | None  # ball position in frame t's pixels, None if not visible
    y: float | None


def load_labelled_folder(folder: str | Path) -> list[Sample]:
    """Read an export folder (see labeling.py) with its labels.json."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    labels_path = folder / "labels.json"
    if not labels_path.exists():
        raise FileNotFoundError(f"No labels.json in {folder}: label it with tools/labeler.html first")
    labels = json.loads(labels_path.read_text())["labels"]
    out = []
    for item in manifest["items"]:
        lab = labels.get(item["id"])
        if lab is None or lab.get("skip"):
            continue
        frames = [folder / name for name in item["frames"]]
        if lab.get("visible"):
            out.append(Sample(frames, float(lab["x"]), float(lab["y"])))
        else:
            out.append(Sample(frames, None, None))
    return out


def _align_triplet(imgs: list[np.ndarray]) -> list[np.ndarray | None]:
    """Homographies mapping frames t-2 and t-1 into frame t (None when matching fails)."""
    from .camera import CameraTracker

    cam = CameraTracker()
    return [cam.pair_homography(img, imgs[-1]) for img in imgs[:-1]] + [None]


CROP = 256  # training patch size; the network is fully convolutional, so it runs on whole frames later


def _crop(x: np.ndarray, hm: np.ndarray, rng: random.Random, ball_share: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """A random CROP x CROP patch; most patches contain the ball when there is one."""
    _, h, w = x.shape
    if hm.max() > 0.5 and rng.random() < ball_share:
        cy, cx = np.unravel_index(int(hm.argmax()), hm.shape)
        x0 = int(np.clip(cx - rng.randint(16, CROP - 16), 0, w - CROP))
        y0 = int(np.clip(cy - rng.randint(16, CROP - 16), 0, h - CROP))
    else:
        x0, y0 = rng.randint(0, w - CROP), rng.randint(0, h - CROP)
    return x[:, y0:y0 + CROP, x0:x0 + CROP], hm[y0:y0 + CROP, x0:x0 + CROP]


def _augment(x: np.ndarray, hm: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    x, hm = _crop(x, hm, rng)
    if rng.random() < 0.5:  # mirror left-right
        x, hm = x[:, :, ::-1], hm[:, ::-1]
    gain = rng.uniform(0.75, 1.25)
    bias = rng.uniform(-0.08, 0.08)
    x = np.clip(x * gain + bias, 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(hm, dtype=np.float32)


def build_tensors(samples: list[Sample], cache: dict | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    xs, hms = [], []
    for s in samples:
        key = str(s.frames[-1])
        if cache is not None and key in cache:
            x, (h, w) = cache[key]
        else:
            imgs = [cv2.imread(str(p)) for p in s.frames]
            if any(im is None for im in imgs):
                raise FileNotFoundError(f"Missing frame image near {key}")
            x = prepare_triplet(imgs, _align_triplet(imgs))
            h, w = imgs[-1].shape[:2]
            if cache is not None:
                cache[key] = (x, (h, w))
        xs.append(x)
        hms.append(gaussian_heatmap(s.x, s.y, w, h))
    return xs, hms


def train(
    folders: list[str | Path],
    out_path: str | Path,
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 1e-3,
    val_share: float = 0.15,
    seed: int = 0,
    init: str | Path | None = None,
    device: str = "cpu",
    log=print,
) -> dict:
    """Train on one or more labelled export folders and save the best model by validation F1."""
    torch, nn = _torch()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    samples = [s for f in folders for s in load_labelled_folder(f)]
    if len(samples) < 20:
        raise ValueError(f"Only {len(samples)} labelled frames: label at least a few hundred")
    rng.shuffle(samples)
    n_val = max(5, int(val_share * len(samples)))
    val, tr = samples[:n_val], samples[n_val:]
    log(f"{len(tr)} training frames, {len(val)} validation frames, "
        f"{sum(s.x is not None for s in samples)} with the ball visible")

    cache: dict = {}
    xtr, htr = build_tensors(tr, cache)
    xva, hva = build_tensors(val, cache)

    model = build_model().to(device)
    if init:
        model.load_state_dict(torch.load(str(init), map_location="cpu", weights_only=True)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # The ball covers a tiny share of pixels: weight positive pixels heavily.
    pos_weight = torch.tensor([50.0], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = {"f1": -1.0}
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(xtr)))
        rng.shuffle(order)
        total = 0.0
        for b in range(0, len(order), batch_size):
            idx = order[b: b + batch_size]
            pairs = [_augment(xtr[i], htr[i], rng) for i in idx]
            xb = torch.from_numpy(np.stack([p[0] for p in pairs])).to(device)
            yb = torch.from_numpy(np.stack([p[1] for p in pairs]))[:, None].to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        metrics = evaluate(model, xva, hva, val, device=device)
        log(f"epoch {ep:3d}  loss {total / len(xtr):.4f}  val precision {metrics['precision']:.2f}  "
            f"recall {metrics['recall']:.2f}  f1 {metrics['f1']:.2f}  median error {metrics['median_px']:.1f} px")
        if metrics["f1"] > best["f1"]:
            best = {**metrics, "epoch": ep}
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "metrics": best, "input": [IN_W, IN_H]}, str(out_path))
    log(f"best epoch {best['epoch']}: f1 {best['f1']:.2f}, saved to {out_path}")
    return best


def evaluate(model, xs, hms, samples: list[Sample], threshold: float = 0.5, tol_px: float = 4.0,
             device: str = "cpu") -> dict:
    """Precision / recall of the top heatmap peak against labels, at network resolution."""
    torch, _ = _torch()
    model.eval()
    tp = fp = fn = 0
    errs = []
    with torch.no_grad():
        for x, hm_true in zip(xs, hms):
            pred = torch.sigmoid(model(torch.from_numpy(x)[None].to(device)))[0, 0].cpu().numpy()
            peaks = heatmap_peaks(pred, threshold, max_peaks=1)
            has_ball = hm_true.max() > 0.5
            if has_ball:
                ty, tx = np.unravel_index(int(hm_true.argmax()), hm_true.shape)
                if peaks and np.hypot(peaks[0][0] - tx, peaks[0][1] - ty) <= tol_px:
                    tp += 1
                    errs.append(np.hypot(peaks[0][0] - tx, peaks[0][1] - ty) * (1920 / IN_W))
                else:
                    fn += 1
                    if peaks:
                        fp += 1
            elif peaks:
                fp += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "median_px": float(np.median(errs)) if errs else float("nan")}
