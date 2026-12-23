"""Export frames from a match video for labelling the ball by hand.

Each exported item is a frame plus the two frames before it (the network sees three), and
up to five suggested ball positions from the classical detector. Label the items with
`tools/labeler.html`, which writes `labels.json` into the same folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .ball import ClassicalBallDetector
from .camera import CameraTracker
from .video import iter_frames, probe

EXPORT_WIDTH = 1280


def export_for_labelling(
    video: str | Path,
    out_dir: str | Path,
    start_s: float = 0.0,
    duration_s: float | None = None,
    every: int = 3,
    max_items: int = 600,
    ball_color: str = "white",
    log=print,
) -> dict:
    """Write frame triplets, suggestions and manifest.json for every `every`-th frame."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    scale = min(1.0, EXPORT_WIDTH / info.width)
    w, h = int(round(info.width * scale)), int(round(info.height * scale))

    cam = CameraTracker()
    window: list[tuple[int, float, np.ndarray]] = []
    written: set[str] = set()
    items = []
    for idx, t, frame in iter_frames(video, start_s, duration_s):
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        window = (window + [(idx, t, small)])[-3:]
        if len(window) < 3 or (idx - window[0][0]) != 2 or idx % every:
            continue
        # Suggestions: the classical detector, loosely filtered, on this triplet only.
        det = ClassicalBallDetector(ball_color=ball_color, reject_bodies=False, bright_level=256)
        cur = window[-1][2]
        cands = []
        for k, (fi, ft, img) in enumerate(window):
            H = np.eye(3) if k == 2 else cam.pair_homography(img, cur)
            if H is None:
                break
            cands = det.candidates(fi, ft, img, H)
        proposals = sorted(([round(c.x, 1), round(c.y, 1), round(c.score, 3)] for c in cands), key=lambda p: -p[2])[:5]

        names = []
        for fi, _, img in window:
            name = f"f{fi:07d}.jpg"
            if name not in written:
                cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                written.add(name)
            names.append(name)
        items.append({"id": f"f{idx:07d}", "frame": idx, "t": round(t, 3), "frames": names, "proposals": proposals})
        if len(items) % 50 == 0:
            log(f"exported {len(items)} items")
        if len(items) >= max_items:
            break

    manifest = {
        "video": Path(str(video)).name,
        "fps": info.fps,
        "width": w,
        "height": h,
        "items": items,
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    log(f"exported {len(items)} items to {out}")
    return manifest


def labels_from_synthetic(out_dir: str | Path, shots: int = 8, fps: float = 60.0, seed: int = 0,
                          shake_px: float = 0.0, every: int = 1) -> int:
    """Render a synthetic rally straight into a labelled export folder (for testing training)."""
    from .synthetic import render

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    syn = render(out / "rally.mp4", shots=shots, fps=fps, seed=seed, shake_px=shake_px)
    # The synthetic ground truth is in the first frame's pixels; with shake we only use
    # positions in the frame's own pixels, so keep shake at 0 for labelled exports.
    items, labels = [], {}
    window = []
    for idx, t, frame in iter_frames(syn.video):
        name = f"f{idx:07d}.jpg"
        cv2.imwrite(str(out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        window = (window + [name])[-3:]
        if len(window) < 3 or idx % every:
            continue
        iid = f"f{idx:07d}"
        items.append({"id": iid, "frame": idx, "t": round(t, 3), "frames": list(window), "proposals": []})
        if idx in syn.ball_px:
            x, y = syn.ball_px[idx]
            labels[iid] = {"visible": True, "x": round(x, 1), "y": round(y, 1)}
        else:
            labels[iid] = {"visible": False}
    (out / "rally.mp4").unlink()
    h, w = frame.shape[:2]
    (out / "manifest.json").write_text(json.dumps({"video": "synthetic", "fps": fps, "width": w, "height": h, "items": items}))
    (out / "labels.json").write_text(json.dumps({"labels": labels}))
    return len(items)
