"""Video input helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        return VideoInfo(
            path=str(path),
            fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def iter_frames(
    path: str | Path,
    start_s: float = 0.0,
    max_s: float | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, timestamp_s, BGR frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_idx = int(round(start_s * fps))
    if start_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    end_idx = None if max_s is None else start_idx + int(round(max_s * fps))
    idx = start_idx
    try:
        while end_idx is None or idx < end_idx:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, idx / fps, frame
            idx += 1
    finally:
        cap.release()


def cut_clip(src: str | Path, dst: str | Path, start_s: float, end_s: float) -> None:
    """Write a short MP4 clip with ffmpeg (stream copy is not frame-accurate, so re-encode)."""
    import subprocess

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{max(start_s, 0):.3f}", "-i", str(src),
            "-t", f"{max(end_s - start_s, 0.1):.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an",
            str(dst),
        ],
        check=True,
    )
