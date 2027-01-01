"""Video input helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import subprocess
from statistics import median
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


def valid_fps(fps: float) -> bool:
    # 1–1000 Hz covers ordinary and high-speed phone cameras, not codec time bases.
    return math.isfinite(fps) and 1 <= fps <= 1000


def recover_timing(path: str | Path) -> tuple[float, int]:
    """Use bounded decoded PTS sampling when OpenCV reports a codec time base as FPS.

    For anomalous metadata, frame count is estimated from container duration; no
    invented 30 Hz fallback. This remains a constant-rate approximation.
    """
    try:
        raw = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-read_intervals", "%+#60", "-show_frames", "-show_format",
            "-show_entries", "frame=best_effort_timestamp_time:format=duration",
            "-of", "json", str(path),
        ], timeout=15, stderr=subprocess.DEVNULL)
        meta = json.loads(raw)
        ts = sorted(set(float(f["best_effort_timestamp_time"]) for f in meta.get("frames", [])
                        if f.get("best_effort_timestamp_time") not in (None, "N/A")))
        gaps = [b-a for a,b in zip(ts, ts[1:]) if math.isfinite(b-a) and b>a]
        if len(gaps) < 3:
            raise ValueError("Too few decoded frame timestamps")
        fps = 1 / median(gaps)
        duration = float(meta["format"]["duration"])
        if not valid_fps(fps) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid decoded video timing")
        return fps, max(1, round(duration * fps))
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid video frame rate; cannot recover timing. Convert to a constant-rate MP4.") from exc


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not valid_fps(fps):
            fps, count = recover_timing(path)
        return VideoInfo(
            path=str(path),
            fps=fps,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=count,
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
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        anomalous = not valid_fps(fps)
        if anomalous:
            fps, _ = recover_timing(path)
        start_idx = max(0, int(round(start_s * fps)))
        if start_idx:
            if anomalous:
                # OpenCV's seeking can also be scaled by the bad time base.
                for _ in range(start_idx):
                    if not cap.grab():
                        return
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        end_idx = None if max_s is None else start_idx + max(1, int(round(max_s * fps)))
        idx = start_idx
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
