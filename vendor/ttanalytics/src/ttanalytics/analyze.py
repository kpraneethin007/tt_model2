"""End-to-end analysis of one match video."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import pose as pose_mod
from .camera import CameraTracker, apply as camera_apply
from .ball import (
    BallObservation,
    ClassicalBallDetector,
    fill_gaps,
    link_tracklets,
    remove_spikes,
    select_ball_track,
    suppress_static,
)
from .events import Rally, build_rallies, px_per_cm
from .table import TableCalibration
from .video import VideoInfo, cut_clip, iter_frames, probe

GATE_BALL_FOUND = 0.90  # phase 0 gate: ball found in 90% of in-rally frames
MIN_BALL_SPEED_CM_S = 200.0  # slower movers are not a ball in flight
MIN_BALL_SPEED_LEARNED_CM_S = 60.0  # the trained detector is clean enough to keep slow flight
MAX_PREDICTION_ERROR_CM_S = 1200.0
MAX_CURVE_CM = 1.0  # ball tracklets must fit smooth flight to about this, per 5-frame window  # how far the ball may stray from a straight-line prediction


@dataclass
class AnalysisOptions:
    corners: str
    progress: object = None
    fast_rally: bool = False
    corners_at_s: float | None = None  # time of the frame the corners were read from; default start
    ball_color: str = "any"
    stabilize: bool = True
    start_s: float = 0.0
    max_s: float | None = None
    pose: bool = False
    pose_fps: float = 10.0
    clips: bool = False
    preview_video: bool = False
    ball_model: str | None = None  # trained detector; default is the classical one
    pose_only: bool = False  # skip ball inference; still use court calibration


@dataclass
class AnalysisResult:
    info: VideoInfo
    frames_processed: int
    elapsed_s: float
    ball: list[BallObservation]
    rallies: list[Rally]
    poses: list = field(default_factory=list)
    pose_status: str = "off"
    homographies: dict = field(default_factory=dict)  # frame -> H (frame px -> reference px), None if lost

    def summary(self) -> dict:
        fps = self.info.fps or 30.0
        detected = {o.frame for o in self.ball if not o.interpolated}
        in_rally = in_rally_found = 0
        for r in self.rallies:
            frames = range(r.start_frame, r.end_frame + 1)
            in_rally += len(frames)
            in_rally_found += sum(1 for f in frames if f in detected)
        rate = in_rally_found / in_rally if in_rally else 0.0

        zones: Counter = Counter()
        for r in self.rallies:
            for b in r.bounces:
                if b.side:
                    zones[f"{b.side}/{b.depth}/{b.width}"] += 1
        shots = [r.shots for r in self.rallies]
        video_s = self.frames_processed / fps
        return {
            "video": {
                "path": self.info.path,
                "fps": round(fps, 2),
                "resolution": f"{self.info.width}x{self.info.height}",
                "seconds_analysed": round(video_s, 1),
            },
            "processing": {
                "frames": self.frames_processed,
                "elapsed_s": round(self.elapsed_s, 1),
                "frames_per_s": round(self.frames_processed / self.elapsed_s, 1) if self.elapsed_s else None,
                "seconds_per_video_minute": round(self.elapsed_s / video_s * 60, 1) if video_s else None,
            },
            "ball": {
                "frames_with_ball": len(detected),
                "share_of_all_frames": round(len(detected) / self.frames_processed, 3) if self.frames_processed else 0.0,
                "share_of_rally_frames": round(rate, 3),
                "gate_target": GATE_BALL_FOUND,
                "gate_passed": rate >= GATE_BALL_FOUND,
            },
            "rallies": {
                "count": len(self.rallies),
                "short": sum(n < 5 for n in shots),
                "long": sum(n >= 5 for n in shots),
                "estimated_points": {
                    end: {"won": sum(r.point.winner == end for r in self.rallies),
                          "lost": sum(r.point.winner is not None and r.point.winner != end for r in self.rallies)}
                    for end in ("near", "far")
                },
                "unknown_points": sum(r.point.winner is None for r in self.rallies),
                "avg_shots": round(float(np.mean(shots)), 1) if shots else 0.0,
                "bounces_by_zone": dict(sorted(zones.items())),
            },
            "camera": {
                "frames_placed": sum(1 for H in self.homographies.values() if H is not None),
                "share_placed": round(
                    sum(1 for H in self.homographies.values() if H is not None) / max(1, len(self.homographies)), 3
                ),
            },
            "pose": {
                "status": self.pose_status,
                "samples": len(self.poses),
            },
        }


def _search_mask(cal: TableCalibration, shape: tuple[int, int]) -> np.ndarray:
    """Where the ball can be, in reference-frame pixels.

    The floor area around the table (1.5 m beyond each end, 0.4 m beyond each side), swept
    upwards in the image to cover the ball's flight above it.
    """
    h, w = shape[:2]
    from .table import TABLE_LENGTH_CM, TABLE_WIDTH_CM

    area = np.array(
        [[-150, -40], [-150, TABLE_WIDTH_CM + 40], [TABLE_LENGTH_CM + 150, TABLE_WIDTH_CM + 40], [TABLE_LENGTH_CM + 150, -40]],
        dtype=np.float32,
    )
    poly = cal.to_image(area)
    lift = 0.9 * float(np.ptp(cal.image_corners[:, 1]))  # about how high the ball flies, in px
    m = np.zeros((h, w), dtype=np.uint8)
    for k in np.linspace(0, 1, 6):
        cv2.fillConvexPoly(m, (poly - np.float32([0, k * lift])).astype(np.int32), 255)
    return m


@lru_cache(maxsize=1)
def cached_pose():
    return pose_mod.PoseEstimator(mode="lightweight")


def analyze(video: str | Path, opts: AnalysisOptions) -> AnalysisResult:
    info = probe(video)
    fps = info.fps or 30.0
    cal = None if opts.pose_only and not opts.corners.strip() else TableCalibration.from_string(opts.corners)
    if opts.pose_only:
        det = None
    elif opts.ball_model:
        from .learned import LearnedBallDetector

        det = LearnedBallDetector(opts.ball_model)
    else:
        det = ClassicalBallDetector(
            ball_color=opts.ball_color,
            work_width=1280 if opts.fast_rally else 960,
            fast_rally=opts.fast_rally,
            search_mask=_search_mask(cal, (info.height, info.width)),
        )
    cam = CameraTracker() if opts.stabilize and cal is not None else None
    if cam is not None:
        ref_t = opts.start_s if opts.corners_at_s is None else opts.corners_at_s
        for ref_idx, _, ref_frame in iter_frames(video, ref_t, 0.05):
            cam.set_reference(ref_frame, ref_idx, corners=cal.image_corners)
            break
    homographies: dict[int, np.ndarray | None] = {}

    estimator = None
    pose_status = "off"
    if opts.pose:
        if pose_mod.available():
            try:
                estimator = cached_pose()
                pose_status = "on"
            except Exception as e:  # model download or runtime failure
                pose_status = f"failed: {e}"
        else:
            pose_status = "not installed (pip install -e .[pose])"
    pose_every = max(1, math.ceil(fps / opts.pose_fps))

    from .ball_validation import spatial_filter, confirmed_tracklets
    validation_mask = None if opts.pose_only else _search_mask(cal, (info.height, info.width))
    cands: dict[int, list[BallObservation]] = {}
    poses = []
    n = 0
    t0 = time.perf_counter()
    for idx, t, frame in iter_frames(video, opts.start_s, opts.max_s):
        H = cam.update(idx, frame) if cam is not None else np.eye(3)
        homographies[idx] = H
        if det is None:
            pass
        elif H is None:
            # Frame can't be placed relative to the table (a cut, blur, camera pointing away).
            det.reset()
            cands[idx] = []
        else:
            cands[idx] = spatial_filter(det.candidates(idx, t, frame, H), validation_mask)
        if estimator is not None and H is not None and idx % pose_every == 0:
            # Keypoints come back in reference-frame pixels, where the table calibration lives.
            poses.extend(estimator.players(idx, t, frame, cal, H))
        n += 1
        if opts.progress and n % 5 == 0:
            expected=max(1,(opts.max_s or 30)*fps)
            opts.progress("Tracking players" if opts.pose_only else "Tracking ball and players",min(80,10+int(70*n/expected)))
    if opts.pose_only:
        return AnalysisResult(info, n, time.perf_counter() - t0, [], [], poses, pose_status, homographies)
    # Gate and speed limits in pixels per frame, from the table's size in the image.
    ppc = px_per_cm(cal)
    gate = max(20.0, MAX_PREDICTION_ERROR_CM_S / fps * ppc)
    # The trained detector's candidates are clean enough to keep slower flight (lobs, pushes,
    # balls moving towards the camera, which barely move in the image).
    min_speed = (MIN_BALL_SPEED_LEARNED_CM_S if opts.ball_model else MIN_BALL_SPEED_CM_S) / fps * ppc
    cands = suppress_static(cands, cell_px=max(6.0, 2.5 * ppc))
    tracklets = link_tracklets(cands, gate * (1.6 if opts.fast_rally else 1.0), max_coast=2 if opts.fast_rally else 4)
    tracklets = confirmed_tracklets(tracklets, min_length=4 if opts.fast_rally else 5, min_displacement=max(10, 5*ppc))
    raw = remove_spikes(
        select_ball_track(tracklets, min_len=3 if opts.fast_rally else 4, min_speed_px=min_speed, max_curve_px=max(2.0, MAX_CURVE_CM * ppc * (2 if opts.fast_rally else 1))),
        min_px=8 * ppc,
    )
    elapsed = time.perf_counter() - t0

    track = fill_gaps(raw, fps, max_gap=2 if opts.fast_rally else 4)
    rallies = build_rallies(track, cal, fps)
    return AnalysisResult(info, n, elapsed, track, rallies, poses, pose_status, homographies)


def _draw_overlay(frame: np.ndarray, cal: TableCalibration, trail: list[BallObservation], bounces,
                  H: np.ndarray | None = None) -> np.ndarray:
    """Draw in this frame's pixels. `H` maps this frame to the reference frame."""
    out = frame.copy()
    if H is None:
        return out
    to_frame = np.linalg.inv(H)

    def pts(arr) -> np.ndarray:
        return camera_apply(to_frame, np.asarray(arr, dtype=np.float64)).round().astype(np.int32)

    if cal is not None:
        cv2.polylines(out, [pts(cal.image_corners)], True, (255, 200, 0), 2)
        net = pts(cal.net_line_px())
        cv2.line(out, tuple(net[0]), tuple(net[1]), (255, 200, 0), 1)
    if trail:
        tp = pts([[o.x, o.y] for o in trail])
        for k in range(1, len(trail)):
            if trail[k].frame - trail[k - 1].frame == 1:
                cv2.line(out, tuple(tp[k - 1]), tuple(tp[k]), (0, 220, 255), 2)
        cv2.circle(out, tuple(tp[-1]), 8, (0, 0, 255), 2)
    if bounces:
        for p in pts([[b.x_px, b.y_px] for b in bounces]):
            cv2.circle(out, tuple(p), 6, (0, 255, 0), -1)
    return out


def write_outputs(result: AnalysisResult, opts: AnalysisOptions, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cal = None if opts.pose_only and not opts.corners.strip() else TableCalibration.from_string(opts.corners)
    summary = result.summary()

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "rallies.json").write_text(json.dumps([r.to_dict() for r in result.rallies], indent=2))
    (out / "ball_track.csv").write_text(
        "frame,t,x,y,score,interpolated\n"
        + "".join(f"{o.frame},{o.t:.4f},{o.x:.1f},{o.y:.1f},{o.score:.3f},{int(o.interpolated)}\n" for o in result.ball)
    )
    if result.poses:
        (out / "poses.json").write_text(json.dumps([p.to_dict() for p in result.poses]))

    # One still per rally: the frame of its last bounce, with the rally's trail drawn.
    stills = out / "stills"
    stills.mkdir(exist_ok=True)
    by_frame = {o.frame: o for o in result.ball}
    wanted = {r.bounces[-1].frame: r for r in result.rallies if r.bounces}
    for idx, _, frame in (iter_frames(result.info.path, opts.start_s, opts.max_s) if wanted else ()):
        r = wanted.get(idx)
        if r is None:
            continue
        trail = [by_frame[f] for f in range(r.start_frame, idx + 1) if f in by_frame]
        img = _draw_overlay(frame, cal, trail, r.bounces, result.homographies.get(idx))
        cv2.imwrite(str(stills / f"rally_{r.index:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if len(wanted) == sum(1 for _ in stills.glob("*.jpg")):
            break

    if opts.clips:
        clips = out / "clips"
        clips.mkdir(exist_ok=True)
        for r in result.rallies:
            cut_clip(result.info.path, clips / f"rally_{r.index:03d}.mp4", r.start_t - 0.5, r.end_t + 0.5)

    if opts.preview_video:
        pose_frames = {}
        for p in result.poses:
            pose_frames.setdefault(p.frame, []).append(p)
        fps = result.info.fps or 30.0
        writer = cv2.VideoWriter(
            str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (result.info.width, result.info.height)
        )
        bounces = [b for r in result.rallies for b in r.bounces]
        for idx, _, frame in iter_frames(result.info.path, opts.start_s, opts.max_s):
            trail = [by_frame[f] for f in range(idx - int(fps // 2), idx + 1) if f in by_frame]
            recent = [b for b in bounces if 0 <= idx - b.frame < fps // 2]
            H = result.homographies.get(idx)
            image = _draw_overlay(frame, cal, trail, recent, H)
            if H is not None:
                for p in pose_frames.get(idx, []):
                    xy = camera_apply(np.linalg.inv(H), p.keypoints)
                    color = (80,220,80) if p.player=="near" else (255,180,50)
                    for u,v in [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]:
                        if min(p.scores[u],p.scores[v])>=.3 and np.isfinite(xy[[u,v]]).all():
                            cv2.line(image,tuple(xy[u].astype(int)),tuple(xy[v].astype(int)),color,2)
                    for k,point in enumerate(xy):
                        if p.scores[k]>=.3 and np.isfinite(point).all():
                            cv2.circle(image,tuple(point.astype(int)),3,color,-1)
            writer.write(image)
        writer.release()

    return summary
