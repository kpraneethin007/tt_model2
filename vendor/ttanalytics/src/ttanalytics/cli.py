"""Command line entry point: `tta`."""

from __future__ import annotations

import argparse
import json
import sys

import cv2

from .analyze import AnalysisOptions, analyze, write_outputs
from .video import iter_frames, probe


def _cmd_frame(args: argparse.Namespace) -> int:
    """Save one frame with a pixel grid, so the table corners can be read off it."""
    for _, _, frame in iter_frames(args.video, args.at, 0.05):
        h, w = frame.shape[:2]
        step = 100
        for x in range(0, w, step):
            cv2.line(frame, (x, 0), (x, h), (0, 255, 255), 1)
            cv2.putText(frame, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        for y in range(0, h, step):
            cv2.line(frame, (0, y), (w, y), (0, 255, 255), 1)
            cv2.putText(frame, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.imwrite(args.out, frame)
        print(f"Saved {args.out} ({w}x{h}). Read the 4 table corners in this order: "
              "near-left, near-right, far-right, far-left.")
        return 0
    print("Could not read a frame at that time.", file=sys.stderr)
    return 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    opts = AnalysisOptions(
        corners=args.corners,
        corners_at_s=args.corners_at,
        ball_color=args.ball_color,
        stabilize=not args.no_stabilize,
        start_s=args.start,
        max_s=args.duration,
        pose=args.pose,
        clips=args.clips,
        preview_video=args.preview,
        ball_model=args.ball_model,
    )
    info = probe(args.video)
    print(f"Analysing {args.video}: {info.width}x{info.height} at {info.fps:.1f} fps, {info.duration_s:.0f} s")
    result = analyze(args.video, opts)
    summary = write_outputs(result, opts, args.out)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_export_labels(args: argparse.Namespace) -> int:
    from .labeling import export_for_labelling

    export_for_labelling(args.video, args.out, args.start, args.duration, args.every, args.max_items, args.ball_color)
    print("Now open tools/labeler.html in Chrome or Edge and open this folder.")
    return 0


def _cmd_train_ball(args: argparse.Namespace) -> int:
    from .learned import train

    train(args.folders, args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
          init=args.init, device=args.device)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tta", description="Table tennis match video analysis")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("frame", help="save a frame with a pixel grid to read table corners")
    f.add_argument("video")
    f.add_argument("--at", type=float, default=5.0, help="time in seconds")
    f.add_argument("--out", default="frame_grid.jpg")
    f.set_defaults(func=_cmd_frame)

    a = sub.add_parser("analyze", help="track the ball, find bounces and rallies, write a report")
    a.add_argument("video")
    a.add_argument("--corners", required=True,
                   help="table corners in pixels: 'x,y;x,y;x,y;x,y' near-left, near-right, far-right, far-left")
    a.add_argument("--corners-at", type=float, default=None,
                   help="time in seconds of the frame the corners were read from (default: --start)")
    a.add_argument("--no-stabilize", action="store_true", help="assume a fixed tripod camera")
    a.add_argument("--out", default="out")
    a.add_argument("--ball-color", choices=["any", "white", "orange"], default="any")
    a.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    a.add_argument("--duration", type=float, default=None, help="seconds to analyse")
    a.add_argument("--pose", action="store_true", help="also estimate player poses (needs the [pose] extra)")
    a.add_argument("--clips", action="store_true", help="cut one MP4 clip per rally")
    a.add_argument("--preview", action="store_true", help="write an annotated preview video")
    a.add_argument("--ball-model", default=None, help="trained ball detector (.pt) from `tta train-ball`")
    a.set_defaults(func=_cmd_analyze)

    e = sub.add_parser("export-labels", help="export frames to label the ball by hand")
    e.add_argument("video")
    e.add_argument("--out", required=True, help="folder to write frames and manifest.json into")
    e.add_argument("--start", type=float, default=0.0)
    e.add_argument("--duration", type=float, default=None)
    e.add_argument("--every", type=int, default=3, help="export every n-th frame")
    e.add_argument("--max-items", type=int, default=600)
    e.add_argument("--ball-color", choices=["any", "white", "orange"], default="white")
    e.set_defaults(func=_cmd_export_labels)

    tr = sub.add_parser("train-ball", help="train the ball detector on labelled folders")
    tr.add_argument("folders", nargs="+", help="export folders that contain labels.json")
    tr.add_argument("--out", default="models/ball.pt")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--init", default=None, help="start from an earlier model (.pt)")
    tr.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    tr.set_defaults(func=_cmd_train_ball)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
