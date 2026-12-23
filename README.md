# RallySense TT Model 2 — v0.3.2

Colab-first table-tennis live inference prototype.

## Contents
- `notebooks/RallySense_v0_3_2_colab.ipynb`: RF-DETR Nano player detection, robust output conversion, single-frame/video tests, IoU player-ID baseline, annotated MP4/CSV export, and phone-to-Colab WebSocket server.
- `src/iou_tracker.py`: dependency-light IoU tracker baseline (not ByteTrack).
- `tests/test_iou_tracker.py`: CPU-only tracker tests.
- `requirements.txt`: runtime dependencies.

## Current capabilities
- RF-DETR Nano player/person detection.
- BGR/gray/BGRA input validation and RGB conversion.
- Bounding-box/confidence extraction.
- Simple IoU track IDs.
- Annotated video and CSV export.
- WebSocket response format for phone overlays.

## Not yet implemented
TTNet checkpoint download/inspection is included, but actual temporal inference (9-frame preprocessing, model architecture, global/local stages and coordinate decoding) is not integrated. Ball coordinates are returned as null rather than fabricated.

The tracker is IoU-based, not ByteTrack; it can switch IDs during overlaps/occlusions.

## Run
Open the notebook in Google Colab, select a GPU runtime, and run cells in order. GPU inference and real phone streaming must be tested in Colab; local unit tests do not prove GPU accuracy or real-time performance.
