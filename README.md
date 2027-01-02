# RallySense — table-tennis video intelligence

RallySense includes a FastAPI web app and the reusable TT Analytics engine from the companion repository https://github.com/kpraneethin007/tt-analytics.

## Reviewing a full match

Upload up to 4 GiB and leave Duration blank to process up to **60 minutes**
from the selected start time. To review another hour, change Start time in
Analysis settings. Both fields use seconds. An explicit duration must be
greater than zero and at most 3,600 seconds.

Match tracking, point clips and shot analysis support full sessions.
Avatar reconstruction remains a short-clip feature. Allow disk space for
temporary uploads, the input, annotated video and converted preview. Hosting
providers may enforce lower request, storage, memory or time limits.

## What is integrated
- Camera stabilisation: ORB feature tracking + RANSAC homographies to align frames to a reference view.
- Ball detection: classical motion/colour/shape candidate detector; optional trained 3-frame heatmap U-Net.
- Trajectory linking: constant-velocity tracklet association, static-candidate suppression, spike rejection and short-gap interpolation.
- Bounce/hit/rally events: image-velocity bounce kink detection, table-plane mapping and rally segmentation.
- Player pose: optional RTMPose through rtmlib; up to one near and one far player, keypoints and confidence scores.
- Web app: upload a match, enter four table corners, select options, run analysis, view a trajectory plot and download JSON/CSV results.

## Important: speed and physics claims
The current TT Analytics code does NOT implement a validated 3D ball-physics solver or physical km/h speed measurement. Its tracklets use constant-velocity prediction in image coordinates; bounce detection uses changes in vertical image velocity, and bounce locations are mapped onto the calibrated table plane. The web app reports image-plane speed in px/s only. A single uncalibrated camera cannot recover true 3D ball velocity reliably. Do not interpret px/s as km/h.

The synthetic simulator uses gravity and a restitution coefficient to generate known trajectories for tests. That is synthetic ground truth, not a live 3D estimator.

## Model status and limits
- The optional models/ball_indore.pt is trained on 351 labelled frames from one Indore junior tournament video. Its model card reports 21/28 correct detections on 28 held-out positive frames and notes that train/validation frames come from the same match, making results optimistic. Expect domain shift across halls, cameras, players and lighting.
- The learned model is opt-in; classical mode is the default.
- RTMPose is optional. First use may download ONNX model files; pose quality depends on camera angle and visibility.
- Ball tracking is experimental. The original project README documents weak classical performance on real club footage and a 90% in-rally detection gate that has not been met consistently.
- No spin, force, reaction-time, or validated 3D trajectory claim is made.

## Run locally
Python 3.10+ recommended.

    python -m venv .venv
    # Windows: .venv\\Scripts\\activate
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Open http://localhost:8000. For phone access on the same network, bind to 0.0.0.0 and use the computer's LAN IP. For public deployment, use HTTPS and persistent storage.

## Table calibration
Take a frame where the whole table is visible. Enter the four table corners in pixel coordinates in this order: near-left, near-right, far-right, far-left.

Example: 444,530;836,530;760,274;520,274. The values must be measured on the uploaded video; the example is not universal.

## Run tests
    PYTHONPATH=vendor/ttanalytics/src pytest -q vendor/ttanalytics/tests
    pytest -q tests

GitHub Actions runs both suites on pushes and pull requests. CPU tests validate the algorithm and API smoke paths; they do not prove GPU performance, model accuracy on your camera, or production readiness.

## Layout
- app/: FastAPI app and browser UI.
- vendor/ttanalytics/src/ttanalytics/: vendored analysis modules from tt-analytics.
- vendor/ttanalytics/tests/: upstream synthetic/algorithm tests.
- models/ball_indore.pt: optional learned ball weights.
- notebooks/: RF-DETR Colab experiments.