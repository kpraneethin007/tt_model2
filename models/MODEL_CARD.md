# ball_indore.pt: table tennis ball detector

**What it does.** Finds the ball in a video frame. Input: 3 consecutive frames, aligned to undo camera movement and
resized to 640x360 (9 channels). Output: a heat map whose peak is the ball's position in the last frame.
It does not detect bounces or hits; `events.py` derives those from the ball path.

**Where it comes from.** Written for this project (`src/ttanalytics/learned.py`, `build_model`). The design follows
TrackNet (heat-map output from stacked frames); no TrackNet code or weights are used. Small U-Net, 4 levels,
16 to 128 channels, 488,865 parameters, about 2 MB.

**Training data.** Trained from scratch on one video only: "Table Tennis Tournament Zonal Indore Under 13 Qualifier",
1920x1080 at 30 fps, handheld phone. Frames sampled every 36 frames (1.2 s) from the first 10 minutes, exported at
1280x720, hand-labelled with `tools/labeler.html`: 365 items, 159 with the ball, 192 without, 14 skipped.
- 299 training frames, 52 held out for validation (random split, seed 0)
- 256x256 crops, left-right mirroring, brightness changes
- Gaussian heat-map target (sigma 2.5 px), weighted BCE loss (positive weight 50), AdamW, lr 1e-3 cosine, 40 epochs on CPU
- Best epoch 31 kept; detection threshold 0.8

**Results on the 52 held-out frames.** Right ball picked in 21 of 28 frames with a ball (classical detector: 0 of 28);
quiet on 15 of 24 frames without a ball. Median position error about 3.6 px at 1080p.
On one minute of the same match (3:20 to 4:20): ball tracked in 78% of rally frames, 6 rallies found.

**Limits.** One hall, one camera, junior players, white ball. Expect worse results on other venues until it is trained
on more footage. Validation frames come from the same video as training, so the numbers are optimistic.
