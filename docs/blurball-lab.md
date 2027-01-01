# RallySense BlurBall v5 test lab

Run this single-owner tester separately from the dashboard. The app binds to loopback by default. It has no user authentication. Keep it local or use an authenticated, owner-only preview. Never expose the server directly to the Internet.

## Start on a computer

Use Python 3.11 or 3.12 and FFmpeg with ffprobe and libx264 on your PATH. Unzip the private test package, open a terminal in the extracted folder, and run the commands for your system. The first install downloads dependencies including CPU-capable PyTorch.

### Windows PowerShell

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r lab-requirements.txt
    .venv\Scripts\python.exe -m scripts.blur_lab private

### macOS or Linux

    python3 -m venv .venv
    .venv/bin/python -m pip install -r lab-requirements.txt
    .venv/bin/python -m scripts.blur_lab private

Open http://127.0.0.1:3001 on the same computer. Press Ctrl+C in the terminal to stop. For a repository checkout, substitute the path of the private folder for the last argument. The folder must contain pilot5/weights.pt and lab/sample.mp4. Supply baseline.pt to enable the optional General BallNet comparison. The model files are available in models/ball-research. Copy them into your private working folder and supply your own sample video. Footage stays outside Git.

## Try a rally

Select **Run tracking** to test the preselected court in the sample. For your own MP4 or MOV, choose **Upload video**, move the start slider to a rally, then drag a rectangle around the players and table. Include the flight path and keep neighboring tables outside. The tracker assumes a side view and places two approximate player anchors within your rectangle. Use a tight crop and try two seconds first. Each run uses up to 300 frames including context. The still uses approximate video seeking. Analysis decodes sequentially, which takes longer for late starts.

The green marker represents a direct measurement. Amber represents an interpolated gap. The number of markers does not measure accuracy. The General comparison shows the strongest in-court peak, without its full trajectory tracker. The v5 checkpoint is experimental. It was trained on one event with provisional labels. The included sample is a short re-encoded excerpt of a development clip. Expect differences from earlier measurements on the original. Quiet playback and no audio are intentional.

**Clear clip** removes the current working copy and its results. Tests are excluded from training. The running server checks every ten minutes for inactive working folders older than one day. Download results before clearing or changing clips. Keep the sample, weights, uploaded files and any exports private.
