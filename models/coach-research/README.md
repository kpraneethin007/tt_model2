# RallySense Coach experimental checkpoints

These are development models without independent validation. Keep them outside the approved model directory. See docs/shot-intelligence-v08.md for the experiment and limitations.

* racket.pt contains a 300-step synthetic RacketNet. center.pt is its 180-step center-only adaptation using 14 provisional observations.
* tcn.pt and transformer.pt each used two provisional intervals over 100 steps. Only the stroke head received supervision. Hand and spin outputs are untrained.

Run `sha256sum -c SHA256SUMS` here. Load with torch.load using weights_only=True and map_location="cpu". Pass the model entry to load_state_dict on app.racket.RacketNet() or app.shot_models.StrokeNet(checkpoint["architecture"]) as appropriate.
