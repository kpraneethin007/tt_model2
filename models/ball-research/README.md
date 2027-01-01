# RallySense ball research checkpoints

Experimental models only. No independent tournament validation. These files do not activate a detector. See docs/blurball-experiment.md for the sample selection and limitations.

* Use pilot5/weights.pt for the expanded BlurBall pilot (300 updates, 493 eligible provisional triplets). The earlier pilot/ run also used 300 updates.
* synth/ contains the synthetic run at 400 updates and an earlier step100.pt snapshot.
* Each BlurBall latest.pt contains the corresponding model and optimizer state for resuming with scripts.blur_train. Copy to a separate working directory before resuming. Mixed training requires the original private training inputs.
* baseline.pt is the randomly initialized General BallNet run's selected model at epoch 15, identical to ball_general_v07.pt. general/last.pt contains the epoch 25 model. Neither is an input to BlurBall training.

Run `sha256sum -c SHA256SUMS` here to verify the files. Load with torch.load using weights_only=True and map_location="cpu". Pass the model entry to load_state_dict on scripts.blur_model.build() for BlurBall or ttanalytics.learned.build_model() for General BallNet.
