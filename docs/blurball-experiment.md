# Offline BlurBall experiment

Use the separate BlurBall checkout. Keep private inputs and all generated files outside Git. There are no production changes, automatic downloads or pretrained initializers. See [source and licensing](../vendor/blurball/PROVENANCE.md).

## Reproduce on a CPU

Use Python 3.11 or newer and the repository dependencies. Run from the repository root. The following commands assume a private sibling directory.

    python -m scripts.blur_inventory ../private/v2.json ../private/videos ../private/audit.json
    python -m scripts.blur_train ../private/synth --steps 100 --seed 310
    python -m scripts.blur_train ../private/synth --steps 400 --seed 310 --resume
    python -m scripts.blur_synthetic_eval ../private/synth/weights.pt

The inventory checks source byte counts and hashes, counts frames sequentially, reads orientation and displayed dimensions, and screens for aligned or time-shifted matches using five consecutive one-second samples. Five seconds of resemblance can reflect a static court. Very short, edited and cropped duplicates can escape this screen. Review matches and group the entire event conservatively before splitting. Keep the original checkpoint.

This experiment uses the official 1,488,531-parameter BlurBall model. The CPU pilot trains on 48 × 64 local crops with three RGB time steps, three streak heatmaps, AdamW and weighted BCE. It changes the upstream training recipe and input size. The simulator integrates sub-frame exposures along a parabolic flight, adds sensor noise, lines, static markings, moving balls in a neighboring lane and empty examples. The synthetic data is simplified. It does not reproduce a phone camera, all types of lighting or player motion. Replaying each step uses that step's seed. Resume checks the training configuration. The model is fully convolutional. The per-crop heatmap peak supplies a score, not a calibrated probability.

## Real input gate

Only use accepted data with independently verified sessions. Prepare the private approval ledger from blur_preflight.py and the manifest from validate_blur_manifest.py. Add court and review columns. Accepted visible or absent rows require review=accepted and a nonempty court. Bind permission to permission_record and session to session_group. Supply endpoints in displayed native pixels. A cropped provisional proposal is insufficient to authorize a label. Unknown and occluded frames cannot become negatives. Only the last time step is supervised for real crops. The trainer verifies all source hashes before decoding and only draws training crops from the train split.

    python -m scripts.blur_train ../private/mixed --real ../private/videos ../private/ledger.csv ../private/labels.csv

This starts a new mixed run with random initialization. The split contract requires train, val and test groups. The mixed training path does not automatically select or promote weights. Evaluate separate validation sessions first and freeze all decisions before test. Keep Table 16 isolated by event, including its background appearances.

## Inference

Create a private job JSON with video and weights paths, clip number, court name, roi as [x,y,width,height], two manually selected player anchors in image pixels, expected diameter in pixels, start frame, count and optional checkpoint path. Use stable, single-shot intervals. The current player guidance is static and assumes a side view. Reset calibration after a cut.

    python -m scripts.blur_eval ../private/job.json ../private/output
    PYTHONPATH=.:vendor/ttanalytics/src python -m scripts.blur_compare ../private/job.json ../private/output/track.json ../private/ball_general_v07.pt ../private/paired.json

Motion compensation uses local affine registration of neighboring frames. A native-resolution motion mask and principal axes estimate candidate endpoints. The network scores the local temporal crops. Both trajectory sweeps reward consistent velocity and streak direction while allowing vertical reversals. Gaps require agreement of measured velocities on both sides. Green marks measurements and amber marks interpolation. Proposals and model outputs remain pending review. The candidate generator can miss stationary, dark, occluded or severely blurred balls. A camera cut can still need manual intervention.

The comparator scores direct detections only, excluding the initial context, unknowns, occlusions and the missing terminal context. Thresholds are three original pixels and a ten-pixel minimum streak for the fast-blur proxy. Continuity counts consecutive reviewed visible pairs with two matches. False positives per scored frame include wrong locations. Background rejection requires explicitly reviewed absent frames. No metric is defined for an empty denominator. Speed includes scanning and refinement but excludes rendering and one-time model loading. The baseline uses the highest ranked in-court General BallNet peak. Its full tracker is not being compared here.
