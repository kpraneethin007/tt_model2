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

## First CPU pilot

The experiment started with the original branch head bb572d6. The CPU-only runtime reported no CUDA. The scratch run took 400 optimizer steps of four synthetic triplets each, including a restart at step 100 with the optimizer restored. No real footage was used in optimization. The final weights had SHA-256 `02dcb369284c4b14b690db1bd2bf9c2f7fc720f14d7357cba029d686e924d814`. On 256 separately seeded simulated patches, the middle-frame component centroid was within three pixels for 181 of 200 positive patches at step 100 and 200 of 200 at step 400. False activations fell from 46 of 56 empty patches to 2 of 56. Shared simulator assumptions limit these results.

The camera experiment used 1920 × 1080 footage at approximately 30 FPS. There were 15 provisional visible labels before processing. Two fell in the initial context. Nine unknowns were excluded. The same 13 visible examples informed the change to scoring. All had streaks at least ten pixels long.

| Method | Within three pixels | Wrong location | Missing |
| --- | ---: | ---: | ---: |
| General BallNet top in-court peak | 5 | 8 | 0 |
| Initial hybrid with neural veto | 1 | 9 | 3 |
| Revised motion association alone | 12 | 1 | 0 |
| Revised hybrid with soft neural score | 12 | 0 | 1 |

The revised run reported 106 direct measurements over 252 output frames and no interpolations. It processed 3.78 frames/s under concurrent CPU load. On the 13 eligible development frames, median error of reported points was 0.90 pixels. The comparison is biased by a small contiguous sequence, manual court selection and prior exposure of the baseline to this recording. The networks process different inputs. The identical hit counts for motion alone and the revised hybrid do not establish a neural improvement. No background rejection rate, independent precision, general recall or release claim can be made from these samples. The first-pass video also shows false locks on clothing and numbers. Avoid using tracker-derived labels for independent testing.

The private review now has 590 frame records across two same-court clips. Of these, 394 have provisional visible endpoints and 196 remain unknown. The new visual checks were on candidate-centered crops. They can miss the true ball elsewhere in the frame and require full-frame temporal verification before acceptance. The real training and release gates remain closed.

## Single-session development run

The footage belongs to one tournament. Treat the whole event as one group. The standard training gate above still requires independent groups. An explicit pilot accepts only a single train-only group with verified video hashes and permission records. Use a separate manifest with review=pilot_visual for provisional observations. Keep these observations out of acceptance and benchmark data. Checkpoints carry scope=single_session_training_only and cannot resume as standard runs.

    python -m scripts.blur_train ../private/pilot --real ../private/videos ../private/pilot-ledger.csv ../private/pilot-labels.csv --pilot --steps 300
    python -m scripts.blur_synthetic_eval ../private/pilot/weights.pt

The CPU run started from random weights with seed 310. Each of 300 updates combined two draws with replacement from 256 provisional visible triplets across two recordings and two simulated triplets. Unknown and occluded observations contributed no negative targets. The exported weights have SHA-256 `e2a986aeb899944b2e2fe115676921c594cd2c2fd6771706ad70e6731461146e`. The middle-frame synthetic probe found 200 of 200 simulated positives but activated on 15 of 56 empty patches. The earlier synthetic-only run activated on two. The training lengths differ and this probe measures a different output channel from the final-frame score used in tracking.

On another recording from this event, the network initially scored the following frame for each motion proposal. The corrected crop window ends on the proposal frame. When two preceding frames are unavailable the tracker uses motion alone. A short jump exceeding the speed limit can now be replaced with nearby measured candidates when both boundary velocities agree and a majority of intervening frames have supporting measurements. Single-frame interpolation remains flagged separately.

| Development comparison | Direct centers within three native pixels of 23 provisional centers |
| --- | ---: |
| General BallNet in-court peak | 16 |
| Mixed pilot before tracking fixes | 18 |
| Synthetic-only before tracking fixes | 19 |
| Mixed pilot after fixes | 22 |
| Synthetic-only after fixes | 22 |

These center-only observations are from one short rally used to debug tracking. The General model had prior exposure to this clip. Neither hybrid result establishes an independent performance estimate or an advantage from real-data training. The revised pilot processed 63 output frames at 2.78 frames/s on a shared CPU, with 46 measurements and one interpolated point. The other frames have no output point. No absent-frame or fast-blur benchmark was possible from the center-only observations. Keep production selection disabled pending independent validation and testing.

## Expanded single-event pilot

The approved working pool after exclusions and source holds contains 12,229 decoded frames. Sampling one court per frame cannot supply 20,000 independent frame labels. A cumulative review of 4,628 candidate crops identified 1,419 provisional visible positions. The remaining 3,209 are unknown. Of the provisional positions, 791 have estimated exposure segments at least ten native pixels long. This proxy depends on shutter speed and viewing geometry. Crop review does not establish true ball speed, frame-level absence or the frequency of missed proposals.

A new CPU run used the same seed, initialization policy and 300 updates with 493 eligible provisional triplets from six clips. Two non-training clips remained reserved for development diagnostics. No session-independent estimate is available.

On a phone recording, seeking directly to a frame via OpenCV produced the image one frame later than a full sequential decode. Starting at three different offsets reproduced the mismatch. Scanning, refinement, rendering and baseline comparison now advance from the beginning by decode count. This increases processing time for late segments. Recheck earlier offset-based results against sequential frame identity before reuse.

In the new short rally diagnostic both mixed checkpoints produced direct matches within three native pixels on 17 of 19 approximate visual centers. The segment and centers were selected after proposal inspection. One miss lacked a nearby candidate and the other selected the wrong candidate. This comparison provides no evidence that expanding the training subset improved generalization. Keep the pilot disabled in production.
