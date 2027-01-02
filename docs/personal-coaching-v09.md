# RallySense personal practice v0.9

This experimental extension of the v0.8 branch works without a ball trajectory. No validated stroke, spin or personal diagnosis ships with it.

## Review a recording

1. Open **Progress**. Save a nickname, playing arm, level, style and grip. Height, arm span and equipment are optional notes. Select the movement restriction option to suppress drills. The practice library offers general prompts and a log with undo. Its 33 entries span 24 drill families. All are pending coach review. Research links are context, not validation of individual exercises.
2. Choose **Analysis → Technique**. Select a camera angle and up to 60 minutes of stationary-camera footage. For avatar review choose up to 60 seconds. Use manual corners for two players. Inspect the candidate intervals against video replay before treating them as repetitions.
3. Under **Personal practice**, select the side, stroke, feed and session date. Check one player's non-overlapping repetitions. Confirm only comparable movements. The submitted selection is a user assertion and is never written to a training set. No persistent player recognition is assumed.
4. Review a single movement, compare two or more, or save statistics for at least three. White and green in the image-plane overlay show measured projections. Orange lines connect corresponding points. Change the comparison selection to inspect another repeat. The first movement is a baseline, not an ideal stroke.
5. Record a later set under the same conditions. Compare median duration, standard deviation and range of motion with the most recent earlier date. The same profile, player end, camera category, calibration mode, grip, arm, level, style, exercise preference, equipment, stroke and feed must match. The file digest excludes byte-identical repeats. Crops, re-encodes, identity and actual camera placement require human verification. No claims about improvement can be drawn from these deltas alone.

Browser storage is local to this origin and accessible to other users of the same browser. It contains profile settings, drill log, aggregate history and recording digests. Delete it with **Delete profile and history**. Ordinary server-side job storage is separate. The practice endpoint receives the job ID, selection and categorical context including the restriction flag. Nickname, equipment, height, span, date and history stay local. This is a single-owner application. Do not expose private jobs on an unauthenticated shared service.

## Measurements and alignment

- The six phase estimates can be missing. A rough pre-swing observation window is limited to 0.4 seconds. Wrist return is a proxy, not proof of full recovery. Projected shoulder angle, trunk inclination, elbow and knee angles, stance, wrist height and optional racket-to-wrist distance require sufficient samples. A single view does not measure weight transfer, axial rotation or racket face orientation.
- POST /api/coach/{job}/practice resolves up to 24 indices against stored observations. Require 3–60 samples per movement, visible torso and playing arm, and no gaps above 180 ms. Cameras must have a known view. Missing measurements remain absent.
- Constrained dynamic time warping aligns shoulder, elbow and wrist in hip-centred torso units. The normalized time band is 0.35 and maximum sample count ratio is 2. A separate similarity Procrustes residual removes translation, rotation and scale without reflection. Neither score measures correctness. The overlay follows the alignment path, not physical playback time.
- Duration outliers need at least five movements and positive median absolute deviation. The 3 × 1.4826 MAD threshold is exploratory. Review boundaries and feeding variation first. The filters and matching tolerances are engineering choices pending validation.

## Optional estimated 3D

Set RALLYSENSE_WORLD_TASK to an authorized local MediaPipe Pose Landmarker .task file in a Python environment with MediaPipe Tasks and the required graphics runtime. This is opt-in, applies to uncalibrated solo clips up to 60 seconds and adds CPU work. No model is downloaded or bundled. The existing offline exporter and Motion Lab JSON imports are also available. A missing dependency or absent model leaves the 2D workflow available.

The viewer supports half-speed replay, single-sample stepping, manual offset, front, side, rear and overhead projections, and a superimposed reference. View presets rotate the estimate. Retargeting uses the observed median model-estimated limb lengths and a two-link inverse kinematics solve with a clamped reach and reference bend plane. Insufficient lengths or degenerate geometry fall back to direction matching. Missing joints stay missing. This is illustrative skeletal rendering, not a measured corrected movement. The 3D comparison starts at each clip's first sample and uses elapsed time plus offset. The 2D comparison uses DTW.

## Building a reviewed reference library

Keep all packets outside Git. Use authorized demonstrations only. Generate an unapproved packet with a zero-based index from a v0.9 result or diagnostic report.

    python -m scripts.prepare_reference /private/result.json 0 /private/pending.json

The exporter strips unrelated metadata and never sets approval, technique labels, permissions or target ranges. Up to 60 normalized 2D samples and optional aligned estimated world landmarks may be included. Treat these as private derived data. A coach and rights holder must actually review them before any distribution. The eventual collection target of 300 demonstrations is still open.

This version moves correction selection out of generic job analysis. Migrate any old references manually after review. The operator-controlled approved.json in RALLYSENSE_SHOT_MODELS may include a personal_references array together with validated model entries described in shot-intelligence-v08.md. Do not accept browser uploads as approval. For each reviewed packet supply the following fields.

- Validated provenance in coach, review_id, source, reference_animation and permission_id. Approval must be approved and rights must be cleared. The service checks fields, not signatures or the authenticity of permissions. Only include materials cleared for display to the user.
- Exact arm, camera view, stroke, hand, level, grip, style and feed. Use the values in app/personal.py and app/coach_ai.py. A model must independently recognize the same hand and stroke through validated heads. A manually selected stroke cannot trigger a correction.
- A supported projected metric such as elbow_deg, a reviewed excursion range [low, high], direction above or below, and a positive max_distance no greater than one torso length. Include a correction, why it matters and a drill. Never infer thresholds from an individual reference example.
- The first selected movement is checked against compatible rules. Contradictory advice, insufficient evidence or a restricted profile suppress a correction. A matched demo may also open in Motion Lab if both sequences have estimated XYZ. Uploaded comparisons are always illustrative.

## Verification and remaining work

Run the application and vendored pytest suites separately with PYTHONPATH=.:vendor/ttanalytics/src. For a private integrated browser diagnostic use python tests/shot_video_check.py VIDEO PRIVATE_OUTPUT. Use an authorized short solo crop with movement and local model dependencies. Keep the output private.

Tests use synthetic fixtures for approved-rule paths, movement alignment, multiple sessions, duplicate rejection and deletion. No review or ground truth follows from those fixtures. The real four-second diagnostic produced four movement candidates, two per arm, with 36 retained 2D poses and 38 estimated 3D samples. This clip cannot establish a comparable three-repetition baseline. Independent player and session validation, coach-reviewed references and verified stroke labels remain necessary. No new learning model was trained on these provisional observations.

## Full-body viewer update

Motion Lab renders an original 3D mannequin with elliptical body sections, depth-tested surfaces, soft contact shading and two finishes. Select **Pearl mannequin** or **Training kit** and drag the figure to orbit. **Joint view** shows the original confidence-gated positions. The stage is hip-relative. The cast shadow, body dimensions, fingers, shoes and clothing illustrate motion and cannot establish floor contact, grip, anatomy or racket orientation.

The optional Python exporter now detects each sampled frame independently. It can retry a padded view on weak or inverted estimates, and skips inverted torsos or ambiguous multiple people in upright recordings. The optional frame field `avatar` contains model predictions for missing landmarks and directions for hands and feet. These are private, lower-confidence visualization data. Turn off the limb-estimate toggle to omit them. They do not populate `joints`, enter metrics or appear in reviewed reference packet exports. Older JSON exports still work, but unresolved limbs may be absent. The body view smooths adjacent high-rate samples for display only.

The dashboard uses the normal sampling rate. For a denser private export, run the following with MediaPipe and a local task file, then import the JSON as the observed motion.

    python -m app.pose3d /private/solo.mp4 /private/model.task /private/body.json --fps 30

A four-second, 30 FPS development run retained 116 of 120 samples with the new exporter. This count describes coverage on one clip. It does not measure accuracy. Earlier 3D sample counts in this document describe the previous exporter.

## Rally comparison

Use Match with player tracking enabled and a calibrated table. Choose a short
interval containing both players. The comparison appears for intervals up to
60 seconds when both ends have usable shoulder and hip samples. The player
at the near end wears violet and the far player wears teal. Check assignments
against the footage, particularly with officials and neighboring courts.

For intervals up to 12 seconds, a configured RALLYSENSE_WORLD_TASK enables
per-player depth estimation. Crops with missing or ambiguous matches fall
back to image-plane figures. The display aligns estimated body shape to
tracked image positions. It does not reconstruct metric court depth.

Pause near a strike, select the player and playing arm, and choose **Set
contact here**. Step frames or play at quarter speed. The alternative view
rotates the upper arm and forearm in the camera plane around the selected
time. The opponent continues the recorded motion. The green arc starts at
a candidate paddle centre or near the wrist and goes to a separately chosen
target. It illustrates a scenario. It cannot predict flight from an arm
angle or establish that a change improves technique.

Orange positions exclude interpolated points. If tracking fails, open
**Mark a missed ball** and tap a visible ball on the paused preview. The
replay maps the tap into the calibrated view when alignment is available.
**Restore this frame** reverts the edit. Edits are temporary and do not
change exported measurements, coaching, or training labels.

## Point clips

Open **Video review** after Match analysis. Select a clip to replay its
ending, or use **Play group** to play only the current selection in time
order. Rally windows include up to 0.6 seconds after the last tracked event
and are capped at six seconds. Long rallies have at least five estimated
shots. Movement-only clips group nearby motion candidates outside detected
rallies and may include activity between points.

Select **Near player** or **Far player** by calibrated table end. When players
change ends, switch the selector to follow the same person. Won and Lost
include estimates and reviewed results. **Won** and **Lost** on a row confirm
or correct the selected player’s outcome and update both ends. Tap the same
label again to leave it unreviewed. **Unsure** suppresses a prediction and
**Reset estimate** restores it. Earlier personal labels need an assigned end. The star saves a favorite. Combine the outcome tabs with the
group selector, for example **Lost** and **Long**. To add a missed moment,
pause at its end and choose **+ Clip here** for up to five seconds before
and one second after the playhead. Removing a manual clip leaves the
recording intact.

Labels and manual times are browser-local, keyed by recording and analysis
window when a recording fingerprint is available, otherwise by job and
window. They do not modify coaching or training data. Clips are playback
windows into the existing preview and require access to that video.


### Point classification

Each rally in the API and rallies JSON has a length group and a point object
with status, reason, evidence frame, winner, loser and both players’ results.
Summary JSON aggregates estimates by end. Local review edits remain separate.

The experimental singles rules require two opposing hits and evidence of an
incoming bounce. The classifier examines raw bounces before the rally summary
selects one landing per shot. A double bounce on the receiving end suggests
the hitter won. A return bouncing on the hitter’s own side suggests a loss.
A receiving-side bounce followed by sustained outward travel beyond the
projected end line suggests an unreturned shot. Projection can mislead when
the ball is airborne. Missing tracks, ambiguous landings and unsupported
endings remain unknown. Serve faults, lets and umpire decisions require
human review. These estimates have no verified scoring accuracy.
