# v0.7 experimental coaching development

This draft extends the existing upload flow with a **Technique mode** checkbox. Blank corners now select fixed-camera, uncalibrated solo practice; frames containing multiple detected subjects are discarded. Enter manual corners to select near/far players. Neither technique mode initializes the ball detector. The solo subject occupies the first internal report slot and has no verified identity continuity. Pose is sampled at up to 10 Hz for clips of 60 seconds or less (3 Hz for longer clips) and remains optional in normal analysis. Use short clips to limit CPU cost. Near/far means table end, not a persistent player identity.

## Motion review

- The result includes normalized image-plane pose frames, raw 2D angles and coverage-gated joint statistics. Three-sample median smoothing does not invent missing joints or bridge a gap.
- Sustained projected wrist motion relative to the shoulder is labeled an arm-motion candidate, NOT a confirmed hit, stroke type, or contact phase. The current thresholds are exploratory.
- Save a motion JSON and import a prior recording for side-by-side comparison and timestamp-aligned playback. Use the same camera and selected end; elapsed-time alignment is not stroke-phase synchronization. Reference files are not automatically considered correct.
- Coaching prompts link measured features to two research-grounded review topics. Drills are general suggestions pending a coach's review, not diagnoses. The research does not establish universal angle targets for our single-camera observations.

## Optional estimated 3D motion lab

The existing RTMPose output is 2D; it is never lifted by making up a Z coordinate. A separate offline exporter uses the MediaPipe Pose Landmarker model's estimated hip-relative world landmarks. See the official model documentation: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker

Install MediaPipe in a supported local Python environment (not the production server), and obtain a compatible local Pose Landmarker .task model after reviewing the model/license. The exporter does not download assets or send footage elsewhere.

    pip install mediapipe opencv-python
    python -m app.pose3d cropped_player.mp4 pose_landmarker_full.task actual.json --fps 10
    python -m app.pose3d coach_reference.mp4 pose_landmarker_full.task reference.json --fps 10

Use a clip containing one visible player; ambiguous multi-person frames are rejected. Model-inferred 3D is not motion-capture ground truth. Identity continuity, depth accuracy and speed are unvalidated. In the web dashboard's Estimated 3D motion lab import actual.json and reference.json, then rotate the view and synchronize by elapsed time. The viewer projects model XYZ coordinates as a simplified articulated figure, not a Blender skin/rig. No reference is labeled coach-approved by the software.

### Optional browser extraction

The draft also supports direct single-player video extraction in the Estimated 3D motion lab. Select a local .task file obtained under appropriate model terms, select a cropped player/reference video (or reuse the main selected video), choose a start time and explicitly opt in. The pinned MediaPipe Tasks Vision 1.4.0 runtime is loaded from jsDelivr on demand. Google documents on-device inference and possible usage/performance metrics; review the consent notice. Processing is limited to 60 seconds and a 10 Hz sampling target, rejects ambiguous multiple detections, and loads retained model-estimated XYZ directly into the viewer. This path does not increase production server inference load. Runtime/model compatibility and real-browser inference still require manual validation. The supplied reference is not a validated correction.

### Reference comparison

The estimated 3D viewer allows a manual reference time offset and an optional proportion-matching transform. It uses medians of visible observed upper/lower arm and leg segment lengths (at least five samples) and preserves the reference limb directions while adapting lengths. Missing joints stay missing. These are model-estimated proportions, not measured anatomy, and the retargeted pose is an illustrative reference, not a validated personalized correction. The original reference file is unchanged. No automatic recommendation of a target posture is made.

## Release gates

- Full regression on latest PR revision; real-video CPU/pose inference, browser upload, both viewers and comparison need end-to-end testing before production merge.
- Obtain permitted, coach-reviewed reference motions and matched incorrect technique examples; validate the movement and diagnostic model on labeled footage.
- A production corrected-avatar generation algorithm, validated stroke classification, table-free multi-person tracking and full 3D rig retargeting are not complete.
- Existing Render main auto-deploy must be checked before any merge; avoid deploying this experimental branch until validation gates are met. No paid hosting changes.

## Additional predeployment checks

- The 2D scrubber now uses real source timestamps instead of sample indices, and clears the avatar in a missing-data gap rather than holding a stale pose during playback. The browser test uses actual Chromium DOM and canvas with synthetic landmarks, not model inference.
- An opt-in real-video diagnostic uses the publicly licensed [Table tennis.webm](https://commons.wikimedia.org/wiki/File:Table_tennis.webm), by Evworo, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The coaching PR CI attempts a bounded download, temporary crop and actual RTMPose technique-mode analysis, reporting retained pose samples and preview generation. It does not redistribute the video or transformed footage, and is not a coach-approved reference or quantitative accuracy benchmark. The diagnostic step is non-blocking for ordinary software regression; its logs must be reviewed separately before any release decision.
- The working environment cannot directly download model assets or access the public clip (DNS resolution failed). CI is the next available real-inference route. The library search found prior labeling data but not an original usable athlete video. Actual academy reference recordings with explicit permission and coach review remain necessary for personalized correction validation.
