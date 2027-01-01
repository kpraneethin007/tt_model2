# RallySense AI Coach v0.8 workstream
Independent of PR #2 (pose/avatar) and PR #3 (BlurBall). Base main; integrate through reviewed contracts, not blind merges.

## Sequence
1. Dataset inventory and session grouping shared with ball workstream. Preserve private raw footage and permission records. Review stroke intervals and racket points with uncertainty. Separate motion hypotheses from spin ground truth.
2. RacketNet: center, head tip, handle and silhouette with visibility scores; temporal tracking; no face-normal or metric speed claim from ambiguous 2D view. Use authorized data and audited code/weights.
3. StrokeNet: pose and racket temporal windows with masks, hand and stroke heads, unknown/abstain; TCN baseline then ST-GCN comparison. Separate players and sessions in evaluation. Train from random weights unless commercial provenance is verified.
4. SpinNet: multilabel spin components with explicit evidence and uncertainty. Controlled labeled drills/instrumented recordings for ground truth; no RPM from 30 FPS pose. Optional ball and audio evidence.
5. ContactNet: candidate audio transients aligned to timestamps and motion, neighboring-table rejection. No confirmation from audio alone.
6. Technique engine: phase alignment, coverage-gated observations, coach-reviewed references and drills, no universal angle targets or fabricated corrections.
7. CoachAI: structured evidence retrieval, citations, explain observation vs hypothesis, no invented faults; player dashboard, session comparison, annotated video and reference motion.
8. Tests: schema, masks, missing modalities, session leakage, numerical checks, API/browser regression and real independent videos. Report macro F1, per-class precision/recall, confusion, abstention coverage and calibration; racket pixel error and visibility; spin metrics only on verified labels. Compare baseline and full models.
9. Integration: preserve existing FastAPI job/report flow and optional detector selection; review latest other branches before integration. No production merge or deployment until real validation and user release authorization. No paid resources.

Dataset: private Drive folder RallySense-complete-v1, 25 clips; coordinate access with user, not public links or raw footage in git. Existing code contract app/shot_intelligence.py is a starter, not a classifier. Record real metrics only.
