# Blur-aware ball tracking: own-weight experiment

Upstream: https://github.com/cogsys-tuebingen/blurball (MIT code; preserve notices and audit dependencies at pinned revision).
Paper: https://cogsys-tuebingen.github.io/blurball/
Do not download upstream pretrained weights or dataset for this experiment. Random initialization only, including backbone. Audit configuration for implicit pretrained downloads.

## Dataset contract
Use original or explicitly commercially authorized recordings and synthetic assets. Keep source video, session, permission record, frame timestamp and original resolution. Label visible ball streak endpoints in original pixels; midpoint, length and undirected orientation are derived. Mark invisible/occluded frames separately; do not treat unknown labels as negatives. Mark distracting balls on neighboring courts as hard negatives for selected-court task. Split entire recording sessions before extracting temporal windows to prevent leakage.

## Training
1. Verify upstream CSV schema and map our labels to it.
2. Pin upstream code revision, preserve license, audit dependency and asset licenses.
3. Train with upstream train_blur config from scratch on GPU, verify no pretrained initialization.
4. Compare against current 3-frame U-Net on identical held-out sessions. Report precision, visible-ball recall, pixel error, false positives on empty frames and neighboring courts, stratified by blur length and FPS.
5. Run inference in original resolution or overlapping high-resolution crops; test crop boundary and temporal alignment.
6. Integrate only verified checkpoint behind optional detector selection; retain measured vs inferred positions. No merge or production deployment before validation.

## Initial collection targets (not existing data)
10,000–30,000 labeled frames across at least 20 separate sessions, including fast blurred shots, occlusions, stationary/no-ball scenes and neighboring courts. Start pilot with 1,000–2,000 frames. Reserve entire sessions for validation and final test. Include 30 FPS recordings and native high-FPS recordings with real exposure metadata where available. Synthetic blur must model exposure, not simply connect consecutive frame positions.

## Provenance
Record upstream SHA, licenses, recording permissions, split manifest, config, seed, training logs, checkpoint SHA256, and evaluation report. No accuracy claim until held-out real video evaluation. No paid resources authorized.
