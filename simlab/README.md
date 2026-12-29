# TT SimLab v0.1
Run from repository root:
python -m simlab.generate --out synthetic/train --sequences 100 --fps 60 --seed 7
python -m simlab.generate --out synthetic/validation --sequences 20 --fps 60 --seed 99

Outputs JPEG triplets, manifest.json and labels.json compatible with the existing learned detector loader, plus 3D ball and table corner metadata. Split by sequence, not adjacent frames. Keep synthetic validation separate from real match validation.

This is a schematic renderer, not photorealistic. Physics includes approximate drag and bounce, not spin, paddle contacts or realistic rally generation. Idle scenes and distractors are simplified. No new neural weights are trained. Run offline, not on Render.
