# Vendored TT Analytics provenance

Source repository: https://github.com/kpraneethin007/tt-analytics
Source ref: main at integration time (2026-12-23).
Destination: vendor/ttanalytics/

Copied project modules and tests are retained with their original module-level docstrings. The source repository did not expose a root LICENSE file in its tracked tree at integration time. Confirm ownership and add an explicit project licence before external redistribution or commercial deployment. The RTMPose dependency's package licence does not automatically license all copied project code or training data.

The optional ball_indore.pt weights were copied from the source repository's models/ball_indore.pt. See MODEL_CARD.md for training provenance and limitations. It was trained on a single junior tournament video; do not treat its reported held-out results as broad generalisation.

RallySense modifications are in app/, root requirements.txt, README.md and .github/workflows/tests.yml.