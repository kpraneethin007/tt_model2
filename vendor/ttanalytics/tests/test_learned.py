"""Checks for the learned detector's data handling (training itself is too slow for CI)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ttanalytics.labeling import labels_from_synthetic  # noqa: E402
from ttanalytics.learned import (  # noqa: E402
    IN_H,
    IN_W,
    build_model,
    gaussian_heatmap,
    heatmap_peaks,
    load_labelled_folder,
    prepare_triplet,
)


def test_heatmap_peak_round_trip():
    hm = gaussian_heatmap(960.0, 540.0, 1920, 1080)
    peaks = heatmap_peaks(hm, 0.5)
    assert len(peaks) == 1
    x, y, score = peaks[0]
    assert abs(x - IN_W / 2) < 0.5 and abs(y - IN_H / 2) < 0.5 and score > 0.9
    assert heatmap_peaks(gaussian_heatmap(None, None, 1920, 1080), 0.5) == []


def test_prepare_triplet_shape_and_identity_warp():
    frames = [np.full((720, 1280, 3), v, np.uint8) for v in (10, 20, 30)]
    x = prepare_triplet(frames, [np.eye(3), None, None])
    assert x.shape == (9, IN_H, IN_W) and x.dtype == np.float32
    assert np.allclose(x[0], 10 / 255) and np.allclose(x[6], 30 / 255)


def test_model_output_shape():
    model = build_model().eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 9, 128, 128))
    assert out.shape == (1, 1, 128, 128)


def test_synthetic_labelled_folder(tmp_path):
    n = labels_from_synthetic(tmp_path, shots=2, fps=30, seed=3, every=4)
    samples = load_labelled_folder(tmp_path)
    assert len(samples) == n
    assert any(s.x is not None for s in samples) and any(s.x is None for s in samples)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert all(len(it["frames"]) == 3 for it in manifest["items"])
