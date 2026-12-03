"""T9 tests: place windows + shape, no group leakage, OOF parquet schema, Core ML variant parity.

The place model is a small magnetic-fingerprint 1D-CNN (ctx.place). These tests use the real SNU
windows written by `make ingest` (data/interim/snu/windows_place.npz) when present, and otherwise
skip, so the suite stays green on a machine without the data.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ctx.labels import PLACES
from ctx.place.model import N_CHANNELS, N_CLASSES, PlaceCNN, example_input
from ctx.place.train import (
    assert_no_group_leakage,
    group_kfold,
    load_windows,
    macro_f1_present,
    meanstd_features,
    softmax,
)
from ctx.features import PLACE_WIN
from ctx.paths import interim_dir, repo_root, results_dir

FIXTURES = repo_root() / "ios" / "ContextCore" / "Tests" / "ContextCoreTests" / "Fixtures"


def _have_windows() -> bool:
    return (interim_dir() / "snu" / "windows_place.npz").is_file()


def test_model_forward_shape():
    model = PlaceCNN(np.zeros(N_CHANNELS), np.ones(N_CHANNELS)).eval()
    out = model(example_input())
    assert tuple(out.shape) == (1, N_CLASSES)
    assert N_CLASSES == len(PLACES) == 5
    assert tuple(example_input().shape) == (1, 3, PLACE_WIN)


def test_softmax_and_meanstd_shapes():
    logits = np.array([[1.0, 2.0, 3.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    p = softmax(logits)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert (p >= 0).all()
    X = np.random.default_rng(0).standard_normal((7, 3, 100)).astype(np.float32)
    f = meanstd_features(X)
    assert f.shape == (7, 6)  # per-channel mean then std, 3+3


def test_windows_load_and_shape():
    if not _have_windows():
        pytest.skip("run `make ingest` (T8) first")
    data = load_windows()
    X = data["X"]
    assert X.ndim == 3 and X.shape[1:] == (3, PLACE_WIN)
    assert len(X) == len(data["y"]) == len(data["group"]) == len(data["phone"])
    # labels index into PLACES and only the 4 present classes appear
    assert set(data["y"].tolist()) <= set(range(N_CLASSES))
    present = {PLACES[i] for i in set(data["y"].tolist())}
    assert present <= {"library", "lecture", "cafeteria", "parking"}
    assert "other" not in present  # the 2026-12-03 recordings have no `other`


def test_group_kfold_has_no_leakage():
    if not _have_windows():
        pytest.skip("run `make ingest` (T8) first")
    groups = load_windows()["group"]
    folds = group_kfold(groups)
    # one fold per unique recording
    assert len(folds) == len(set(groups.tolist()))
    # the tested group must not appear in the training side of its fold
    assert_no_group_leakage(folds, groups)
    for train, test in folds:
        assert len(set(groups[test].tolist())) == 1
        assert set(groups[train].tolist()).isdisjoint(set(groups[test].tolist()))


def test_oof_parquet_schema():
    path = results_dir() / "place" / "oof_predictions.parquet"
    if not path.is_file():
        pytest.skip("run `make place` (T9) first")
    import pandas as pd

    df = pd.read_parquet(path)
    expected = ["window_index", "group", "phone", "true_place"] + [f"prob_{c}" for c in PLACES]
    assert list(df.columns) == expected
    prob_cols = [f"prob_{c}" for c in PLACES]
    # probabilities sum to 1 per row and are in [0, 1]
    sums = df[prob_cols].to_numpy().sum(axis=1)
    np.testing.assert_allclose(sums, 1.0, atol=1e-5)
    assert (df[prob_cols].to_numpy() >= -1e-9).all()
    assert set(df["true_place"]) <= set(PLACES)
    assert set(df["phone"]) <= {"A", "B"}
    assert df["window_index"].is_monotonic_increasing


def test_place_metrics_present_and_reasonable():
    path = results_dir() / "place" / "metrics.json"
    if not path.is_file():
        pytest.skip("run `make place` (T9) first")
    m = json.loads(path.read_text())
    assert m["classes"] == PLACES
    assert m["present_classes"] == ["library", "lecture", "cafeteria", "parking"]
    for key in ("loso", "cross_phone"):
        assert 0.0 <= m["cnn"][key].get("macro_f1", m["cnn"][key].get("macro_f1_mean", 0)) <= 1.0
    assert 0.0 < m["temperature"]


def test_macro_f1_present_ignores_other():
    # `other` (index 4) has no data; predicting it for a true class must not be rewarded, and a
    # perfect prediction over the 4 present classes scores 1.0.
    y = np.array([0, 1, 2, 3])
    assert macro_f1_present(y, y.copy()) == pytest.approx(1.0)
    wrong = np.array([4, 4, 4, 4])  # all predicted as the dead class
    assert macro_f1_present(y, wrong) == pytest.approx(0.0)


def test_place_logits_fixture_exists():
    path = FIXTURES / "place_logits_smoke.json"
    if not path.is_file():
        pytest.skip("place logits fixture not generated yet (run `make place`)")
    data = json.loads(path.read_text())
    assert data["classes"] == PLACES
    assert data["temperature"] > 0
    assert len(data["features"]) == len(data["logits"]) == len(data["labels"])
    f0 = np.asarray(data["features"][0])
    assert f0.shape == (N_CHANNELS, PLACE_WIN)
    assert len(data["logits"][0]) == N_CLASSES


def test_place_coreml_variants_match_pytorch():
    """T9 parity: each exported variant agrees with PyTorch on the predicted class (macOS only)."""
    from ctx.coreml.export import VARIANTS, is_macos, predict

    if not is_macos():
        pytest.skip("Core ML predict only runs on macOS")
    if not _have_windows():
        pytest.skip("run `make ingest` (T8) first")
    models = repo_root() / "ios" / "ContextTunes" / "Resources" / "Models"
    if not (models / "place_fp32.mlpackage").exists():
        pytest.skip("place models not exported yet (run `make export-place`)")

    import torch

    from ctx.place.export import load_trained
    from ctx.place.train import predict_logits

    try:
        model, _ = load_trained()
    except FileNotFoundError:
        pytest.skip("trained place weights not present")
    X = load_windows()["X"].astype(np.float32)
    idx = np.linspace(0, len(X) - 1, min(128, len(X)), dtype=int)
    Xe = X[idx]
    ref = predict_logits(model, Xe, torch.device("cpu")).argmax(1)

    thresholds = {"fp32": 0.99, "fp16": 0.99, "w8": 0.97, "w8a8": 0.85}
    for v in VARIANTS:
        path = models / f"place_{v}.mlpackage"
        if not path.exists():
            continue
        pred = predict(path, Xe).argmax(1)
        agree = float((pred == ref).mean())
        assert agree >= thresholds[v], f"{v} agrees only {agree:.3f} with PyTorch argmax"
