import numpy as np
import pytest

from ctx.features import activity_features, place_features


def test_activity_features_shapes_and_values():
    rng = np.random.default_rng(0)
    a = np.array([0.0, 0.0, 9.81]) + rng.normal(0, 0.01, (250, 3))
    w = rng.normal(0, 0.01, (250, 3))
    f = activity_features(a, w)
    assert f.shape == (6, 250)
    # with gravity ~ +z and tiny noise: |a| ~ 9.81, a_v ~ 9.81, a_h ~ 0
    assert np.median(f[0]) == pytest.approx(9.81, abs=0.1)
    assert np.median(f[1]) == pytest.approx(9.81, abs=0.1)
    assert np.median(f[2]) < 0.1


def test_activity_features_rotation_invariant_magnitudes():
    # |a|, a_v, a_h must be invariant to a fixed rotation of the whole window.
    rng = np.random.default_rng(1)
    a = np.array([0.2, 0.1, 9.8]) + rng.normal(0, 0.3, (250, 3))
    w = rng.normal(0, 0.2, (250, 3))
    f0 = activity_features(a, w)
    # random rotation matrix via QR
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    f1 = activity_features(a @ q.T, w @ q.T)
    np.testing.assert_allclose(f0, f1, atol=1e-9)


def test_place_features_channel_first():
    bvh = np.array([[40.0, 30.0, 50.0], [41.0, 29.0, 50.2]])
    f = place_features(bvh)
    assert f.shape == (3, 2)
    np.testing.assert_allclose(f[:, 0], [40.0, 30.0, 50.0])


def test_bad_shapes_raise():
    with pytest.raises(ValueError):
        activity_features(np.zeros((10, 3)), np.zeros((9, 3)))
    with pytest.raises(ValueError):
        place_features(np.zeros((10, 2)))
