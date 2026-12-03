import numpy as np
import pytest
import torch

from ctx.coreml.export import export_variants, is_macos, predict
from ctx.smoke import TinyCNN

pytestmark = pytest.mark.skipif(not is_macos(), reason="Core ML predict solo funciona en macOS")


def test_fp32_and_w8_match_pytorch(tmp_path):
    torch.manual_seed(0)
    model = TinyCNN().eval()
    x = np.random.default_rng(0).normal(size=(8, 6, 250)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    paths = export_variants(model, torch.from_numpy(x[:1]), tmp_path, "tiny", variants=("fp32", "w8"))
    assert set(paths) == {"fp32", "w8"}
    np.testing.assert_allclose(predict(paths["fp32"], x), ref, atol=1e-4)
    assert np.max(np.abs(predict(paths["w8"], x) - ref)) < 0.05
