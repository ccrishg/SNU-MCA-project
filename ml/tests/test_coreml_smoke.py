import numpy as np
import pytest
import torch

from ctx.coreml.export import export_variants, is_macos, predict
from ctx.smoke import TinyCNN

pytestmark = pytest.mark.skipif(not is_macos(), reason="Core ML predict solo funciona en macOS")


def test_all_variants_track_pytorch(tmp_path):
    torch.manual_seed(0)
    model = TinyCNN().eval()
    x = np.random.default_rng(0).normal(size=(16, 6, 250)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    paths = export_variants(model, torch.from_numpy(x[:1]), tmp_path, "tiny", calibration=x[:16])
    assert set(paths) == {"fp32", "fp16", "w8", "w8a8"}
    # fp32 debe reproducir PyTorch; las variantes cuantizadas, acercarse (tolerancia creciente).
    np.testing.assert_allclose(predict(paths["fp32"], x), ref, atol=1e-4)
    for name, atol in (("fp16", 5e-3), ("w8", 5e-2), ("w8a8", 3e-1)):
        assert np.max(np.abs(predict(paths[name], x) - ref)) < atol, name
