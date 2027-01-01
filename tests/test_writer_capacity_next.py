from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_prefix_reference_matches_streaming_writer():
    import importlib.util

    from agi_ai.causal_writer import CausalWriter

    path = Path(__file__).parents[1] / "experiments/writer_capacity_next/model.py"
    spec = importlib.util.spec_from_file_location("mode_writer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for seed in (53, 67, 79):
        for width in (8, 24):
            torch.manual_seed(seed)
            ref = module.ModeWriter(width, "prefix").double()
            actual = CausalWriter(width).double()
            actual.load_state_dict(ref.state_dict())
            pairs = torch.randint(256, (3, 17, 2))
            x, y = ref.encode(pairs), actual.encode(pairs)
            assert torch.allclose(x, y, atol=1e-12, rtol=1e-12)
            gx = torch.autograd.grad(x.square().sum(), tuple(ref.router.parameters()))
            gy = torch.autograd.grad(y.square().sum(), tuple(actual.router.parameters()))
            assert all(torch.allclose(a, b, atol=1e-12, rtol=1e-12)
                       for a, b in zip(gx, gy, strict=True))
