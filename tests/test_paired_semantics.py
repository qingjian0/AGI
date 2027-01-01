import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_paired_fixtures():
    path = Path(__file__).parents[1] / "experiments/paired_semantics/run.py"
    spec = importlib.util.spec_from_file_location("paired_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for names, templates in ((mod.SEEN, (0, 1)), (mod.UNSEEN, (2,))):
        x, y, texts = mod.panel(13, 20, names, templates)
        a = x.sort(dim=1).values.reshape(20, 2, -1)
        assert torch.equal(a[:, 0], a[:, 1])
        assert y.reshape(20, 2).sum(1).eq(1).all()
        assert len(set(texts)) == 40
        model = mod.PairedBehavior(False)
        z = model(x).reshape(20, 2)
        assert torch.equal(z[:, 0], z[:, 1])
        model = mod.PairedBehavior(True)
        model(x).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
