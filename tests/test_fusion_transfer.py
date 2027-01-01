"""Checks for the held-out three-expert calibration experiment."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location(
    "fusion_transfer", Path(__file__).resolve().parents[1] / "experiments/fusion_transfer/run.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_document_balanced_constant_recovers_simplex_mle():
    mass = torch.eye(3)
    scale = torch.tensor([0.2, 0.3, 0.5])
    w = study.fit_constant(mass, scale, steps=5)
    assert torch.allclose(w, scale)


def test_anchored_router_has_nonzero_fixed_floor_and_correct_mass():
    torch.manual_seed(3)
    p = torch.randn(12, 3, 256).softmax(-1)
    y = torch.arange(12)
    scale = torch.full((12,), 1 / 12)
    r = study.fit_router(p, y, scale, 0.5, steps=2)
    w = 0.5 * study.ANCHOR + 0.5 * r.linear(r.features(p)).softmax(1)
    assert torch.allclose(w.sum(1), torch.ones(12))
    assert (w >= 0.5 * study.ANCHOR).all()
    assert study.metrics(p, y, w)["bpb"] > 0
