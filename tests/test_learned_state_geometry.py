import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
from experiments.learned_state_geometry.run import GeometryOperator, analytic, generate, tensors


def test_exact_support_in_both_geometries_and_permutation():
    support, starts, chain, _, _ = generate(np.random.default_rng(2), 16, 4, 'seen')
    model = GeometryOperator()
    s, x, c = tensors(support, starts[:, 0], chain)
    rows = torch.arange(len(s))[:, None, None]
    groups = torch.arange(s.shape[1])[None, :, None]
    for factorized in (False, True):
        kernel = model.kernel(s, factorized)
        assert torch.allclose(kernel.sum(-1), torch.ones_like(kernel[..., 0]))
        assert (kernel[rows, groups, s[..., 0]].argmax(-1) == s[..., 1]).all()
        assert torch.allclose(kernel, model.kernel(s.flip(-2), factorized), atol=1e-6)
    for arm in ('joint', 'factorized', 'path'):
        out = model(s, x, c, arm)
        assert torch.allclose(out.sum(-1), torch.ones_like(out[:, 0]), atol=1e-6)
        assert torch.isfinite(out).all()


def test_known_family_oracle_is_correct_when_identified():
    rng = np.random.default_rng(31)
    for family in ('seen', 'held_nonbijective', 'cross'):
        support, starts, chain, out, _ = generate(rng, 128, 8, family)
        pred, valid = analytic(support, starts, chain, family)
        assert valid.any()
        assert np.array_equal(pred[valid], out[valid])
        assert np.all(starts[..., None] != support[np.arange(128), chain[:, 0], None, :, 0])
        if family == 'held_nonbijective':
            assert (out[:, 0] == out[:, 1]).any()


def test_path_surrogate_and_factorized_gradient_finite():
    data = generate(np.random.default_rng(41), 32, 3, 'seen', True)
    s, x, c, y = tensors(data[0], data[1][:, 0], data[2], data[3][:, 0])
    for arm in ('factorized', 'path'):
        model = GeometryOperator()
        p = model(s, x, c, arm)
        torch.nn.functional.nll_loss(p.clamp_min(1e-9).log(), y).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert any(p.grad.abs().sum() > 0 for p in model.parameters())
