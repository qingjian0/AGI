import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from experiments.experience_structure.run import (
    EventSequence,
    counterfactual,
    episode,
    group_baseline,
    packed,
)


def test_event_counterfactual_changes_answer_not_length():
    rng = random.Random(42)
    for _ in range(32):
        row = episode(rng)
        changed = counterfactual(row)
        assert len(row[0]) == len(changed[0])
        assert row[1] != changed[1]
        assert group_baseline(row[0]) == row[1]
        assert group_baseline(changed[0]) == changed[1]
        assert all(c not in row[0] for c in row[1])


@pytest.mark.parametrize("content,signal", [(False,None),(True,None),
                                           (True,"entropy"),(True,"surprise")])
def test_event_state_is_causal_and_padding_inert(content,signal):
    torch.manual_seed(123)
    model = EventSequence(content=content,signal=signal).double()
    ids = torch.randint(0, 256, (2, 20))
    cut = 10
    whole, gates = model(ids, diagnostic=True)
    prefix, prefix_gates = model(ids[:, :cut], diagnostic=True)
    torch.testing.assert_close(whole[:, :cut], prefix)
    torch.testing.assert_close(gates[:, :cut], prefix_gates)
    mask = torch.arange(20).expand(2, -1) < cut
    invalid = ids.masked_fill(~mask, -2000)
    masked, masked_gates = model(invalid, mask, diagnostic=True)
    torch.testing.assert_close(masked[:, :cut], prefix)
    torch.testing.assert_close(masked_gates[:, :cut], prefix_gates)
    assert not masked[:, cut:].any()
    assert not masked_gates[:, cut:].any()
    with pytest.raises(NotImplementedError):
        model.advance(ids)
    x, _, valid, _ = packed([episode(random.Random(7)), episode(random.Random(8))])
    model(x, valid).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
