import pytest

torch = pytest.importorskip("torch")
from agi_ai.unified import SuffixMemory, UnifiedModel


def test_identical_demos_do_not_certify_incompatible_routes():
    before = torch.tensor([[0, 0], [1, 1]])
    after = before.clone()
    state = torch.tensor([0, 1])
    _, known = UnifiedModel.certified_transition(before, after, state)
    assert not known.any()
    predicted, known = UnifiedModel.certified_transition(before, after, torch.tensor([1, 1]))
    assert known.all()
    assert predicted.tolist() == [1, 1]


def test_observable_route_and_conflicting_demo():
    before = torch.eye(3, dtype=torch.long)
    after = before[:, [2, 0, 1]]
    result, known = UnifiedModel.certified_transition(before, after, torch.tensor([0, 1, 1]))
    assert known.all() and result.tolist() == [1, 0, 1]
    _, known = UnifiedModel.certified_transition(before, torch.zeros_like(before), before[0])
    assert not known.any()


def test_suffix_empty_and_malformed_fail_closed():
    with pytest.raises(ValueError):
        SuffixMemory([])
    with pytest.raises(ValueError):
        SuffixMemory([b"short"])
    store = SuffixMemory([b"123456789"])
    with pytest.raises(ValueError):
        store.read(torch.zeros((1, 7), dtype=torch.long))
    assert store.read(torch.zeros((0, 8), dtype=torch.long)).shape == (0, 256)
