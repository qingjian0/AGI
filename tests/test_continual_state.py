"""Regression for deterministic constrained-rehearsal coverage."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from experiments.continual_state.run import coreset


def test_coreset_spans_opposite_clusters():
    vectors = torch.tensor([[1.,0.], [1.,.1], [-1.,0.], [-1.,.1]])
    assert coreset(vectors, 2, 0) == [0,2]


def test_coreset_ties_unique_and_invalid_rejected():
    vectors = torch.ones(6,4)
    selected = coreset(vectors, 6, 3)
    assert selected[0] == 3 and sorted(selected) == list(range(6))
    with pytest.raises(ValueError):
        coreset(vectors, 7, 0)


def test_coreset_representation_does_not_read_query_answer():
    from agi_ai.adaptive_cognition_training import CopySequence
    from experiments.adaptive_cognition_training.run import Example
    from experiments.continual_state.run import representations

    torch.manual_seed(12)
    model = CopySequence(4)
    cases = [(Example("str.join", b"str.join('-', ['a', 'b'])", ans), [])
             for ans in (b"'a-b'\n", b"counterfactual answer\n")]
    hist, state = representations(model, cases)
    assert torch.equal(hist[0], hist[1])
    assert torch.allclose(state[0], state[1], atol=1e-6, rtol=0)
