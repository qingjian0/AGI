import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location(
    "semantic_code",
    Path(__file__).resolve().parents[1] / "experiments/semantic_code/run.py",
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

from agi_ai.semantic_code import ByteBehavior


def test_program_labels_across_templates_and_renamings():
    for op in ("<", ">"):
        for swap in (False, True):
            labels = [
                study.execute(study.code(("aa", "bb"), 3, 4, t, op, swap))
                for t in range(3)
            ]
            assert len(set(labels)) == 1
    assert study.execute(study.code(("a", "b"), 3, 4, 0, "<", False)) == 1
    assert study.execute(study.code(("a", "b"), 4, 4, 0, "<", False)) == 0


def test_sorted_control_invariant_and_learned_model_budget():
    torch.manual_seed(19)
    model = ByteBehavior(ordered=False)
    torch.manual_seed(19)
    candidate = ByteBehavior(ordered=True)
    ids, y, _ = study.panel(19, 3, intervention=True)
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in candidate.parameters()
    )
    torch.testing.assert_close(model(ids), model(ids.flip(dims=(1,))))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(candidate(ids), y)
    loss.backward()
    assert candidate.embedding.weight.grad.abs().sum() > 0


def test_offline_labeler_rejects_outside_subset():
    with pytest.raises(ValueError, match="outside"):
        study.execute("out=abs(1)")


def test_same_byte_multiset_can_reverse_semantics():
    first = study.code(("a", "b"), 3, 4, 0, "<", False)
    second = study.code(("a", "b"), 3, 4, 0, "<", True)
    assert sorted(first) == sorted(second)
    assert study.execute(first) != study.execute(second)
