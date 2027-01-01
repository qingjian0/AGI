import pytest

torch = pytest.importorskip("torch")

from agi_ai.core import Core
from agi_ai.core_relation import relation_logits, relation_loss


def test_core_relation_exact_existing_api():
    m = Core(8)
    pairs = torch.randint(256, (2, 4, 2))
    query = torch.randint(256, (2,))
    logits = relation_logits(m, pairs, query, 2)
    torch.testing.assert_close(logits, m.lookup(m.encode(pairs), query, 2))
    relation_loss(m, pairs, query, query, 2).backward()
    assert m.embedding.weight.grad is not None
    assert m.write.weight.grad is not None


def test_direct_composition():
    from agi_ai.core_relation import direct_relation

    pairs = torch.tensor([[[7, 8], [8, 9], [9, 7]]])
    assert direct_relation(pairs, torch.tensor([7]), 2).item() == 9
