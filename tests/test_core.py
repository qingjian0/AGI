import pytest

torch = pytest.importorskip("torch")
from agi_ai.core import Core, graph, rules, windows


def test_typed_graph_oracle():
    edges, nodes, k = graph(16, 12)
    table = torch.full((16, 256), -1).scatter_(1, *edges.unbind(2))
    assert (table >= 0).sum() == 16 * 26
    x = nodes[:, 0]
    for i in range(13):
        x = table[torch.arange(16), x + 128 * k]
        assert torch.equal(x, nodes[:, min(i + 1, 12)])


def test_rule_query_is_hidden():
    pairs, q, _ = rules(80)
    assert not (pairs[:, :, 0] == q[:, None] + 64).any()


def test_shared_writer_gradients():
    m = Core(12)
    edges, nodes, k = graph(8, 3)
    pairs, q, _ = rules(8)
    logits, h = m.edge(m.encode(edges), nodes[:, 0], k)
    for out in [logits, h, m.language(windows("state.py", 8)[:, :-1]), m.infer(pairs, q)]:
        grad = torch.autograd.grad(out.square().mean(), m.write.weight, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
