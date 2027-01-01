import pytest

torch = pytest.importorskip("torch")

from agi_ai.auto_writer import AutoWriter
from agi_ai.core import graph
from experiments.long_chain.run import exact_check, graph_loss


def test_graph_reference_and_rollout_gradient():
    torch.manual_seed(7)
    edges, nodes, kind = graph(3, 6)
    exact_check(edges, nodes, kind)
    model = AutoWriter(24)
    objective = graph_loss(model, (edges, nodes, kind), rollout=True)
    objective.backward()
    assert torch.isfinite(objective)
    assert model.router[0].weight.grad is not None
