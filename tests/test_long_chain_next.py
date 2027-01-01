import pytest

torch = pytest.importorskip("torch")


def test_exact_unknown_depth_and_invalid():
    from agi_ai.long_chain_next import traverse
    from experiments.long_chain_next.run import make_panel, setup

    embedding = setup(1)
    for case, expected_reason in (("terminal", 1), ("cycle", 3), ("missing", 2)):
        edges, nodes, kind = make_panel(2, 7, case)
        result, hops, reason = traverse(embedding, edges, nodes[:, 0], kind)
        assert (reason == expected_reason).all()
        if case == "terminal":
            assert torch.equal(result, nodes[:, -1])
            assert (hops == 7).all()
        else:
            assert (result == -1).all()


def test_equal_heads_train():
    from agi_ai.long_chain_next import StopHead

    p = torch.rand(4, 128).softmax(1)
    for flag in (True, False):
        head = StopHead(flag)
        head(p, torch.arange(4)).sum().backward()
        assert sum(x.numel() for x in head.parameters()) == 2
        assert all(torch.isfinite(x.grad).all() for x in head.parameters())
