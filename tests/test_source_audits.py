from experiments.source_audits.run import aggregate, episode
from random import Random


def test_group_weighting():
    groups = [[3] * 7, [4], [4]]
    assert aggregate(groups, False)[0] == 3
    assert aggregate(groups, True)[0] == 4


def test_episode_has_chain():
    nodes, truth, reports = episode(Random(42), 96, "grouped")
    assert len(reports) == 128
    assert all(truth[a] == b for a, b in zip(nodes, nodes[1:]))
    assert truth[nodes[-1]] == nodes[-1]
