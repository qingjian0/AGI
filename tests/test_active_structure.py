import random

from agi_ai.active_structure import layouts, sample


def test_layout_disjoint_and_observation_boundary():
    train, held, novel = map(set, (layouts("train"), layouts("held"), layouts("novel")))
    assert train and held and novel
    assert not train & held and not train & novel and not held & novel
    rng=random.Random(9)
    for _ in range(50):
        e=sample(rng,tuple(held))
        alt=e.intervene()
        assert e.prompt()==alt.prompt()
        assert e.answer()!=alt.answer()
        for a in range(4):
            assert (e.observe(a)!=alt.observe(a))==(e.keys[a]==e.goal)
