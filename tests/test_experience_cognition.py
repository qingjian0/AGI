from collections import Counter
from random import Random

from agi_ai.experience_cognition import execute, intervention, sample, scramble, split_world


def test_semantic_rollout_and_split():
    rng = Random(41)
    for split in ("train", "held"):
        for _ in range(20):
            ep = sample(rng, split, depth=4)
            assert split_world(ep.current) == split_world(ep.old) == split
            assert ep.answer() == ord(str(execute(ep.current, ep.start, ep.paths[0])))
            assert ep.render().endswith(b"=")


def test_same_multiset_intervention_and_scramble():
    rng = Random(46)
    hits = 0
    for _ in range(100):
        ep = sample(rng, "held", depth=2)
        assert Counter(ep.render()) == Counter(ep.render(scramble(ep, rng)))
        alt = intervention(ep, rng)
        if alt is not None:
            hits += 1
            assert split_world(alt) == "held"
            assert ep.answer(alt) != ep.answer()
            assert Counter(ep.render(alt)) == Counter(ep.render())
    assert hits > 10


def test_missing_refusal():
    rng = Random(7)
    rows = [sample(rng, "held", depth=3, incomplete=True) for _ in range(50)]
    assert any(ep.answer() == ord("?") for ep in rows)
    assert any(ep.answer() != ord("?") for ep in rows)
    assert all(ep.answer(full=True) != ord("?") for ep in rows)


def test_explicit_reference_same_information():
    from agi_ai.experience_cognition import explicit_reference

    rng=Random(52)
    for _ in range(200):
        ep=sample(rng,"held",rng.randrange(1,5),rng.random()<.5,rng.random()<.5)
        assert explicit_reference(ep.render())==ep.answer()
