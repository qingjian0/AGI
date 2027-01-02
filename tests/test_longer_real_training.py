"""Fresh actual numeric calls, exact pair constraints and code-holdout screen."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("numpy")

from collections import Counter

from agi_ai.sequence_data import SequenceData
from experiments.longer_real_training.run import build_data, independent_code, prior_prompts


def test_training_pairs_and_fresh_held():
    train, held, count = build_data(809)
    prior = prior_prompts()
    assert count == len(prior)
    tr = {r.prompt() for pair in train for r in pair}
    he = {r.prompt() for group in held.values() for r in group}
    assert not tr & he and not (tr | he) & prior
    assert len(tr) == 2*len(train)
    for pairs in [train, *((list(zip(rows[::2], rows[1::2], strict=True))) for rows in held.values())]:
        for a,b in pairs:
            assert Counter(a.prompt()) == Counter(b.prompt())
            assert a.answer() != b.answer()
            assert a.missing_digit() and b.missing_digit()


def test_independent_code_window_shape():
    (x, y, mask), manifest = independent_code(SequenceData(), n=4)
    assert x.shape == y.shape == mask.shape == (4,128)
    assert mask.all() and (x[:,1:] == y[:,:-1]).all()
    assert manifest["module"] == "textwrap"
    assert len(set(manifest["sample_offsets"])) == 4
