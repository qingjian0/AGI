from collections import Counter

import pytest

from agi_ai.independent_semantics import evaluate_binary, evaluate_semantics, make_pairs


def test_pairs_are_real_distinct_outcomes_and_byte_multiset_matches():
    rows = make_pairs(seed=17, pairs=6)
    all_prompts = set()
    for cases in rows.values():
        for a, b in cases:
            assert Counter(a.prompt) == Counter(b.prompt)
            assert a.answer != b.answer
            assert a.prompt != b.prompt
            all_prompts.update((a.prompt,b.prompt))
    assert len(all_prompts) == 36
    calibration = make_pairs(seed=18, pairs=6, forbidden=all_prompts)
    assert all(a.prompt not in all_prompts and b.prompt not in all_prompts
               for cases in calibration.values() for a,b in cases)


def test_uniform_model_gives_eight_bits_per_answer_byte():
    torch = pytest.importorskip("torch")

    class Null(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(256))

        def forward(self, ids, mask=None):
            assert ids.shape == mask.shape
            return self.bias.expand(*ids.shape,256)

    result = evaluate_semantics(Null(), pairs=2, batch=3)
    for row in result.values():
        assert row["answer_bpb"] == pytest.approx(8, abs=1e-5)
        assert row["paired_rank"] == 0
        assert row["greedy_exact"] == 0
        assert row["majority_pair_exact"] == 0


def test_binary_format_control_is_balanced():
    torch = pytest.importorskip("torch")

    class AlwaysZero(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(256))
            with torch.no_grad():
                self.bias[48] = 1

        def forward(self, ids, mask=None):
            return self.bias.expand(*ids.shape, 256)

    result = evaluate_binary(AlwaysZero(), pairs=3, batch=2)
    for row in result.values():
        assert row["greedy_exact"] == 3
        assert row["rank"] == 3
        assert row["paired_greedy_exact"] == row["paired_rank"] == 0
