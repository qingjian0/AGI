import pytest

torch = pytest.importorskip("torch")

import random

from experiments.generation_acceptance.run import beam, new_pair, prefix_len


class Decoder(torch.nn.Module):
    def forward(self, ids, mask=None):
        out = torch.full((*ids.shape, 256), -30.)
        out[:,:,ord("a")]=0.
        out[:,:,10]=1.
        out[ids==ord("P"),10]=-30.
        return out


def test_fixed_budget_generation():
    # Once a is emitted the best next-byte is newline. No target is passed.
    result, work = beam(Decoder(), [b"P"], width=1, limit=8)
    assert result[0][0][0] == b"a\n"
    assert work == 2
    assert beam(Decoder(), [b"P"], width=1, limit=1)[0][0][0][0] == b"a"


def test_counterfactual_and_prefix():
    a,b = new_pair("str.capitalize", random.Random(17), set())
    assert sorted(a.call)==sorted(b.call) and a.result!=b.result
    assert prefix_len(b"abc",b"abd")==2
    assert prefix_len(b"a",b"ab")==1
