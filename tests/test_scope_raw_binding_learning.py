import pytest

torch = pytest.importorskip("torch")

from experiments.scope_acceptance.fixtures import build
from experiments.scope_raw_binding_learning.run import (
    SourceRouter,
    arithmetic_prompt,
    encode,
    offline_spans,
    predicted_pair,
)


def test_matched_models_and_padding_mask():
    a,b = SourceRouter(False),SourceRouter(True)
    assert sum(v.numel() for v in a.parameters()) == sum(v.numel() for v in b.parameters())
    x,mask = encode([b"ab=5",b"a longer raw source"])
    for model in (a,b):
        logits = model(x,mask)
        assert logits.shape == (2,4,x.shape[1])
        assert torch.all(logits[0,:,4:] < -1e8)
        single, single_mask=encode([b"ab=5"])
        torch.testing.assert_close(model(single,single_mask)[0],logits[0,:,:4],atol=2e-6,rtol=1e-5)


def test_scope_label_is_offline_only_and_decodes_predicted_spans():
    cases=build(71007,"siblings",count=1)
    c=cases[0]
    for p, pair in zip(c.quad.prompts,c.operands,strict=True):
        labels=offline_spans(p,pair)
        expected=tuple(str(v).encode() for v in pair)
        assert predicted_pair(p,list(labels))==expected
        assert arithmetic_prompt(expected)==b"a="+expected[0]+b"\nb="+expected[1]+b"\na-b => "
        assert predicted_pair(p,[0,0,1,1]) is None
    assert arithmetic_prompt(None)==b''
