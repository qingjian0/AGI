"""Compressed slot recurrence and raw quadruple protocol regressions."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from experiments.causal_assignment_learning.run import (
    WIDTH,
    SlotMemory,
    pack,
    retrieval_quads,
)


def test_closed_form_slot_state_matches_serial_and_padding():
    model = SlotMemory(True).double().eval()
    x, valid, _ = pack([(b"a = 18\nb = 29\na => ", b""), (b"x=> ", b"")])
    with torch.no_grad():
        _, k, v = model.state(x, valid)
        local = model.conv(torch.nn.functional.pad(model.emb(x).transpose(1, 2), (8, 0))).transpose(1, 2).tanh()
        gate = model.address(local).softmax(-1)*model.hazard(local).sigmoid()*valid[:, :, None]
        content = torch.cat((model.key(local), model.value(local)), -1)
        serial = torch.zeros_like(torch.cat((k,v),-1))
        for i in range(x.shape[1]):
            g = gate[:, i, :, None]
            serial = (1-g)*serial + g*content[:,i,None]
        torch.testing.assert_close(torch.cat((k,v),-1), serial, atol=1e-12, rtol=1e-12)
        x[~valid] = 255
        _, k2, v2 = model.state(x, valid)
    torch.testing.assert_close(k, k2)
    torch.testing.assert_close(v, v2)


def test_prompt_only_quad_namespace_and_free_cap():
    qs = retrieval_quads(91, "overwritten", 3)
    assert all(q.answers[0] == q.answers[2] and q.answers[1] == q.answers[3] for q in qs)
    model = SlotMemory(False)
    assert model.query.out_features == 2*WIDTH
    outputs = model.free(qs[0].prompts, cap=3)
    assert len(outputs) == 4 and all(len(x) <= 3 for x in outputs)
