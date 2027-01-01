import random

import pytest

torch = pytest.importorskip("torch")

from agi_ai.sequence_checkpoint import load_checkpoint, save_checkpoint
from agi_ai.unified_sequence import UnifiedSequence


def test_resume_optimizer_rng_and_exact_update(tmp_path):
    torch.manual_seed(5)
    net = UnifiedSequence(6)
    opt = torch.optim.AdamW(net.parameters(), lr=.01)
    rngs = {"data": random.Random(3)}
    def step():
        ids = torch.tensor([[rngs["data"].randrange(256) for _ in range(7)]])
        opt.zero_grad()
        loss = net(ids).square().mean() * torch.rand(())
        loss.backward()
        opt.step()
        return loss.item()
    step()
    path = tmp_path/"snapshot.pt"
    save_checkpoint(path, net, opt, rngs, 1)
    expected = step()
    final = {k: v.clone() for k, v in net.state_dict().items()}
    assert load_checkpoint(path, net, opt, rngs) == 1
    assert step() == expected
    assert all(torch.equal(v, final[k]) for k, v in net.state_dict().items())
    with pytest.raises(ValueError):
        load_checkpoint(path, net, opt, {})


def test_reject_different_optimizer_without_mutating_weights(tmp_path):
    torch.manual_seed(11)
    net = UnifiedSequence(6)
    opt = torch.optim.AdamW(net.parameters())
    path = tmp_path/"snapshot.pt"
    save_checkpoint(path, net, opt, {}, 0)
    torch.manual_seed(12)
    other = UnifiedSequence(6)
    before = {k: v.clone() for k, v in other.state_dict().items()}
    wrong = torch.optim.SGD(other.parameters(), lr=.1)
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        load_checkpoint(path, other, wrong, {})
    assert all(torch.equal(v, before[k]) for k, v in other.state_dict().items())
    reverse = torch.optim.AdamW(reversed(list(other.parameters())))
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        load_checkpoint(path, other, reverse, {})
    assert all(torch.equal(v, before[k]) for k, v in other.state_dict().items())
