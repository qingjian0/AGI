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


@pytest.mark.parametrize("mutation", ["shape", "missing", "nan", "negative", "step", "amsgrad"])
def test_bad_adam_state_rejected_transactionally(tmp_path, mutation):
    net = UnifiedSequence(6)
    opt = torch.optim.AdamW(net.parameters(), amsgrad=True)
    opt.zero_grad()
    net(torch.tensor([[1, 2, 3]])).square().mean().backward()
    opt.step()
    path = tmp_path/"valid.pt"
    rng = {"a": random.Random(30), "b": random.Random(40)}
    save_checkpoint(path, net, opt, rng, 1)
    snapshot = torch.load(path, weights_only=True)
    state = next(iter(snapshot["optimizer"]["state"].values()))
    if mutation == "shape":
        state["exp_avg"] = torch.zeros(2)
    elif mutation == "missing":
        del state["exp_avg_sq"]
    elif mutation == "nan":
        state["exp_avg_sq"].fill_(float("nan"))
    elif mutation == "negative":
        state["exp_avg_sq"].fill_(-1)
    elif mutation == "step":
        state["step"].fill_(1.5)
    else:
        del state["max_exp_avg_sq"]
    torch.save(snapshot, path)
    opt.zero_grad()
    net(torch.tensor([[4, 5, 6]])).square().mean().backward()
    opt.step()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    old_opt = {p: {k: v.clone() for k, v in state.items()}
               for p, state in opt.state.items()}
    old_rng = torch.get_rng_state().clone()
    old_python_rng = random.getstate()
    old_data = {k: r.getstate() for k, r in rng.items()}
    with pytest.raises(ValueError, match="Adam"):
        load_checkpoint(path, net, opt, rng)
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
    assert all(torch.equal(v, old_opt[p][k]) for p, state in opt.state.items()
               for k, v in state.items())
    assert torch.equal(old_rng, torch.get_rng_state())
    assert old_python_rng == random.getstate()
    assert old_data == {k: r.getstate() for k, r in rng.items()}


def test_alias_rng_and_boolean_cursor_rejected(tmp_path):
    net = UnifiedSequence(6)
    opt = torch.optim.AdamW(net.parameters())
    path = tmp_path/"alias.pt"
    rng = random.Random(80)
    with pytest.raises(ValueError, match="independent"):
        save_checkpoint(path, net, opt, {"a": rng, "b": rng}, 0)
    with pytest.raises(ValueError, match="cursor"):
        save_checkpoint(path, net, opt, {}, True)
    save_checkpoint(path, net, opt, {"a": rng, "b": random.Random(90)}, 0)
    with pytest.raises(ValueError, match="independent"):
        load_checkpoint(path, net, opt, {"a": rng, "b": rng})
