import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('numpy')

from experiments.adaptive_cognition_training.run import TRAIN, encode, new_model
from experiments.copy_sequence_risk.run import (
    build_panel,
    candidate_rows,
    contrast_loss,
    sequence_scores,
)


def test_risk_penalizes_only_wrong_trajectories():
    good = torch.zeros(2, requires_grad=True)
    bad = torch.ones(2, requires_grad=True)
    loss = contrast_loss(good, bad, torch.tensor([True, False]))
    loss.backward()
    assert good.grad[0] < 0 < bad.grad[0]
    assert good.grad[1] == bad.grad[1] == 0
    assert contrast_loss(good, bad, torch.tensor([False, False])) == 0


def test_matching_prompt_and_dynamic_answer_length():
    panels, _ = build_panel({next(iter(TRAIN)): None}, 5, 1, set(), False)
    rows = next(iter(panels.values()))
    changed = candidate_rows(rows, [b'x\n', b'abcd\n'])
    assert [r[0].call for r in rows] == [r[0].call for r in changed]
    assert [r[1] for r in rows] == [r[1] for r in changed]
    batch = encode(changed)
    assert batch[-1].sum(1).tolist() == [2, 5]
    model = new_model('copy31')
    assert torch.isfinite(sequence_scores(model, batch)).all()


def test_beam_stops_on_emitted_newline_without_answer_length():
    from experiments.copy_sequence_risk.beam_diagnostic import beams

    class Toy(torch.nn.Module):
        def forward(self, ids):
            logits = torch.full((*ids.shape, 256), -10.)
            logits[..., ord('x')] = torch.where(ids == ord('x'), -8., 8.)
            logits[..., 10] = torch.where(ids == ord('x'), 8., -8.)
            return logits

    result = beams(Toy(), b'?', width=2, limit=5)
    assert result[0][0] == b'x\n'
