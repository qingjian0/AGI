"""Focused ASC unified bridge contract tests (run with pytest)."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")  # core training is an optional dependency

HERE = Path(__file__).resolve().parent
# In repository tests/ lives adjacent to experiments/; the local development copy is flat.
REPO = HERE.parent if (HERE.parent / "experiments" / "asc_core").exists() else HERE
sys.path.insert(0, str(REPO / "experiments" / "asc_core") if (REPO / "experiments" / "asc_core").exists() else str(HERE))

from core import HARD  # noqa: E402
from compose import reference  # noqa: E402
from unified_bridge import (  # noqa: E402
    MAX_INPUT,
    VerifiedMemory,
    bytes_tensor,
    lexical_accuracy,
    probe,
    solve,
    train_policy,
    verify_candidates,
)


@pytest.fixture(scope="module")
def model():
    return train_policy(0, steps=160)


def test_shared_model_outputs_actions_and_parallel_bytes(model):
    actual = lexical_accuracy(model, [s for s in ("相加", "相减", "相乘", "最大值", "最小值")], list(range(5)))
    assert actual == {"action": 5, "report": 5, "total": 5}


def test_verified_memory_never_learns_ambiguous_probes():
    mem = VerifiedMemory()
    assert not mem.observe("合计", 0, 0, 0)
    assert mem.entries == {}
    assert mem.observe("合计", 7, 3, 10)
    assert mem.entries["合计"] == 0
    assert mem.observe("合计", 7, 3, 4)
    assert mem.entries["合计"] == 1
    assert mem.contradictory == 1
    assert not mem.observe("合计", 7, 3, 9999)
    assert mem.entries["合计"] == 1


def test_candidate_verifier_uses_only_examples_not_hidden_target():
    target = (3, 1)
    examples = [((a, b, c), reference(target, (a, b, c))) for a, b, c in [
        (7, 3, 1), (-2, 5, 3), (4, -1, 2), (0, 3, -2),
    ]]
    seq, n = verify_candidates([(0, 0), target], examples)
    assert seq == target
    assert n == 2


def test_solve_emits_closed_grammar_python_executable_by_real_interpreter(model):
    mem = VerifiedMemory()
    probe(mem, HARD, list(range(5)))
    target = (0, 3, 1)
    examples = [((a, b, c, d), reference(target, (a, b, c, d))) for a, b, c, d in [
        (7, 3, 2, 1), (2, -3, 9, 1), (-5, 4, 2, 8), (0, 3, 1, 9),
    ]]
    chosen, tried, code = solve(model, "合计；上界；前者扣除后者", examples, mem)
    assert chosen == target
    assert tried == 1
    assert code is not None
    checks = "\n".join(f"assert solve{args} == {reference(target, args)}" for args, _ in examples)
    outcome = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code + "\n" + checks],
        capture_output=True, text=True, timeout=5, check=False,
    )
    assert outcome.returncode == 0, outcome.stderr


def test_bad_queries_rejected(model):
    with pytest.raises(ValueError):
        bytes_tensor(["长" * (MAX_INPUT // 3 + 1)])
    with pytest.raises(ValueError):
        solve(model, "合计；下界", [((1, 2), 3)])
    with pytest.raises(ValueError):
        solve(model, "合计；", [])


def test_shift_is_not_cleared_without_fresh_verified_evidence(model):
    mem = VerifiedMemory()
    probe(mem, HARD, list(range(5)))
    shifted = [1, 2, 3, 4, 0]
    target = tuple(shifted)
    example = ((7, 3, 2, 1, -5, 4), reference(target, (7, 3, 2, 1, -5, 4)))
    stale, _, _ = solve(model, "；".join(HARD), [example], mem)
    assert stale is None
    probe(mem, HARD, shifted)
    assert mem.contradictory == 5
    latest, _, _ = solve(model, "；".join(HARD), [example], mem)
    assert latest == target
