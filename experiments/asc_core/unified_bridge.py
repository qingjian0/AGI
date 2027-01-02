"""ASC-Core shared byte/operation model + verified program search and episodic adaptation.

Research prototype, not an AGI or open-ended language model. Run from asc_core:
    OPENBLAS_NUM_THREADS=1 python unified_bridge.py --output bridge-results.json
Only closed-grammar arithmetic programs are proposed; feedback is supplied as I/O examples.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from copy import deepcopy
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core import HARD, OPS, REPORT, TEST, WORDS
from compose import reference, source

PAD = 256
MAX_INPUT = 72
MAX_REPORT = max(len(s.encode("utf-8")) for s in REPORT)


def bytes_tensor(texts: list[str]) -> torch.Tensor:
    rows = torch.full((len(texts), MAX_INPUT), PAD, dtype=torch.long)
    for i, text in enumerate(texts):
        data = text.encode("utf-8")
        if len(data) > MAX_INPUT:
            raise ValueError("input exceeds byte budget; truncation is disallowed")
        rows[i, : len(data)] = torch.tensor(list(data), dtype=torch.long)
    return rows


def report_targets(ids: list[int]) -> torch.Tensor:
    rows = torch.full((len(ids), MAX_REPORT), PAD, dtype=torch.long)
    for i, op in enumerate(ids):
        data = REPORT[op].encode("utf-8")
        rows[i, : len(data)] = torch.tensor(list(data), dtype=torch.long)
    return rows


class SharedBytePolicy(nn.Module):
    """One learned byte representation feeds both operation and parallel-byte heads."""

    def __init__(self, width: int = 48):
        super().__init__()
        self.embedding = nn.Embedding(257, 32, padding_idx=PAD)
        self.conv = nn.Conv1d(32, width, 3, padding=1)
        self.shared = nn.Sequential(nn.Linear(width, width), nn.Tanh())
        self.action = nn.Linear(width, len(OPS))
        self.position = nn.Embedding(MAX_REPORT, width)
        self.byte_head = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 257))

    def forward(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if encoded.ndim != 2 or encoded.shape[1] != MAX_INPUT:
            raise ValueError("expected byte batch with fixed input width")
        h = self.conv(self.embedding(encoded).transpose(1, 2)).relu()
        h = h.masked_fill((encoded == PAD).unsqueeze(1), -1e5)
        pooled = h.max(-1).values
        state = self.shared(pooled)
        pos = self.position(torch.arange(MAX_REPORT, device=encoded.device))
        return self.action(state), self.byte_head(state[:, None, :] + pos[None, :, :])


def train_policy(seed: int = 0, steps: int = 240) -> SharedBytePolicy:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = SharedBytePolicy()
    model.train()
    texts, ids = [], []
    for op, line in enumerate(WORDS):
        for word in line.split():
            for phrase in (word, "请" + word, word + "两个数"):
                texts.append(phrase)
                ids.append(op)
    x = bytes_tensor(texts)
    y = torch.tensor(ids)
    r = report_targets(ids)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.001)
    for _ in range(steps):
        op, report = model(x)
        loss = F.cross_entropy(op, y) + 0.3 * F.cross_entropy(
            report.reshape(-1, 257), r.reshape(-1), ignore_index=PAD
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


@dataclass
class VerifiedMemory:
    """Exact observations, never pseudo-labels inferred from unverified multi-step programs."""

    entries: dict[str, int] = field(default_factory=dict)
    contradictory: int = 0

    def observe(self, clause: str, a: int, b: int, result: int) -> bool:
        matches = [i for i in range(len(OPS)) if reference((i,), (a, b)) == result]
        if len(matches) != 1:
            return False  # ambiguous feedback must not enter memory
        if clause in self.entries and self.entries[clause] != matches[0]:
            self.contradictory += 1
        self.entries[clause] = matches[0]  # newest certified observation wins
        return True


@torch.no_grad()
def propose(
    model: SharedBytePolicy,
    clauses: list[str],
    memory: VerifiedMemory | None = None,
    width: int = 32,
    prior: bool = True,
    score_cache: dict[str, list[float]] | None = None,
) -> list[tuple[int, ...]]:
    if width < 1:
        raise ValueError("width must be positive")
    if score_cache is not None and all(t in score_cache for t in clauses):
        scores = [score_cache[t] for t in clauses]
    else:
        logits, _ = model(bytes_tensor(clauses))
        scores = F.log_softmax(logits, dim=-1).tolist()
    beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    for text, row in zip(clauses, scores):
        if memory is not None and text in memory.entries:
            options = [(memory.entries[text], 0.0)]
        elif prior:
            options = list(enumerate(row))
        else:
            options = [(i, 0.0) for i in range(len(OPS))]
        beam = sorted(
            ((score + value, prefix + (op,)) for score, prefix in beam for op, value in options),
            key=lambda t: (-t[0], t[1]),
        )[:width]
    return [seq for _, seq in beam]


def verify_candidates(
    candidates: list[tuple[int, ...]],
    examples: list[tuple[tuple[int, ...], int]],
) -> tuple[tuple[int, ...] | None, int]:
    """Verification only uses disclosed I/O examples, not target operation labels."""
    for n, seq in enumerate(candidates, start=1):
        if all(reference(seq, values) == expected for values, expected in examples):
            return seq, n
    return None, len(candidates)


def solve(
    model: SharedBytePolicy,
    prompt: str,
    examples: list[tuple[tuple[int, ...], int]],
    memory: VerifiedMemory | None = None,
    width: int = 32,
    prior: bool = True,
    score_cache: dict[str, list[float]] | None = None,
) -> tuple[tuple[int, ...] | None, int, str | None]:
    clauses = prompt.split("；")
    if not clauses or any(not c for c in clauses):
        raise ValueError("expected nonempty clauses separated by ；")
    if any(len(args) != len(clauses) + 1 for args, _ in examples):
        raise ValueError("I/O example arity differs from prompt length")
    chosen, tried = verify_candidates(
        propose(model, clauses, memory, width, prior, score_cache), examples
    )
    return chosen, tried, source(chosen) if chosen is not None else None


def generate_case(rng: random.Random, names: list[str], mapping: list[int], length: int):
    words = [rng.randrange(len(OPS)) for _ in range(length)]
    clauses = [names[w] for w in words]
    target = tuple(mapping[w] for w in words)
    training: set[tuple[int, ...]] = set()
    while len(training) < 8:
        training.add(tuple(rng.randint(-7, 7) for _ in range(length + 1)))
    held: set[tuple[int, ...]] = set()
    while len(held) < 32:
        point = tuple(rng.choice((-1, 1)) * rng.randint(16, 40)
                      for _ in range(length + 1))
        if point not in training:
            held.add(point)
    return clauses, target, [(pt, reference(target, pt)) for pt in sorted(training)], [
        (pt, reference(target, pt)) for pt in sorted(held)
    ]


def measure(
    model: SharedBytePolicy,
    seed: int,
    names: list[str],
    mapping: list[int],
    memory: VerifiedMemory | None,
    lengths: tuple[int, ...] = (3, 5, 8),
    cases: int = 40,
    prior: bool = True,
):
    rng = random.Random(seed)
    hits = Counter()
    with torch.no_grad():
        logits, _ = model(bytes_tensor(names))
        probs = F.log_softmax(logits, dim=-1).tolist()
        score_cache = dict(zip(names, probs))
    for length in lengths:
        for _ in range(cases):
            clauses, target, examples, held = generate_case(rng, names, mapping, length)
            choice, cost, _ = solve(
                model, "；".join(clauses), examples, memory, prior=prior,
                score_cache=score_cache
            )
            hits["cases"] += 1
            hits["exact"] += int(choice == target)
            hits["heldout"] += int(choice is not None and all(
                reference(choice, x) == y for x, y in held
            ))
            hits["candidates"] += cost
    return dict(hits)


def probe(memory: VerifiedMemory, names: list[str], mapping: list[int]):
    # All five outcomes for (7, 3) are distinct: 10, 4, 21, 7, 3.
    for i, name in enumerate(names):
        assert memory.observe(name, 7, 3, reference((mapping[i],), (7, 3)))



def lexical_accuracy(model: SharedBytePolicy, names: list[str], mapping: list[int]) -> dict:
    with torch.no_grad():
        logits, report = model(bytes_tensor(names))
    top = logits.argmax(-1).tolist()
    outputs = report.argmax(-1).tolist()
    ok = sum(int(op == mapping[i]) for i, op in enumerate(top))
    report_ok = sum(int(bytes(v for v in row if v != PAD) ==
                        REPORT[mapping[i]].encode("utf-8"))
                    for i, row in enumerate(outputs))
    return {"action": ok, "report": report_ok, "total": len(names)}


def finetune_verified(
    model: SharedBytePolicy,
    memory: VerifiedMemory,
    replay: bool,
    steps: int = 90,
) -> SharedBytePolicy:
    """Update original shared parameters using ONLY unambiguous observed outcomes.

    Replay always uses old training aliases; no held-out variants are seen.
    """
    adapted = deepcopy(model)
    adapted.train()
    texts = list(memory.entries) * 4
    ids = list(memory.entries.values()) * 4
    if replay:
        for op, line in enumerate(WORDS):
            for word in line.split():
                texts.append(word)
                ids.append(op)
    x = bytes_tensor(texts)
    y = torch.tensor(ids)
    r = report_targets(ids)
    opt = torch.optim.AdamW(adapted.parameters(), lr=0.003, weight_decay=0.001)
    for _ in range(steps):
        op, out = adapted(x)
        loss = F.cross_entropy(op, y) + 0.3 * F.cross_entropy(
            out.reshape(-1, 257), r.reshape(-1), ignore_index=PAD
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    adapted.eval()
    return adapted


def benchmark(seed: int = 0, cases: int = 40, steps: int = 240) -> dict:
    model = train_policy(seed, steps)
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().contiguous().numpy().tobytes())
    model_sha256 = digest.hexdigest()
    known = [s.split()[0] for s in WORDS]
    identity = list(range(len(OPS)))
    shifted = identity[1:] + identity[:1]
    # Tests use separate I/O points, not the point (7,3) used for memory support.
    memory = VerifiedMemory()
    _, report_bytes = model(bytes_tensor(known))
    predictions = report_bytes.argmax(-1).tolist()
    correct_reports = 0
    for i, row in enumerate(predictions):
        data = bytes(v for v in row if v != PAD)
        correct_reports += int(data == REPORT[i].encode("utf-8"))
    before = measure(model, seed + 200, HARD, identity, None, cases=cases)
    probe(memory, HARD, identity)
    supported = measure(model, seed + 200, HARD, identity, memory, cases=cases)
    stale = measure(model, seed + 300, HARD, shifted, memory, cases=cases)
    probe(memory, HARD, shifted)
    relearned = measure(model, seed + 300, HARD, shifted, memory, cases=cases)
    # Shared-weight continual learning, evaluated on PHRASES never used for training.
    held_variants = ["请" + w for w in HARD]
    held_suffix = [w + "两个数" for w in HARD]
    memory_shift = VerifiedMemory()
    probe(memory_shift, HARD, shifted)
    naive = finetune_verified(model, memory_shift, replay=False)
    replay = finetune_verified(model, memory_shift, replay=True)
    variants_before = lexical_accuracy(model, held_variants + held_suffix, shifted * 2)
    variants_naive = lexical_accuracy(naive, held_variants + held_suffix, shifted * 2)
    variants_replay = lexical_accuracy(replay, held_variants + held_suffix, shifted * 2)
    known_before = lexical_accuracy(model, [w for line in WORDS for w in line.split()],
                                    [i for i in range(5) for _ in range(3)])
    known_naive = lexical_accuracy(naive, [w for line in WORDS for w in line.split()],
                                   [i for i in range(5) for _ in range(3)])
    known_replay = lexical_accuracy(replay, [w for line in WORDS for w in line.split()],
                                    [i for i in range(5) for _ in range(3)])
    return {
        "seed": seed,
        "trained_state_sha256": model_sha256,
        "steps": steps,
        "cases_per_length": cases,
        "report_exact_on_train_aliases": correct_reports,
        "report_total": len(known),
        "new_aliases": measure(model, seed + 100, TEST, identity, None, cases=cases),
        "hard_cold": before,
        "hard_supported": supported,
        "hard_shift_stale": stale,
        "hard_shift_relearned": relearned,
        "hard_shift_relearned_uniform": measure(
            model, seed + 300, HARD, shifted, memory, cases=cases, prior=False
        ),
        "memory_overwrites": memory.contradictory,
        "continual": {
            "unseen_variants_before": variants_before,
            "unseen_variants_naive": variants_naive,
            "unseen_variants_replay": variants_replay,
            "old_aliases_before": known_before,
            "old_aliases_naive": known_naive,
            "old_aliases_replay": known_replay,
            "unseen_composition_before": measure(model, seed + 400, held_variants, shifted,
                                                 None, cases=cases),
            "unseen_composition_replay": measure(replay, seed + 400, held_variants, shifted,
                                                 None, cases=cases),
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("bridge-results.json"))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--cases", type=int, default=40)
    p.add_argument("--steps", type=int, default=240)
    args = p.parse_args()
    runs = [benchmark(s, args.cases, args.steps) for s in range(args.seeds)]
    report = {
        "description": "ASC neural byte/operation + verified program search + exact evidence memory",
        "validation": "8 I/O examples in [-7,7] for selection; 32 distinct I/O examples with absolute values in [16,40] held out",
        "environment": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "platform": platform.platform(), "device": "cpu", "torch_threads": 1
        },
        "limitations": ["closed five-operation grammar", "supervised synthetic aliases", "exact support memory", "template-length byte generation"],
        "runs": runs,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
