"""Paired repeated-report stress test, Python standard library only."""

import json
from pathlib import Path
from random import Random

from agi_ai.bounded_chain import ChainMemory


def episode(rng, depth, condition):
    nodes = rng.sample(range(128), depth + 1)
    kind = rng.randrange(2)
    missing = rng.randrange(depth)
    events = []
    for i, node in enumerate(nodes):
        for role in (0, 1):
            if role == kind and condition == "missing" and i == missing:
                continue
            target = nodes[min(i + 1, depth)] if role == kind else nodes[i - 1]
            wrong = (target + rng.randrange(1, 128)) % 128
            cut = rng.randrange(3, 9) if condition == "shift" else 6
            shared = rng.random() < 0.1
            for t in range(9):
                error = {
                    "clean": False,
                    "missing": False,
                    "iid": rng.random() < 0.1,
                    "shared": shared,
                    "revision": t < 6,
                    "shift": t < cut,
                }[condition]
                events.append((t, node + 128 * role, wrong if error else target))
    rng.shuffle(events)
    events.sort(key=lambda x: x[0])
    return events, nodes[0], kind, (nodes[-1], depth)


def main():
    rows = []
    for seed in range(5):
        for depth in (12, 48, 96):
            for condition in ("clean", "missing", "iid", "shared", "revision", "shift"):
                rng = Random(71000 + seed * 1000 + depth)
                counts = {v: [0, 0, 0] for v in (1, 3, 5, 9, "change")}
                for _ in range(60):
                    events, start, kind, truth = episode(rng, depth, condition)
                    for votes, score in counts.items():
                        memory = ChainMemory(9 if votes == "change" else votes)
                        for _, key, value in events:
                            memory.write(key, value)
                        answer = memory.walk(
                            start, kind, detect_change=votes == "change"
                        )
                        score[2 if answer is None else int(answer != truth)] += 1
                rows.append(
                    {
                        "seed": seed,
                        "depth": depth,
                        "condition": condition,
                        "correct_wrong_abstain": counts,
                    }
                )
    Path(__file__).with_name("results.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
