"""CPU pilot. Only (raw bytes, final answer) cross the training boundary."""
from pathlib import Path
from random import Random
import json

from agi_ai.asc_induction import fit, predict
from agi_ai.asc_bytes import predict as prior

ROOT = Path(__file__).parent


def render(records, query, rng, reverse=False, marks=b"=;?"):
    op, end, ask = [bytes([x]) for x in marks]
    chunks = []
    for dst, arg in records:
        left, right = (arg, dst) if reverse else (dst, arg)
        gap = b" " * rng.randrange(3)
        chunks.append(left + gap + op + gap + right + end)
    return b"".join(chunks) + ask + query


def examples(seed, reverse, overwrite):
    rng = Random(seed)
    for i in range(64):
        a, b, c = rng.sample([bytes([n]) for n in range(97, 105)], 3)
        x, y = rng.sample(range(48, 58), 2)
        records = [(a, bytes([x])), (c, b"0"), (b, a)]
        if overwrite:
            records.append((a, bytes([y])))
        # A separate overwrite reveals first-vs-last even without source changes.
        records.append((c, b"9"))
        yield render(records, b if i % 2 else c, rng, reverse), x if i % 2 else 57


def panel(seed, reverse, marks, *, chain=False):
    rng = Random(seed)
    for _ in range(64):
        names = [b"aa" + bytes([97 + i // 64, 97 + (i // 8) % 8, 97 + i % 8])
                 for i in rng.sample(range(512), 97 if chain else 8)]
        if chain:
            x, y = rng.sample(range(48, 58), 2)
            records = [(names[0], bytes([x]))]
            for a, b in zip(names, names[1:]):
                records.extend([(b, a), (a, bytes([y]))])
            query, truth = names[-1], x
        else:
            memory, records = {}, []
            for dst in names + rng.choices(names, k=64):
                if len(memory) == len(names) and rng.random() < .65:
                    arg = rng.choice(names)
                    memory[dst] = memory[arg]
                else:
                    memory[dst] = rng.randrange(48, 58)
                    arg = bytes([memory[dst]])
                records.append((dst, arg))
            query = rng.choice(names)
            truth = memory[query]
        yield render(records, query, rng, reverse, marks), truth


def score(data, model):
    counts = dict(correct=0, wrong=0, reject=0)
    for x, y in data:
        answer = model(x)
        counts["reject" if answer is None else "correct" if answer == y else "wrong"] += 1
    return counts


def main():
    rows = []
    for old in json.loads((ROOT.parent / "asc_bytes/results.json").read_text()):
        seed = old["seed"]
        for reverse in (False, True):
            rules = fit(examples(seed, reverse, True))
            weak = fit(examples(seed, reverse, False))
            row = dict(seed=seed, reverse=reverse, ambiguous=len(weak),
                       learned=[dict(marks=(r.assign+r.end+r.ask).decode(),
                                     reverse=r.reverse, aliases=r.aliases, first=r.first)
                                for r in rules])
            for name, marks in (("original", b"=;?"), ("separator", b"=|?"),
                                ("all_new", b":!~"), ("swapped", b";=?")):
                data = list(panel(1000+seed, reverse, marks))
                row[name] = dict(asc2=score(data, lambda x: predict(x, rules, reassign=True)),
                                 pinned=score(data, lambda x: predict(x, rules)),
                                 fixed=score(data, lambda x: predict(x, rules, remap=False)),
                                 asc1=score(data, lambda x: prior(x, old["reader"],
                                                                 old["opcode_logits"])))
            deep = list(panel(2000+seed, reverse, b"=;?", chain=True))
            row["depth96"] = score(deep, lambda x: predict(x, rules, reassign=True))
            row["ambiguous_depth96"] = score(deep, lambda x: predict(x, weak, reassign=True))
            rows.append(row)
    (ROOT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
