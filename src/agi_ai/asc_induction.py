"""ASC-2: outcome-supervised finite program induction on byte strings."""
from dataclasses import dataclass
from itertools import permutations, product
import re


def punctuation(data):
    return set(re.findall(rb"[^A-Za-z0-9\s]", data))


@dataclass(frozen=True)
class Rule:
    assign: bytes
    end: bytes
    ask: bytes
    reverse: bool
    aliases: bool
    first: bool

    def execute(self, data):
        """Return one ASCII digit or abstain for invalid/unbound/cyclic programs."""
        lines = data.split(self.end)
        tail = lines.pop().strip()
        if not tail.startswith(self.ask):
            return None
        query = tail[len(self.ask):].strip()
        if not query.isalpha():
            return None
        memory = {}
        for line in lines:
            pair = line.split(self.assign)
            if len(pair) != 2:
                return None
            dst, arg = (p.strip() for p in (pair[::-1] if self.reverse else pair))
            if not dst.isalpha():
                return None
            if len(arg) == 1 and arg.isdigit():
                value = arg[0]
            elif arg in memory:
                value = arg if self.aliases else memory[arg]
            else:
                return None
            if not self.first or dst not in memory:
                memory[dst] = value
        seen = set()
        while isinstance(query, bytes):
            if query in seen:
                return None
            seen.add(query)
            query = memory.get(query)
        return query


def fit(examples):
    """Retain every consistent hypothesis. No answer at inference."""
    examples = list(examples)
    if not examples:
        raise ValueError("empty training set")
    alphabet = sorted(set().union(*(punctuation(x) for x, _ in examples)))
    if len(alphabet) != 3:
        raise ValueError("expected three distinct punctuation marks in training")
    return [rule for marks in permutations(alphabet)
            for flags in product((False, True), repeat=3)
            for rule in (Rule(*marks, *flags),)
            if all(rule.execute(x) == y for x, y in examples)]


def predict(data, rules, *, remap=True, reassign=False):
    """Conservative unanimity over valid punctuation bijections and all rules."""
    marks = punctuation(data)
    if not rules or len(marks) != 3:
        return None
    known = {rules[0].assign, rules[0].end, rules[0].ask}
    if not remap and marks != known:
        return None
    if reassign:
        if not remap:
            raise ValueError("reassignment requires remapping")
        shared = set()
    else:
        shared = known & marks
    answers = set()
    for perm in permutations(sorted(known - shared)):
        mapping = dict(zip(sorted(marks - shared), perm))
        translated = data.translate(bytes.maketrans(b"".join(mapping), b"".join(perm)))
        outputs = [rule.execute(translated) for rule in rules]
        if any(v is not None for v in outputs):
            answers.update(outputs)
    return answers.pop() if len(answers) == 1 else None
