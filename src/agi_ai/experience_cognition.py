"""Raw observed transitions in a controlled changing-world experiment.

The simulator owns the table. The model observes only text, not table tensors
or task heads. Whole current worlds are separated by a stable hash split.
"""
import hashlib
from dataclasses import dataclass

N = 4
ACTIONS = "ab"


def split_world(table):
    return "held" if int(hashlib.sha256(bytes(table)).hexdigest()[:8], 16) % 5 == 0 else "train"


def random_table(rng, split):
    while True:
        table = tuple(rng.randrange(N) for _ in range(N * len(ACTIONS)))
        if split_world(table) == split:
            return table


def execute(table, start, steps):
    for action in steps:
        start = table[int(start) * 2 + ACTIONS.index(action)]
    return start


@dataclass(frozen=True)
class Episode:
    old: tuple
    current: tuple
    old_order: tuple
    current_order: tuple
    start: int
    paths: tuple
    goal: int | None
    missing: tuple = ()

    def render(self, table=None):
        current = self.current if table is None else table

        def records(tab, order, missing=()):
            return ";".join(f"{i//2}{ACTIONS[i%2]}>{tab[i]}" for i in order if i not in missing)

        evidence = records(self.old, self.old_order) + "|" + records(current, self.current_order, self.missing)
        if self.goal is None:
            query = f"|{self.start}:{self.paths[0]}="
        else:
            query = f"|{self.start}:{self.paths[0]}/{self.paths[1]}:{self.goal}="
        return (evidence + query).encode("ascii")

    def answer(self, table=None, *, full=False):
        """Return action/path result or '?' when a required observation is absent.

        This conservative policy may abstain even if some path could
        be deduced under other assumptions; no unobserved rule is supplied.
        """
        table = self.current if table is None else table

        def observed(path):
            state = self.start
            for action in path:
                i = state * 2 + ACTIONS.index(action)
                if not full and i in self.missing:
                    return None
                state = table[i]
            return state

        result = [observed(p) for p in self.paths]
        if None in result:
            return ord("?")
        if self.goal is None:
            return ord(str(result[0]))
        choices = [i for i, state in enumerate(result) if state == self.goal]
        return ord(ACTIONS[choices[0]]) if len(choices) == 1 else ord("?")


def sample(rng, split, depth=1, plan=False, incomplete=False):
    table = random_table(rng, split)
    old = random_table(rng, split)
    while old == table:
        old = random_table(rng, split)
    paths = ("".join(rng.choices(ACTIONS, k=depth)),)
    if plan:
        paths = ("a" + paths[0][1:], "b" + paths[0][1:])
    start = rng.randrange(N)
    # Goal sampled independently, with balanced planned target cases.
    goal = execute(table, start, rng.choice(paths)) if plan and rng.random() < .75 else (
        rng.randrange(N) if plan else None)
    missing = tuple(sorted(rng.sample(range(N * 2), 3))) if incomplete else ()
    return Episode(old, table, tuple(rng.sample(range(N * 2), N * 2)),
                   tuple(rng.sample(range(N * 2), N * 2)),
                   start, paths, goal, missing)


def scramble(ep, rng):
    """Change assignment of current outcomes but preserve every byte count.

    Hidden states/actions and old evidence unchanged; target remains from
    original current world. This is intentionally corrupted supervision.
    """
    shuffled = list(ep.current)
    # Shuffle only visible targets; missing indices are absent from text.
    visible = [i for i in ep.current_order if i not in ep.missing]
    values = [shuffled[i] for i in visible]
    rng.shuffle(values)
    for i, value in zip(visible, values, strict=True):
        shuffled[i] = value
    return tuple(shuffled)


def intervention(ep, rng, split="held"):
    """Same prompt byte multiset, change current mapping and correct answer."""
    visible = [i for i in ep.current_order if i not in ep.missing]
    options = [(i,j) for i in visible for j in visible if i < j and ep.current[i] != ep.current[j]]
    rng.shuffle(options)
    for i,j in options:
        t = list(ep.current)
        t[i], t[j] = t[j], t[i]
        t = tuple(t)
        if split_world(t) == split and ep.answer(t) != ep.answer():
            return t
    return None


def batch(rows):
    import torch
    width = max(len(prompt) for prompt, _ in rows)
    x = torch.zeros((len(rows), width), dtype=torch.long)
    mask = torch.zeros_like(x, dtype=torch.bool)
    labels = torch.tensor([a for _,a in rows], dtype=torch.long)
    for i,(p,_) in enumerate(rows):
        x[i,:len(p)] = torch.tensor(list(p))
        mask[i,:len(p)] = True
    return x,mask,labels


def explicit_reference(prompt):
    """Strong same-information baseline, intentionally hand-parsed and executed."""
    old, current, query = prompt.decode("ascii").split("|")
    del old
    transitions = {(row[0], row[1]): row[3] for row in current.split(";") if row}
    parts = query[:-1].split(":")
    start, paths = parts[:2]

    def rollout(path):
        state = start
        for action in path:
            state = transitions.get((state, action))
            if state is None:
                return None
        return state

    states = [rollout(path) for path in paths.split("/")]
    if None in states:
        return ord("?")
    if len(parts) == 2:
        return ord(states[0])
    choices = [i for i, state in enumerate(states) if state == parts[2]]
    return ord(ACTIONS[choices[0]]) if len(choices) == 1 else ord("?")
