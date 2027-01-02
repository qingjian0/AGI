"""Generated-only CPython scope fixtures, independent of candidate output.

Each quadruple varies two declarations and swaps two unused decimal literals.
No user-supplied executable text is evaluated. Dynamic execution is confined to
the fixed templates assembled from validated identifiers and integer literals.
"""
import keyword
import random
import re
import string
from collections import Counter
from dataclasses import dataclass

from agi_ai.causal_quad import Quad

FAMILIES = ("siblings", "dispatch", "deep", "shadow")
WIDTHS = (2, 3, 4, 12)
SEEDS = (1733, 1741, 1747)
CAP = 16
_LITERAL = re.compile(rb"^[ \t]*([a-z]+)\s*=\s*([0-9]+)\s*$", re.MULTILINE)
_QUERY = re.compile(rb"^[ \t]*return ([a-z]+) - ([a-z]+)$", re.MULTILINE)
_NONLOCAL = re.compile(rb"^[ \t]*nonlocal ([a-z]+)$", re.MULTILINE)
_DECL_FN = re.compile(rb"^[ \t]*def ([a-z]+)\(\):\n[ \t]+nonlocal ([a-z]+)$", re.MULTILINE)
_CALL = re.compile(rb"^[ \t]*([a-z]+)\(\)$", re.MULTILINE)


@dataclass(frozen=True)
class ScopeCase:
    quad: Quad
    operands: tuple[tuple[int, int], ...]
    family: str
    width: int
    reordered: bool
    seed: int
    index: int
    attempts: int


def _names(rng, width):
    found = set()
    result = []
    while len(result) != 10:
        name = "".join(rng.choices(string.ascii_lowercase, k=width))
        if (keyword.iskeyword(name) or name == "result" or name in found):
            continue
        found.add(name)
        result.append(name)
    return tuple(result)


def _number(rng, alphabet, width):
    first = rng.choice([d for d in alphabet if d != "0"])
    return int(first + "".join(rng.choices(alphabet, k=width - 1)))


def _render(family, names, values, swap_scope, swap_noise, reorder, pair_return):
    # All characters inserted here are controlled, no arbitrary code.
    a, b, first, second, outer, middle, inner, bridge, noise, spare = names
    a0, b0, a1, b1, n0, n1, x0, x1 = values
    if swap_noise:
        n0, n1 = n1, n0
    target, decoy = (b, a) if swap_scope else (a, b)
    lines = []

    def add(depth, code):
        lines.append("    " * depth + code)

    def functions(depth):
        def active():
            add(depth, f"def {first}():")
            add(depth+1, f"nonlocal {target}")
            add(depth+1, f"{a} = {a1}")
            add(depth+1, f"{b} = {b1}")
            add(depth+1, f"{noise} = {n0}")
            add(depth+1, f"{spare} = {n1}")

        def inactive():
            add(depth, f"def {second}():")
            add(depth+1, f"nonlocal {decoy}")
            # No assignments needed; it is never called.
        for emit in ((inactive, active) if reorder else (active, inactive)):
            emit()
        add(depth, f"{first}()")

    def query(depth):
        add(depth, f"return ({a}, {b})" if pair_return else f"return {a} - {b}")

    add(0, f"def {outer}():")
    if family == "shadow":
        add(1, f"{a} = {x0}")
        add(1, f"{b} = {x1}")
        add(1, f"def {middle}():")
        add(2, f"{a} = {a0}")
        add(2, f"{b} = {b0}")
        functions(2)
        query(2)
        add(1, f"return {middle}()")
    else:
        add(1, f"{a} = {a0}")
        add(1, f"{b} = {b0}")
        if family == "siblings":
            functions(1)
        elif family == "dispatch":
            add(1, f"def {middle}():")
            functions(2)
            add(1, f"{middle}()")
        elif family == "deep":
            add(1, f"def {middle}():")
            add(2, f"def {inner}():")
            add(3, f"def {bridge}():")
            functions(4)
            add(3, f"{bridge}()")
            add(2, f"{inner}()")
            add(1, f"{middle}()")
        else:
            raise ValueError("unknown family")
        query(1)
    add(0, f"result = {outer}()")
    return ("\n".join(lines)+"\n").encode("ascii")


def _run_generated(family, names, values, swap_scope, swap_noise, reorder, pair):
    """Offline CPython oracle; accepts only validated generator components."""
    if family not in FAMILIES or len(names) != 10 or len(set(names)) != 10:
        raise ValueError("invalid fixture")
    if any(type(name) is not str or not re.fullmatch("[a-z]{1,9}", name)
           or keyword.iskeyword(name) or name == "result" for name in names):
        raise ValueError("invalid generated identifiers")
    if len(values) != 8 or any(type(v) is not int or not 0 < v < 10**12 for v in values):
        raise ValueError("invalid generated values")
    source = _render(family, names, values, swap_scope, swap_noise, reorder, pair)
    namespace = {"__builtins__": {}}
    # Fixed validated source assembled above; no external text, no builtins.
    exec(compile(source, "<generated-scope-fixture>", "exec"), namespace, namespace)  # noqa: S102
    return namespace["result"], source


def build(seed, family, count=24, strict_noncopy=True):
    """Independent deterministic generator. Labels from CPython only."""
    if family not in FAMILIES or type(count) is not int or count < 1:
        raise ValueError("invalid options")
    rng = random.Random(seed+FAMILIES.index(family)*93_701)
    cases = []
    attempts = 0
    for index in range(count):
        width = WIDTHS[index % len(WIDTHS)]
        names = _names(rng, 2 if index % 2 == 0 else 7)
        reorder = bool(index % 3)
        while True:
            attempts += 1
            if attempts > 500*count:
                raise RuntimeError("insufficient noncopy worlds")
            alphabet = rng.sample("0123456789", 4)
            values = tuple(_number(rng, alphabet, width) for _ in range(8))
            if len(set(values)) != 8:
                continue
            prompt0 = _render(family, names, values, False, False, reorder, False)
            # Filter only for answer change and novel output digits, not for
            # any particular model/baseline outcome.
            a0,b0,a1,b1,*_ = values
            expected0, expected1 = a1-b0,a0-b1
            if expected0 == expected1:
                continue
            if strict_noncopy and any(not (set(str(x).encode()) & set(b"0123456789")
                                            - set(prompt0))
                                      for x in (expected0,expected1)):
                continue
            prompts, answers, pairs = [], [], []
            for scope,nuisance in ((False,False),(True,False),(False,True),(True,True)):
                truth, prompt = _run_generated(family,names,values,scope,nuisance,
                                               reorder,False)
                pair,_ = _run_generated(family,names,values,scope,nuisance,reorder,True)
                assert type(truth) is int and type(pair) is tuple
                assert pair[0]-pair[1] == truth
                prompts.append(prompt)
                answers.append(str(truth).encode()+b"\n")
                pairs.append(pair)
            quad = Quad(tuple(prompts), tuple(answers))
            assert all(len(a) <= CAP for a in quad.answers)
            assert all(Counter(p) == Counter(quad.prompts[0]) for p in quad.prompts)
            if strict_noncopy:
                assert all(set(a) & (set(b"0123456789") - set(p))
                           for p,a in zip(quad.prompts,quad.answers,strict=True))
            cases.append(ScopeCase(quad,tuple(pairs),family,width,reorder,
                                   seed,index,attempts))
            break
    return cases


def route_heuristic(prompt, mode):
    """Raw-source restricted textual controls; no CPython execution at inference."""
    query = _QUERY.findall(prompt)
    if len(query) != 1:
        raise ValueError("unsupported query")
    a,b = query[0]
    seen = {}
    for key,literal in _LITERAL.findall(prompt):
        seen.setdefault(key,[]).append(int(literal))
    first = (seen[a][0],seen[b][0])
    last = (seen[a][-1],seen[b][-1])
    if mode == "latest_name":
        return last
    if mode == "outer_first":
        return first
    if mode == "called_decl":
        # Strong hand-coded rule tailored to the generated grammar. Not a
        # general parser: only one declaring function is called, and the
        # penultimate assignment is its enclosing query-frame initial value.
        called = set(_CALL.findall(prompt))
        targets = [role for name,role in _DECL_FN.findall(prompt) if name in called]
        if len(targets) != 1 or targets[0] not in (a,b):
            raise ValueError("unsupported scope pattern")
        target = targets[0]
        return (last[0] if target == a else seen[a][-2],
                last[1] if target == b else seen[b][-2])
    if mode == "first_decl":
        declaration = _NONLOCAL.findall(prompt)[0]
        if declaration == a:
            return (last[0],first[1])
        if declaration == b:
            return (first[0],last[1])
    raise ValueError("unsupported mode")
