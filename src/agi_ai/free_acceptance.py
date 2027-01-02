"""Evaluation of actual free bytes under matched counterfactuals.

The generator receives only prompts and a fixed generation bound. Expected
answers are used after generation, never to choose lengths or outputs.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import comb, sqrt


@dataclass(frozen=True)
class FreeCase:
    family: str
    pair: str
    prompt: bytes
    answer: bytes


def evaluate(cases, predict, *, max_bytes=24, stop_byte=10):
    """Return auditable rows; reject duplicated inputs or non-counterfactual pairs."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("invalid generation bound")
    if type(stop_byte) is not int or not 0 <= stop_byte <= 255:
        raise ValueError("invalid stop byte")
    cases = list(cases)
    if not cases or any(not isinstance(c, FreeCase)
                        or not isinstance(c.prompt, bytes)
                        or not isinstance(c.answer, bytes)
                        or not isinstance(c.family, str) or not c.family
                        or not isinstance(c.pair, str) or not c.pair for c in cases):
        raise ValueError("invalid or empty case set")
    if len({c.prompt for c in cases}) != len(cases):
        raise ValueError("duplicate prompts")
    groups = defaultdict(list)
    for c in cases:
        if not c.prompt or not c.answer or c.answer[-1] != stop_byte:
            raise ValueError("empty input or missing target terminator")
        if stop_byte in c.answer[:-1]:
            raise ValueError("embedded target terminator")
        groups[c.family, c.pair].append(c)
    if any(len(g) != 2 or g[0].answer == g[1].answer for g in groups.values()):
        raise ValueError("each pair must change answer")
    output = list(predict([c.prompt for c in cases], max_bytes=max_bytes, stop_byte=stop_byte))
    if len(output) != len(cases):
        raise ValueError("prediction count mismatch")
    rows = []
    for c, o in zip(cases, output, strict=True):
        if (not isinstance(o, bytes) or len(o) > max_bytes
                or stop_byte in o[:-1]):
            raise ValueError("invalid free output or generation after stop")
        new = [(i, b) for i, b in enumerate(c.answer) if b not in c.prompt and b != stop_byte]
        rows.append({"family": c.family, "pair": c.pair,
                     "prompt_sha256": sha256(c.prompt).hexdigest(),
                     "answer": c.answer.hex(), "output": o.hex(), "exact": o == c.answer,
                     "max_bytes": max_bytes, "stop_byte": stop_byte,
                     "terminated": bool(o and o[-1] == stop_byte),
                     "noncopy": bool(new), "noncopy_tokens": len(new),
                     "noncopy_aligned": sum(i < len(o) and o[i] == b for i, b in new)})
    return rows


def _validate_rows(rows):
    """Validate recorded evidence, including recomputable outcome fields.

    Exactness and termination are derived from recorded bytes, not accepted
    assertions. The prompt digest does not reveal prompt bytes, so noncopy
    counts cannot be independently reconstructed here; check feasible ranges
    and internal consistency only. Validate the generation protocol when
    recorded; legacy archived rows may lack it.
    """
    if not rows:
        raise ValueError("empty evidence")
    seen = set()
    protocols = set()
    for r in rows:
        try:
            family, pair, prompt = r["family"], r["pair"], r["prompt_sha256"]
            a, o = bytes.fromhex(r["answer"]), bytes.fromhex(r["output"])
            if (not isinstance(family, str) or not family
                    or not isinstance(pair, str) or not pair
                    or len(prompt) != 64 or bytes.fromhex(prompt).hex() != prompt
                    or prompt in seen or not a
                    or a.hex() != r["answer"] or o.hex() != r["output"]):
                raise ValueError("invalid evidence identity or bytes")
            stop = a[-1]
            if ("max_bytes" in r) != ("stop_byte" in r):
                raise ValueError("incomplete generation protocol")
            if "max_bytes" in r:
                bound, recorded_stop = r["max_bytes"], r["stop_byte"]
                if (type(bound) is not int or bound < 1 or len(o) > bound
                        or type(recorded_stop) is not int or recorded_stop != stop):
                    raise ValueError("invalid recorded generation protocol")
                protocols.add((bound, recorded_stop))
            else:
                protocols.add(None)
            if stop in a[:-1] or stop in o[:-1]:
                raise ValueError("embedded stop byte")
            if (type(r["exact"]) is not bool or r["exact"] != (a == o)
                    or type(r["terminated"]) is not bool
                    or r["terminated"] != bool(o and o[-1] == stop)):
                raise ValueError("incorrect derived outcome")
            n, aligned = r["noncopy_tokens"], r["noncopy_aligned"]
            matches = sum(x == y for x, y in zip(a[:-1], o))
            if (type(n) is not int or type(aligned) is not int
                    or not 0 <= n <= len(a)-1 or not 0 <= aligned <= min(n, matches)
                    or type(r["noncopy"]) is not bool or r["noncopy"] != bool(n)
                    or (r["exact"] and aligned != n)):
                raise ValueError("inconsistent noncopy counts")
            seen.add(prompt)
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid recorded evidence") from exc
    if len(protocols) != 1:
        raise ValueError("mixed generation protocols")


def _pairs(rows):
    _validate_rows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"], r["pair"]].append(r)
    if any(len(g) != 2 or g[0]["answer"] == g[1]["answer"] for g in groups.values()):
        raise ValueError("invalid paired evidence")
    return {k: all(r["exact"] for r in g) for k, g in groups.items()}


def wilson(success, total):
    if total == 0:
        return None
    p, z = success / total, 1.959963984540054
    center = (p + z*z/(2*total))/(1+z*z/total)
    radius = z*sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [0. if success == 0 else max(0., center-radius),
            1. if success == total else min(1., center+radius)]


def summarize(rows):
    rows = list(rows)
    pairs = _pairs(rows)
    noncopy = [r for r in rows if r["noncopy"]]
    exact, n = sum(r["exact"] for r in rows), len(rows)
    paired = sum(pairs.values())
    return {"n": n, "exact": exact, "pairs": len(pairs), "strict_pairs": paired,
            "strict_pair_wilson95": wilson(paired, len(pairs)),
            "terminated": sum(r["terminated"] for r in rows),
            "noncopy_n": len(noncopy), "noncopy_exact": sum(r["exact"] for r in noncopy),
            "noncopy_tokens": sum(r["noncopy_tokens"] for r in rows),
            "noncopy_aligned": sum(r["noncopy_aligned"] for r in rows)}


def compare(reference, candidate, *, allow_legacy=False):
    """Compare matched prompts, labels and generation protocols at pair level.

    Legacy rows may be summarized, but comparison requires explicit opt-in
    if both archived runs lack a recorded budget.
    """
    reference, candidate = list(reference), list(candidate)
    def evidence(rows):
        out = {(r["family"], r["pair"], r["prompt_sha256"]):
               (r["answer"], r["noncopy_tokens"]) for r in rows}
        if len(out) != len(rows):
            raise ValueError("duplicate evidence")
        return out
    a, b = _pairs(reference), _pairs(candidate)
    def p(rows):
        return rows[0].get("max_bytes"), rows[0].get("stop_byte")
    if p(reference) != p(candidate) or (p(reference)[0] is None and not allow_legacy):
        raise ValueError("generation protocols differ or are unrecorded")
    if evidence(reference) != evidence(candidate):
        raise ValueError("arms do not evaluate identical prompts and target metadata")
    gains = sum(not a[k] and b[k] for k in a)
    losses = sum(a[k] and not b[k] for k in a)
    discord = gains+losses
    p = (min(1., 2*sum(comb(discord,i) for i in range(min(gains,losses)+1))
             / 2**discord) if discord else 1.)
    return {"pairs": len(a), "gains": gains, "losses": losses,
            "difference": (gains-losses)/len(a), "mcnemar_exact_p": p}
