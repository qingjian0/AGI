"""Four-way intervention evaluation: relevant vs nuisance swaps.

A quadruple comprises original, causal-only, nuisance-only and both
interventions. Input/target construction must come from a verified task,
not inferred from the candidate's output. This is an evaluator, not a parser.
"""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Quad:
    prompts: tuple[bytes, bytes, bytes, bytes]
    answers: tuple[bytes, bytes, bytes, bytes]

    def __post_init__(self):
        if (type(self.prompts) is not tuple or type(self.answers) is not tuple
                or len(self.prompts) != 4 or len(self.answers) != 4
                or any(type(v) is not bytes or not v for v in (*self.prompts, *self.answers))
                or len(set(self.prompts)) != 4):
            raise ValueError("invalid quadruple")
        if any(Counter(x) != Counter(self.prompts[0]) for x in self.prompts):
            raise ValueError("prompt byte multiset mismatch")
        a,b,c,d = self.answers
        if a == b or a != c or b != d:
            raise ValueError("incorrect causal/nuisance target structure")


def score(quad, outputs, *, max_bytes=16, stop=10):
    """Strict correctness across both causal and nuisance changes."""
    outputs = tuple(outputs)
    if (type(max_bytes) is not int or max_bytes < 1 or type(stop) is not int
            or not 0 <= stop <=255 or len(outputs) != 4
            or any(type(o) is not bytes or len(o)>max_bytes or stop in o[:-1] for o in outputs)
            or any(len(a)>max_bytes or a[-1]!=stop or stop in a[:-1] for a in quad.answers)):
        raise ValueError("invalid generation evidence")
    correct = tuple(a == b for a,b in zip(quad.answers,outputs,strict=True))
    a,b,c,d = outputs
    return {"exact":sum(correct), "strict":all(correct),
            "causal_pair_correct": int(correct[0] and correct[1])+int(correct[2] and correct[3]),
            "nuisance_pair_correct": int(correct[0] and correct[2])+int(correct[1] and correct[3]),
            "causal_output_changed": int(a!=b)+int(c!=d),
            "nuisance_output_unchanged": int(a==c)+int(b==d),
            "terminated":sum(bool(x and x[-1]==stop) for x in outputs)}
