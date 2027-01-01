"""Independent rendering check: use actual Python nested-call syntax, not DSL."""
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.independent_semantics import _greedy
from agi_ai.trajectory_learning import APIS, make_panel
from agi_ai.unified_sequence import UnifiedSequence


def python_prompt(program):
    expression = repr(program.start)
    for name, arg in program.operations:
        module = APIS[name].__module__
        module = "operator" if module == "_operator" else module
        expression = f"{module}.{name}({expression}, {arg})"
    return (expression + "\nresult:").encode("ascii")


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    out = Path(__file__).parent
    result = {}
    for name in ("final_only", "trace"):
        model = UnifiedSequence(width=32, memory=True)
        with np.load(out/f"{name}.npz", allow_pickle=False) as weights:
            model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
        model.eval()
        result[name] = {}
        # Same frozen held programs as the main run, re-rendered in
        # Python form with no training adaptation.
        for i, split in enumerate(("seen", "composition", "depth3", "api")):
            panel, _ = make_panel(split, 8820+i, 24)
            rows = [p for pair in panel for p in pair]
            outputs = []
            for j in range(0, len(rows), 16):
                outputs.extend(_greedy(model, [python_prompt(p) for p in rows[j:j+16]], limit=24))
            actual = [p.answer() for p in rows]
            same = [a == b for a,b in zip(outputs,actual,strict=True)]
            result[name][split] = {"exact":sum(same), "paired_exact":sum(a and b for a,b in zip(same[::2],same[1::2])),
                                   "n":len(rows), "answers":[a.hex() for a in actual],
                                   "outputs":[p.hex() for p in outputs],
                                   "prompts":[python_prompt(p).decode() for p in rows]}
    (out/"nested_probe.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:{s:(r["exact"],r["paired_exact"],r["n"]) for s,r in v.items()} for k,v in result.items()})


if __name__ == "__main__":
    main()
