"""Run frozen subtraction weights on independently generated scope effects."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_computation import DecimalTransducer
from agi_ai.causal_quad import score
from experiments.scope_acceptance.fixtures import (
    CAP,
    FAMILIES,
    SEEDS,
    build,
    route_heuristic,
)

OUT = Path(__file__).parent
MODEL_SEEDS = (1583, 1597, 1601)
MODES = ("raw_unadapted", "oracle_operands", "latest_name", "outer_first",
         "first_decl", "called_decl")


def flat_prompt(pair):
    # Explicit external adapter supplies operand order and grammar; never
    # supplies result/answer length. Arithmetic remains frozen model's task.
    a,b = pair
    assert type(a) is int and type(b) is int and a>=0 and b>=0
    return f"a={a}\nb={b}\na-b => ".encode()


def main():
    torch.set_num_threads(1)
    cases = [case for seed in SEEDS for family in FAMILIES for case in build(seed,family)]
    prompts = [q for case in cases for q in case.quad.prompts]
    operands = [p for case in cases for p in case.operands]
    assert len(set(prompts)) == len(prompts)
    routes = {"oracle_operands":operands}
    for mode in MODES[2:]:
        routes[mode] = [route_heuristic(q,mode) for q in prompts]
    results = {
        "scope":"Generated-only CPython fixtures; explicit parser/route controls, no learning",
        "held_seeds":SEEDS,
        "models":MODEL_SEEDS,
        "actual_held_prompts":len(prompts),
        "actual_quads":len(cases),
        "output_cap":CAP,
        "cases":[{"seed":c.seed,"index":c.index,"family":c.family,"width":c.width,
                  "reordered":c.reordered,"attempts":c.attempts,
                  "prompts":[p.decode() for p in c.quad.prompts],
                  "answers":[a.decode() for a in c.quad.answers],"operands":c.operands}
                 for c in cases],
        "routes":routes,
        "rows":[],
    }
    for seed in MODEL_SEEDS:
        path = OUT.parent/"causal_computation"/f"{seed}_1_anchor.npz"
        model = DecimalTransducer(True,terminal_anchor=True)
        with np.load(path) as weights:
            model.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
        model.eval()
        for mode in MODES:
            inputs = prompts if mode == "raw_unadapted" else [flat_prompt(p) for p in routes[mode]]
            outputs = []
            for i in range(0,len(inputs),128):
                outputs.extend(model.generate(inputs[i:i+128],limit=CAP))
            assert len(outputs)==len(prompts)
            details = [score(case.quad,outputs[i*4:i*4+4],max_bytes=CAP)
                       for i,case in enumerate(cases)]
            per_family = {}
            for family in FAMILIES:
                idx = [i for i,c in enumerate(cases) if c.family==family]
                per_family[family] = {
                    "quads":len(idx),
                    "exact":sum(details[i]["exact"] for i in idx),
                    "strict":sum(details[i]["strict"] for i in idx),
                    "operand_exact":None if mode not in routes else sum(
                        routes[mode][j]==operands[j] for i in idx for j in range(i*4,i*4+4)),
                    "terminated":sum(details[i]["terminated"] for i in idx),
                }
            row = {
                "model_seed":seed,"mode":mode,"parameters":sum(p.numel() for p in model.parameters()),
                "calls":len(inputs),"exact":sum(d["exact"] for d in details),
                "strict":sum(d["strict"] for d in details),
                "operand_exact":None if mode not in routes else sum(a==b for a,b in
                                             zip(routes[mode],operands,strict=True)),
                "terminated":sum(d["terminated"] for d in details),
                "per_family":per_family,
                "outputs":[p.decode("ascii") for p in outputs],
            }
            results["rows"].append(row)
            print(seed,mode,row["operand_exact"],row["exact"],row["strict"],row["terminated"],
                  flush=True)
    results["actual_model_prompt_calls"] = sum(r["calls"] for r in results["rows"])
    raw = gzip.compress((json.dumps(results,separators=(",",":"))+"\n").encode(),mtime=0)
    (OUT/"evidence.json.gz").write_bytes(raw)
    summary = {k:v for k,v in results.items() if k not in ("cases","routes","rows")}
    summary["rows"] = [{k:v for k,v in row.items() if k!="outputs"} for row in results["rows"]]
    summary["evidence_sha256"] = hashlib.sha256(raw).hexdigest()
    summary["sampling_attempts"] = sum(c.attempts for c in cases if c.index==23)
    (OUT/"results.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
