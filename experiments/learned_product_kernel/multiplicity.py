"""A learned multiplicity chart over a frozen additive kernel.

Enumerate ten repetitions of a supplied digit, as an explicit hypothesis
family. Learn choice of multiplicity solely from final one-digit product
labels. The repeated-addition/decimal place structure is supplied.
"""
import gzip
import hashlib
import json
import random

import numpy as np
import torch

from agi_ai.learned_product import HardFrozenAddition
from agi_ai.native_multioperation import SharedDecimalCell
from experiments.learned_product_kernel.run import (
    ROOT,
    SEEDS,
    add_check,
    decimal,
    digest,
    evaluate,
    load_adder,
    panel,
)

STEPS=120
BATCH=64


def candidates(adder):
    unit = decimal(range(10),2)
    prev = torch.zeros_like(unit)
    values = [prev]
    for _ in range(9):
        prev = adder(prev, unit)
        values.append(prev)
    return torch.stack(values,1)


def objective(chart,cand,a,b,y):
    # Match each of the ten candidate outputs to the observed final product.
    observed = (cand[a]==y[:,None]).all(-1)
    p = chart[b].softmax(-1)
    # Clamp unmatched rows; random kernel need not express observed products.
    return -((p*observed).sum(-1).clamp_min(1e-9)).log().mean()


def main():
    torch.set_num_threads(1)
    rows=panel()
    logs,raw=[],[]
    for seed in SEEDS:
        model,source=load_adder(seed)
        before={k:v.clone() for k,v in model.state_dict().items()}
        torch.manual_seed(seed+28)
        random_model=SharedDecimalCell(anchored=True)
        for mode,adder in (("learned",HardFrozenAddition(model)),("random",HardFrozenAddition(random_model))):
            cand=candidates(adder)
            torch.manual_seed(seed+29)
            chart=torch.nn.Parameter(torch.randn(10,10)*.1)
            opt=torch.optim.AdamW([chart],lr=.15)
            rng=random.Random(seed+199301)
            for _ in range(STEPS):
                pairs=[(rng.randrange(10),rng.randrange(10)) for _ in range(BATCH)]
                a,b=torch.tensor(pairs).unbind(-1)
                y=decimal([x*z for x,z in pairs],2)
                loss=objective(chart,cand,a,b,y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            table=cand[:,chart.argmax(-1)]
            path=ROOT/f'{seed}_chart_{mode}.npz'
            np.savez_compressed(path,chart=chart.detach().numpy())
            summary,outputs=evaluate(table,adder,rows)
            rec={"seed":seed,"mode":mode,"updates":STEPS,"exposures":STEPS*BATCH,
                 "effective_trainable":chart.numel(),"weight_sha256":digest(path),"source_sha256":digest(source),
                 "chart_argmax":chart.argmax(-1).tolist(),"last_loss":float(loss.detach()),
                 "add_retention":add_check(model,HardFrozenAddition(model)),
                 "source_frozen_equal":all(torch.equal(v,before[k]) for k,v in model.state_dict().items()),
                 "metrics":summary}
            logs.append(rec)
            raw.append(outputs)
            print(seed,mode,rec['chart_argmax'],summary,flush=True)
    evidence=gzip.compress(json.dumps({"cases":rows,"outputs":raw},separators=(',',':')).encode(),mtime=0)
    (ROOT/'chart_evidence.json.gz').write_bytes(evidence)
    (ROOT/'chart_results.json').write_text(json.dumps({"rows":logs,"raw_sha256":hashlib.sha256(evidence).hexdigest()},indent=2)+'\n')


if __name__=='__main__':
    main()
