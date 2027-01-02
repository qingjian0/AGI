"""Frozen one-character near-collision stress, preserving real trace labels."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.raw_shared_relation_transfer.run import (
    ARMS,
    SEEDS,
    RawRelation,
    encode,
    evaluate,
    exact,
    runtime_cases,
    sample_rows,
)

OUT=Path(__file__).parent


def near_collision(rows,seed,width):
    rng=random.Random(seed)
    result=[]
    symbols='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'
    for q,win,y in rows:
        base='z'+''.join(rng.choices(symbols,k=width-1))
        pos=rng.randint(1,width-1)
        alphabet=list(symbols)
        rng.shuffle(alphabet)
        mapping={}
        for key in (q,*win):
            if key not in mapping:
                # Fewer than 63 distinct identifiers in each audited trace.
                if len(mapping) >= len(alphabet):
                    raise ValueError("too many identifiers for one-character collision")
                s=base[:pos]+alphabet[len(mapping)]+base[pos+1:]
                mapping[key]=s
        result.append((mapping[q],tuple(mapping[k] for k in win),y))
    return result


class MaxRelation(RawRelation):
    def __init__(self):
        super().__init__(aggregation="max")


def main():
    torch.set_num_threads(1)
    panels={}
    for size in (16,64):
        rt,_=runtime_cases(size)
        for (s,k),v in rt.items():
            if s and v:
                rows=sample_rows(v,400,883)
                for width in (8,32,48):
                    p=near_collision(rows,17843+width,width)
                    assert exact(p)==len(p)
                    panels[f'{size}/{k}/w{width}']=encode(p)
    result={"scope":"Frozen real trace label-preserving single-character near collision; inferred raw names synthetic",
            "rows":[]}
    for seed in SEEDS:
        for arm in ARMS:
            path=OUT/f'{seed}_{arm}.npz'
            with np.load(path) as state:
                weights={k:torch.from_numpy(state[k]) for k in state.files}
            row={"seed":seed,"arm":arm}
            for name,cls in [('mean',RawRelation),('max',MaxRelation)]:
                model=cls()
                model.load_state_dict(weights)
                model.eval()
                row[name]={k:evaluate(model,v) for k,v in panels.items()}
            result['rows'].append(row)
            print(seed,arm,{name:sum(v[0] for v in row[name].values()) for name in ('mean','max')},
                  sum(v[1] for v in row['mean'].values()),flush=True)
    (OUT/'adversary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
