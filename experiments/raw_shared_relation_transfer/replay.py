"""Reload all weights, re-score original held panels and frozen max ablation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.raw_shared_relation_transfer.adversary import MaxRelation
from experiments.raw_shared_relation_transfer.run import (
    SOURCE_HELD,
    RawRelation,
    digest,
    encode,
    evaluate,
    renamed,
    runtime_cases,
    sample_rows,
    source_cases,
)

OUT=Path(__file__).parent


def main():
    torch.set_num_threads(1)
    results=json.loads((OUT/'results.json').read_text())
    sv,_=source_cases(SOURCE_HELD)
    rt,_=runtime_cases(16)
    r64,_=runtime_cases(64)
    panels={f'source/{k}':sample_rows(v,500,111) for k,v in sv.items() if v}
    for size,data in [(16,rt),(64,r64)]:
        panels.update({f'runtime{size}/{k}':sample_rows(v,800,113)
                       for (s,k),v in data.items() if s and v})
    panels['runtime16/renamed']=renamed([r for k,v in panels.items()
                                        if k.startswith('runtime16/') for r in v],17777)
    assert all(digest(v)==results['panels'][k]['sha256'] for k,v in panels.items())
    encoded={k:encode(v) for k,v in panels.items()}
    rows=[]
    for r in results['rows']:
        path=OUT/f"{r['seed']}_{r['arm']}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['weight_sha256']
        with np.load(path) as state:
            weights={k:torch.from_numpy(state[k]) for k in state.files}
        old=RawRelation()
        new=MaxRelation()
        old.load_state_dict(weights)
        new.load_state_dict(weights)
        a={k:evaluate(old,v) for k,v in encoded.items()}
        assert a==r['scores']
        b={k:evaluate(new,v) for k,v in encoded.items()}
        rows.append({"seed":r['seed'],"arm":r['arm'],"mean":a,"max":b})
        print(r['seed'],r['arm'],'replay exact',
              sum(v[0] for v in a.values()),sum(v[0] for v in b.values()),
              sum(v[1] for v in a.values()),flush=True)
    (OUT/'replay.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
