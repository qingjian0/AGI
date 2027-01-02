"""Independent exact reload, training-vs-held comparison, and parsed nearest ceiling."""
import json
import random
import re

import numpy as np
import torch

from experiments.learned_computational_state.run import OUT, ByteExecutor, eval_panel, make, sample


def operands(p):
    return tuple(map(int,re.findall(rb'\d+',p)))


def main():
    torch.set_num_threads(1)
    saved=json.loads((OUT/'results.json').read_text())
    held={k:[(bytes.fromhex(p),bytes.fromhex(y)) for p,y in rows] for k,rows in saved['held'].items()}
    forbidden={p for rows in held.values() for p,_ in rows}
    audit=[]
    for r in saved['rows']:
        seed,location=r['seed'],r['location']
        rng=random.Random(seed)
        seen=set(forbidden)
        train=[row for _ in range(r['steps']) for row in make(rng,8,2,'sum',seen,False)]
        assert not {p for p,_ in train}&forbidden
        model=ByteExecutor(location)
        with np.load(OUT/f'{seed}_{int(location)}.npz',allow_pickle=False) as z:
            model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
        model.eval()
        refs=[(operands(p),y) for p,y in train]
        results={}
        for k,rows in held.items():
            replay=eval_panel(model,rows)
            assert replay['prediction_hex']==r['panels'][k]['prediction_hex']
            flags=[]
            for p,y in rows:
                a,b=operands(p)
                _,value=min(refs,key=lambda q:abs(a-q[0][0])+abs(b-q[0][1]))
                flags.append(value==y)
            results[k]={'nearest':sum(flags),'nearest_strict':sum(a and b for a,b in zip(flags[::2],flags[1::2],strict=True))}
        # New independent panels exclude the operand pairs themselves, not
        # only literal prompts, to rule out reuse under syntax changes.
        training_operands = {item for (pair, _) in refs for item in (pair, pair[::-1])}
        independent = {}
        for i, form in enumerate(("spaces", "operator")):
            new_rng = random.Random(seed+10000+i)
            rows = []
            reserved = set(training_operands)
            for _ in range(100000):
                pair = sample(new_rng, 2, form)
                if pair is None or not all(set(y)-set(p)-{10} for p,y in pair):
                    continue
                keys = {operands(p) for p,_ in pair}
                if keys & reserved:
                    continue
                reserved |= keys | {k[::-1] for k in keys}
                rows.extend(pair)
                if len(rows)==96:
                    break
            independent[form] = {"prompts": [[p.hex(),y.hex()] for p,y in rows],
                                 "metrics": eval_panel(model,rows)}
        training=eval_panel(model,train[-96:])
        audit.append({'seed':seed,'location':location,'train_last96':training,'panels':results,'operand_disjoint':independent})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print([(r['seed'],r['location'],r['train_last96']['exact'],r['panels']) for r in audit])


if __name__=='__main__':
    main()
