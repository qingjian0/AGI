"""Reload four learned gates and test held lexical/format perturbations."""
import gzip
import hashlib
import json

import numpy as np
import torch

from agi_ai.causal_quad import Quad
from experiments.learned_frame_boundary.run import (
    OUT,
    TRAIN_SEEDS,
    Gate,
    data,
    evaluate,
    transform,
)
from experiments.scope_acceptance.fixtures import FAMILIES, build
from experiments.scope_factorized_memory.run import FactorizedNet, frozen, harder
from experiments.scope_structural_generalization.run import FrameRouter


def extra():
    panels={}
    for style in ('pass3','pass_tab','formfeed'):
        rows=[]
        for family in FAMILIES:
            for seed in (19841,19843):
                for c in build(seed,family,8):
                    q,ops=harder(c) if style.startswith('pass') else (c.quad,c.operands)
                    prompts=tuple(transform(p,'3' if style!='pass_tab' else 'tabs') for p in q.prompts)
                    if style=='formfeed':
                        prompts=tuple(b'\n'.join(b'\x0c'+line for line in p.splitlines())+b'\n' for p in prompts)
                    q=Quad(prompts,q.answers)
                    for p,y in zip(q.prompts,q.answers,strict=True):
                        ns={'__builtins__':{}}
                        # Input is exclusively generated fixtures + fixed legal formfeed.
                        exec(compile(p,'<generated-format>','exec'),ns,ns)  # noqa: S102
                        assert str(ns['result']).encode()+b'\n'==y
                    rows.append((q,ops))
        panels[style]=rows
    return panels


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    primary=data()
    ex=extra()
    with gzip.open(OUT/'evidence.json.gz','rt') as f:
        prior=json.load(f)
    cell=frozen()
    rows=[]
    checked=0
    for seed in TRAIN_SEEDS:
        lex=FactorizedNet()
        with np.load(OUT.parent/'scope_factorized_memory'/f'wrapper_{seed}.npz') as w:
            lex.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        lex.eval()
        router=FrameRouter(True)
        with np.load(OUT.parent/'scope_structural_generalization'/f'{seed}_1.npz') as w:
            router.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        router.eval()
        for prefix in (False,True):
            gate=Gate(prefix)
            path=OUT/f'{seed}_{int(prefix)}.npz'
            with np.load(path) as w:
                gate.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            gate.eval()
            old=next(r for r in prior if r['seed']==seed and r.get('prefix')==prefix)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==old['weight_sha256']
            for s,cs in primary.items():
                out=evaluate(gate,lex,router,cell,cs)
                assert out==old['panels'][s]
                checked+=out['prompts']
            rec={'seed':seed,'prefix':prefix,'panels':{s:evaluate(gate,lex,router,cell,cs) for s,cs in ex.items()}}
            rows.append(rec)
            print(seed,prefix,{s:(r['exact'],r['strict'],r['prefix_correct'],r['lines']) for s,r in rec['panels'].items()},flush=True)
        rec={'seed':seed,'mode':'oracle_prefix','panels':{s:evaluate(None,lex,router,cell,cs) for s,cs in ex.items()}}
        rows.append(rec)
        print(seed,'oracle',{s:(r['exact'],r['strict']) for s,r in rec['panels'].items()},flush=True)
    raw=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
    (OUT/'replay_evidence.json.gz').write_bytes(raw)
    for rec in rows:
        for p in rec['panels'].values():
            p.pop('outputs')
    (OUT/'replay.json').write_text(json.dumps({'primary_exact_replay_calls':checked,'rows':rows,
        'evidence_sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')
    print('primary exact replay',checked,flush=True)


if __name__=='__main__':
    main()
