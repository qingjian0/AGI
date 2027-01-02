"""Fresh valid programs with different indentation widths in sibling blocks."""
import gzip
import hashlib
import json

import numpy as np
import torch

from agi_ai.causal_quad import Quad
from experiments.learned_frame_boundary.run import OUT, TRAIN_SEEDS, Gate, evaluate
from experiments.scope_acceptance.fixtures import FAMILIES, build
from experiments.scope_factorized_memory.run import FactorizedNet, frozen
from experiments.scope_structural_generalization.run import FrameRouter


def transform_branch(p):
    oldstack=[]
    newstack=[]
    lines=[]
    counter=0
    for line in p.splitlines():
        n=len(line)-len(line.lstrip(b' '))
        if not oldstack or n>oldstack[-1]:
            newstack.append(0 if not newstack else newstack[-1]+(2,7,3,9)[counter%4])
            counter+=1
            oldstack.append(n)
        else:
            while n<oldstack[-1]:
                oldstack.pop()
                newstack.pop()
            assert n==oldstack[-1]
        lines.append(b' '*newstack[-1]+line[n:])
    return b'\n'.join(lines)+b'\n'


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    cases=[]
    for f in FAMILIES:
        for seed in (20011,20023,20029):
            for c in build(seed,f,8):
                q=Quad(tuple(transform_branch(p) for p in c.quad.prompts),c.quad.answers)
                for p,y in zip(q.prompts,q.answers,strict=True):
                    ns={'__builtins__':{}}
                    # Generated fixture and fixed indentation transform only.
                    exec(compile(p,'<generated-relative-indent>','exec'),ns,ns)  # noqa: S102
                    assert str(ns['result']).encode()+b'\n'==y
                cases.append((q,c.operands))
    cell=frozen()
    rows=[]
    for seed in TRAIN_SEEDS:
        lex=FactorizedNet()
        with np.load(OUT.parent/'scope_factorized_memory'/f'wrapper_{seed}.npz') as w:
            lex.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        lex.eval()
        router=FrameRouter(True)
        with np.load(OUT.parent/'scope_structural_generalization'/f'{seed}_1.npz') as w:
            router.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        router.eval()
        gate=Gate(True)
        with np.load(OUT/f'{seed}_1.npz') as w:
            gate.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        gate.eval()
        for name,g,stack in (('global',gate,False),('relative',gate,True),('oracle_relative',None,True)):
            result=evaluate(g,lex,router,cell,cases,stack=stack)
            rows.append({'seed':seed,'mode':name,'result':result})
            print(seed,name,result['exact'],result['strict'],result['prefix_correct'],result['lines'],flush=True)
    raw=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
    (OUT/'relative_evidence.json.gz').write_bytes(raw)
    for row in rows:
        row['result'].pop('outputs')
    (OUT/'relative_results.json').write_text(json.dumps({'rows':rows,'evidence_sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')


if __name__=='__main__':
    main()
