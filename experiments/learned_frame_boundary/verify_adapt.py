"""Independent reloading of all post-adaptation gates."""
import gzip
import hashlib
import json

import numpy as np
import torch

from experiments.learned_frame_boundary.replay import extra
from experiments.learned_frame_boundary.run import OUT, Gate, data, evaluate
from experiments.scope_factorized_memory.run import FactorizedNet, frozen
from experiments.scope_structural_generalization.run import FrameRouter


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    panels=data()
    panels['formfeed']=extra()['formfeed']
    with gzip.open(OUT/'adapt_evidence.json.gz','rt') as f:
        rows=json.load(f)
    with gzip.open(OUT/'evidence.json.gz','rt') as f:
        prior=json.load(f)
    cell=frozen()
    verified=0
    for row in rows:
        seed=row['seed']
        sparse=row['sparse']
        lex=FactorizedNet()
        with np.load(OUT.parent/'scope_factorized_memory'/f'wrapper_{seed}.npz') as w:
            lex.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        lex.eval()
        router=FrameRouter(True)
        with np.load(OUT.parent/'scope_structural_generalization'/f'{seed}_1.npz') as w:
            router.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        router.eval()
        gate=Gate(True)
        p=OUT/f'{seed}_adapt_{int(sparse)}.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['weight_sha256']
        with np.load(p) as w:
            gate.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        gate.eval()
        old=next(r for r in prior if r['seed']==seed and r.get('prefix') is True)
        for k,items in panels.items():
            out=evaluate(gate,lex,router,cell,items)
            assert out==row['panels'][k]
            if k!='formfeed':
                assert out==old['panels'][k]
            verified+=out['prompts']
        print(seed,sparse,'exact replay and old retention',flush=True)
    (OUT/'verify_adapt.json').write_text(json.dumps({'actual_calls':verified,'exact_replay':True,'old_outputs_preserved':True})+'\n')
    print('verified',verified)


if __name__=='__main__':
    main()
