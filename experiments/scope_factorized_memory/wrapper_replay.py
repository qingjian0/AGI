"""Recreate training budget and exactly replay all wrapper candidate outputs."""
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_factorized_memory.run import (
    BATCH,
    STEPS,
    FactorizedNet,
    eval_panel,
    frozen,
    harder,
    lexical,
    raw,
)
from experiments.scope_factorized_memory.wrapper_transfer import wrap

OUT=Path(__file__).parent


def main():
    torch.set_num_threads(1)
    evidence=(OUT/'wrapper_evidence.json.gz').read_bytes()
    summary=json.loads((OUT/'wrapper_results.json').read_text())
    assert summary['sha256']==hashlib.sha256(evidence).hexdigest()
    rows=json.loads(gzip.decompress(evidence))
    panels={f:[raw(c) for s in SEEDS for c in build(s,f)] for f in FAMILIES}
    panels['pass_ood']=[harder(c) for s in SEEDS for f in FAMILIES for c in build(s,f,8)]
    for row in rows:
        seed=row['seed']
        cs=[c for f in ('siblings','dispatch') for c in build(100000+seed,f,200,False)]
        originals=[]
        wrapped=[]
        for i,c in enumerate(cs):
            for p,a in zip(c.quad.prompts,c.quad.answers,strict=True):
                originals.append(p)
                wrapped.append(wrap(p,a,i+seed*1000) if i%2==0 else p)
        rng=random.Random(seed)
        ix=[rng.sample(range(len(originals)),BATCH) for _ in range(STEPS)]
        assert hashlib.sha256(json.dumps(ix).encode()).hexdigest()==row['ordered_indices_sha']
        assert hashlib.sha256(b''.join(wrapped)).hexdigest()==row['train_source_sha']
        path=OUT/f'wrapper_{seed}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['weight_sha']
        net=FactorizedNet()
        with np.load(path) as w:
            net.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        net.eval()
        cell=frozen()
        for f,cases in panels.items():
            assert eval_panel(net,cell,cases,'factorized')==row['panels'][f]
        counts={'original_bytes':sum(len(originals[i]) for batch in ix for i in batch),
                'wrapped_bytes':sum(len(wrapped[i]) for batch in ix for i in batch),
                'original_lexical_runs':sum(len(lexical(originals[i])) for batch in ix for i in batch),
                'wrapped_lexical_runs':sum(len(lexical(wrapped[i])) for batch in ix for i in batch)}
        print(seed,'all 1536 candidate prompt outputs replay exactly;',counts,flush=True)


if __name__=='__main__':
    main()
