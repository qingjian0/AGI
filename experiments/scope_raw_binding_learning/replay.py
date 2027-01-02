"""Replay complete held outputs from frozen matched raw-byte routers."""
import hashlib
import json

import numpy as np
import torch

from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_raw_binding_learning.run import (
    OUT,
    TRAIN_SEEDS,
    SourceRouter,
    eval_cases,
    frozen,
)


def main():
    torch.set_num_threads(1)
    held = {family: [c for s in SEEDS for c in build(s,family,24)] for family in FAMILIES}
    arithmetic=frozen()
    total=0
    for seed in TRAIN_SEEDS:
        rows=json.loads((OUT/f'results_{seed}.json').read_text())
        assert len(rows)==2
        for row in rows:
            content=row['content_attention']
            path=OUT/f'{seed}_{int(content)}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['weight_sha256']
            model=SourceRouter(content)
            with np.load(path) as w:
                model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            model.eval()
            for family,cases in held.items():
                panel=eval_cases(model,arithmetic,cases)
                assert panel==row['panels'][family]
                total+=panel['prompts']
            print(seed,content,'exact replay',flush=True)
    print('Replayed actual raw-source inference outputs:',total)


if __name__=='__main__':
    main()
