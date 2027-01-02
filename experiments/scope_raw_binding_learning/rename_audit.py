"""Frozen same-world lexical renaming stress: all identifier bytes uppercase."""
import json
import keyword
import re
from dataclasses import replace

import numpy as np
import torch

from agi_ai.causal_quad import Quad
from experiments.scope_acceptance.fixtures import SEEDS, build
from experiments.scope_raw_binding_learning.run import (
    OUT,
    TRAIN_SEEDS,
    SourceRouter,
    eval_cases,
    frozen,
)


def rename(case):
    def uppercase(match):
        raw=match.group()
        return raw if raw==b'result' or keyword.iskeyword(raw.decode()) else raw.upper()

    prompts=tuple(re.sub(rb'[a-z]+',uppercase,p) for p in case.quad.prompts)
    new=Quad(prompts,case.quad.answers)
    for prompt,answer in zip(new.prompts,new.answers,strict=True):
        # Only generated grammar (no user-provided code) is transformed.
        namespace={'__builtins__':{}}
        exec(compile(prompt,'<renamed-generated-scope>','exec'),namespace,namespace)  # noqa: S102
        assert str(namespace['result']).encode()+b'\n'==answer
    return replace(case,quad=new)


def main():
    torch.set_num_threads(1)
    held={family:[rename(c) for s in SEEDS for c in build(s,family,8)]
          for family in ('siblings','deep')}
    result=[]
    arithmetic=frozen()
    for seed in TRAIN_SEEDS:
        for mode in (False,True):
            model=SourceRouter(mode)
            with np.load(OUT/f'{seed}_{int(mode)}.npz') as weights:
                model.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
            model.eval()
            rows={k:eval_cases(model,arithmetic,v) for k,v in held.items()}
            result.append({'seed':seed,'content_attention':mode,'panels':rows})
            print(seed,mode,{k:v['metrics'] for k,v in rows.items()},flush=True)
    (OUT/'rename_audit.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
