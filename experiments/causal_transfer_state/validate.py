"""Reload saved candidates, independently recalculate held results and causal invariants."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.sequence_data import SequenceData
from experiments.causal_dependency.run import build
from experiments.causal_transfer_state.run import ResidualState, assess
from experiments.continual_execution.run import fresh
from experiments.longer_real_training.run import independent_code
from experiments.unified_sequence.run import TASKS


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path(__file__).parent)
    a=p.parse_args()
    torch.set_num_threads(1)
    result=json.loads((a.out/"results.json").read_text())
    panels={f"{fam}_{part}":build(55001+i*101+j,fam,part,8)
            for i,fam in enumerate(("sub","square_add"))
            for j,part in enumerate(("short","renamed","overwritten"))}
    data=SequenceData(1531)
    code,_=independent_code(data)
    old={t:data.batch(t,split="held",batch_size=24,rng=random.Random(55442+i))
         for i,t in enumerate(TASKS)}
    for row in result["rows"]:
        mode=row["mode"]
        path=a.out/row["weights"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["weights_sha256"]
        model=fresh() if mode=="full" else ResidualState(mode=="dynamic")
        with np.load(path,allow_pickle=False) as w:
            model.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
        if mode!="full":
            reference=fresh()
            assert all(torch.equal(v,reference.state_dict()[k]) for k,v in model.base.state_dict().items())
        actual=assess(model,panels,old,code)
        assert actual==row["final"], f"{row['seed']} {mode} replay differs"
        with torch.no_grad():
            x=code[0][:1,:24]
            y=model(x)
            z=model(x[:,:12])
            torch.testing.assert_close(z,y[:,:12],rtol=2e-5,atol=2e-5)
            mask=torch.ones_like(x,dtype=torch.bool)
            mask[:,::3]=False
            edited=x.clone()
            edited[~mask]=999
            packed=model(x[mask][None])
            masked=model(edited,mask=mask)
            torch.testing.assert_close(masked[mask],packed[0],rtol=2e-5,atol=2e-5)
            assert torch.count_nonzero(masked[~mask])==0
        print(row["seed"],mode,"exact replay, frozen state if applicable, causal prefix and mask passed",flush=True)


if __name__=="__main__":
    main()
