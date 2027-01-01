"""Matched Core joint scheduled old and target losses under interference."""

import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.core import Core
from agi_ai.core_relation import relation_loss
from agi_ai.core_retention import replay_schedule
from agi_ai.joint_retention import joint_step
from experiments.core_retention.run import episodes, metrics, old_batch, old_loss, update


def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    rows=[]
    for seed in (53,71,89):
        torch.manual_seed(seed)
        base=Core(24)
        opt=torch.optim.Adam(base.parameters(),lr=.01)
        old_ledger=[old_batch(32) for _ in range(60)]
        for record in old_ledger:
            update(opt,sum(old_loss(base,task,record[task]) for task in record))
        before=metrics(base,seed)
        old={k:[r[k] for r in old_ledger[::5]] for k in old_ledger[0]}
        storage=sum(x.numel()*x.element_size() for stream in old.values() for rec in stream for x in rec)
        g=torch.Generator().manual_seed(seed+9821)
        target=[episodes(g,32,128,2) for _ in range(120)]
        old_steps=[(("byte","graph","rule")[i%3],i//3) for i in range(36)]
        joint_at={i*120//36: old_steps[i] for i in range(36)}
        for arm in ("target","late_replay","joint_sum","joint_project","joint_balanced"):
            m=copy.deepcopy(base)
            opt2=torch.optim.Adam(m.parameters(),lr=.01)
            cos=[]
            start=perf_counter()
            if arm=="late_replay":
                for task,i in replay_schedule(84,36,"after"):
                    loss=relation_loss(m,*target[i],2) if task=="target" else old_loss(m,task,old[task][i])
                    update(opt2,loss)
            else:
                for i,episode in enumerate(target):
                    loss=relation_loss(m,*episode,2)
                    if i in joint_at and arm.startswith("joint"):
                        task,j=joint_at[i]
                        cos.append(joint_step(m,opt2,old_loss(m,task,old[task][j]),loss,arm.removeprefix("joint_")))
                    else:
                        update(opt2,loss)
            elapsed=perf_counter()-start
            after=metrics(m,seed)
            row={"seed":seed,"arm":arm,"before":before,"after":after,"seconds":elapsed,
                 "updates":120,"target_batches":84 if arm=="late_replay" else 120,
                 "old_batches":0 if arm=="target" else 36,"payload_bytes":0 if arm=="target" else storage,
                 "cosines":cos,"params":sum(p.numel() for p in m.parameters())}
            rows.append(row)
            print(json.dumps(row),flush=True)
            if seed==53 and arm in ("joint_sum","joint_project","joint_balanced"):
                p=root/(arm+".npz")
                np.savez_compressed(p,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
                loaded=Core(24)
                with np.load(p) as weights:
                    loaded.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
                assert metrics(loaded,seed)==after
    (root/"results.json").write_text(json.dumps({"torch":torch.__version__,"rows":rows,
                                                  "warm_updates":180,
                                                  "source_sha256":{p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                                                   for p in ("src/agi_ai/core.py","src/agi_ai/state.py","src/agi_ai/capacity.py","src/agi_ai/raw_numeric.py")}},indent=2)+"\n")


if __name__=="__main__":
    main()
