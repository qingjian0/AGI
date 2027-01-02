"""Post-hoc gate behavior on old/new task prefixes; not a new training run."""
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.sequence_data import SequenceData
from experiments.causal_dependency.run import build
from experiments.causal_transfer_state.run import ResidualState, encode
from experiments.longer_real_training.run import independent_code

OUT=Path(__file__).parent


def main():
    torch.set_num_threads(1)
    result=json.loads((OUT/"results.json").read_text())
    code,_=independent_code(SequenceData(1531))
    qs=build(55001,"sub","short",8)
    x,_,obs,target=encode(qs)
    rows=torch.arange(len(x))
    pos=target.long().argmax(1)
    prompt_obs=obs & (torch.arange(x.shape[1])[None]<=pos[:,None])
    audit=[]
    for r in result["rows"]:
        if r["mode"]=="full":
            continue
        model=ResidualState(r["mode"]=="dynamic")
        with np.load(OUT/r["weights"],allow_pickle=False) as w:
            model.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
        captured=[]
        handle=model.gate.register_forward_hook(lambda _, inp, v, captured=captured: captured.append(v.sigmoid().squeeze(-1)))
        with torch.no_grad():
            model(code[0])
            model(x,mask=prompt_obs)
        handle.remove()
        old=captured[0].flatten()
        new=captured[1][rows,pos]
        summary=lambda z: {"mean":float(z.mean()),"std":float(z.std()),
                           "min":float(z.min()),"max":float(z.max())}
        audit.append({"seed":r["seed"],"mode":r["mode"],"old_code_all":summary(old),
                      "new_prompt_final":summary(new),
                      "interpretation":"Measured gate probabilities, not evidence of causal selection."})
    (OUT/"gate_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit)


if __name__=="__main__":
    main()
