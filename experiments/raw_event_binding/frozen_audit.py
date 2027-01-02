"""Read-only gate ablation on trained raw-byte event model."""
import json
from pathlib import Path

import numpy as np
import torch

from experiments.raw_event_binding.run import EventMemory, free, panels

OUT=Path(__file__).parent
if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[]
    for seed in (1301,1303):
        model=EventMemory(True)
        with np.load(OUT/f"{seed}_1.npz") as state:
            model.load_state_dict({k:torch.from_numpy(state[k]) for k in state.files})
        model.eval()
        for ablated in (False,True):
            if ablated:
                with torch.no_grad():
                    model.gate.weight.zero_()
                    model.gate.bias.zero_()
            scores={}
            for k,ex in panels(seed).items():
                pred=[]
                for i in range(0,len(ex),24):
                    pred.extend(free(model,ex[i:i+24]))
                correct=[a==b for (_,a),b in zip(ex,pred,strict=True)]
                scores[k]={"exact":sum(correct),"n":len(ex),
                           "both":sum(correct[i] and correct[i+1] for i in range(0,len(ex),2))
                           if k=="counter" else None}
            rows.append({"seed":seed,"constant_gate":ablated,"scores":scores})
    (OUT/"frozen_audit.json").write_text(json.dumps(rows,indent=2)+"\n")
