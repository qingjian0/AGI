"""Seed13 weight replay: diagnose the unseen ternary branch role reversal."""
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.role_generalization import LexicalBinding
from experiments.paired_semantics.run import panel
from experiments.role_generalization.run import TEST, prepare


def main():
    torch.set_num_threads(1)
    target = Path(__file__).parent
    model = LexicalBinding()
    model.load_state_dict({k: torch.tensor(v) for k,v in np.load(target/"weights_seed13.npz").items()})
    _, y, texts = panel(13+88000+3,256,TEST,(2,))
    ids, equality, _, roles = prepare(texts)
    with torch.no_grad():
        z, scores = model(ids,equality,return_roles=True)
        a = scores.softmax(-1)
        e = model.embedding(ids)
        slots = a @ e
        refs = a[:, [4,5,8,7]]
        keys = a[:, [0,2]]
        reads = (16*(refs @ equality @ keys.transpose(1,2))).softmax(-1) @ slots[:,[1,3]]
        gate = model.compare(torch.cat((reads[:,0],reads[:,1],slots[:,6]),-1)).sigmoid()[:,0]
        parity = model.parity(reads[:,2:]).sigmoid().squeeze(-1)
        swapped = gate*parity[:,0]+(1-gate)*parity[:,1]
    result = {"scope":"oracle manual branch pointer swap, not autonomous performance",
              "ordinary":int(z.ge(0).eq(y.bool()).sum()),
              "oracle_swap":int(swapped.ge(.5).eq(y.bool()).sum()),"n":len(y),
              "per_role_correct":scores.argmax(-1).eq(roles).sum(0).tolist()}
    (target/"branch_diagnostic.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
