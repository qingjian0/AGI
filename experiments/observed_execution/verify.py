"""Replay stored CPU checkpoints on the frozen prompt-only panels."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.unified_sequence import UnifiedSequence
from experiments.observed_execution.run import batch, boundary, evaluate, panel, sample_pair


def main():
    torch.set_num_threads(1)
    directory=Path(__file__).parent
    result=json.loads((directory/"results.json").read_text())
    forbidden=set()
    panels={k:panel(k,24,random.Random(880+i),forbidden)
            for i,k in enumerate(("seen","composition","depth3"))}
    diagnostics=[]
    prefix_sets={}
    for seed in {r["seed"] for r in result["rows"]}:
        rng=random.Random(seed)
        prefixes=set()
        for _ in range(result["steps_per_arm"]):
            count=0
            while count<12:
                pair=sample_pair(rng,"train")
                if any(p.prompt() in forbidden for p in pair):
                    continue
                prefixes.update(p.prompt()[:boundary(p)+1] for p in pair)
                count+=2
        prefix_sets[seed]=prefixes
    for r in result["rows"]:
        path=directory/f'seed{r["seed"]}_{r["mode"]}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["weight_sha256"]
        model=UnifiedSequence(width=32,memory=True)
        with np.load(path,allow_pickle=False) as w:
            model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        for k,rows in panels.items():
            observed=evaluate(model,rows)
            assert observed==r["panels"][k], (r["seed"],r["mode"],k)
            state_flags=[]
            with torch.no_grad():
                for i in range(0,len(rows),16):
                    x,_y,mask,_target,pos,labels=batch(rows[i:i+16])
                    logits=model(x,mask=mask)
                    state_flags.extend((logits[torch.arange(len(x)),pos].argmax(-1)==labels).tolist())
            final_flags=[bytes.fromhex(answer)==p.answer()
                         for answer,p in zip(observed["answers"],rows,strict=True)]
            known=[p.prompt()[:boundary(p)+1] in prefix_sets[r["seed"]] for p in rows]
            diagnostics.append({"seed":r["seed"],"mode":r["mode"],"panel":k,
                                "state_correct":sum(state_flags),
                                "seen_prefixes":sum(known),
                                "unseen_prefix_state_correct":sum(not a and b for a,b in zip(known,state_flags,strict=True)),
                                "free_correct":sum(final_flags),
                                "both_correct":sum(a and b for a,b in zip(state_flags,final_flags,strict=True)),
                                "state_only":sum(a and not b for a,b in zip(state_flags,final_flags,strict=True))})
        print(r["seed"],r["mode"],"exact replay",flush=True)
    (directory/"replay_diagnostic.json").write_text(json.dumps(diagnostics,indent=2)+"\n")


if __name__=="__main__":
    main()
