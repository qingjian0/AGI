"""Independent read-only latent support probe. No changes or optimizer updates."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.learned_abstraction.run import OPS, TRAIN, format_demo, pack


@torch.no_grad()
def features(model, seed, style, n):
    rng=random.Random(seed)
    rows=[]
    labels=[]
    for op in TRAIN:
        for _ in range(n):
            alias=rng.choice("abcdefghijklmnopqrstuvw")
            args=rng.sample([(x,y) for x in range(1,10) for y in range(1,10)],3)
            rows.append("".join(format_demo(alias,x,y,OPS[op](x,y),style)
                                for x,y in args).encode())
            labels.append(op)
    chunks=[]
    for i in range(0,len(rows),16):
        ids,_,obs,_=pack(rows[i:i+16])
        vals=[]
        handle=model.decoder.register_forward_pre_hook(lambda _, args, captured=vals: captured.append(args[0]))
        try:
            model(ids,mask=obs)
        finally:
            handle.remove()
        chunks.append(vals[0][torch.arange(len(ids)),obs.sum(1)-1])
    return normalize(torch.cat(chunks),dim=-1),torch.tensor(labels)


def main():
    torch.set_num_threads(1)
    base=Path(__file__).parent
    output=[]
    data=SequenceData(1001)
    old={t:data.batch(t,split="held",batch_size=96,rng=random.Random(812))
         for t in ("semantic","memory","correction")}
    for path in sorted(base.glob("weights_*.npz")):
        model=UnifiedSequence(width=32,memory=True)
        with np.load(path,allow_pickle=False) as w:
            model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        model.eval()
        calibration,l=features(model,801,0,64)
        means=normalize(torch.stack([calibration[l==op].mean(0) for op in TRAIN]),dim=-1)
        row={"checkpoint":path.name}
        for style in (0,1,2):
            held,h=features(model,902+style,style,128)
            prediction=(held @ means.T).argmax(1)
            row[f"format{style}"]={"correct":int((prediction==h).sum()),"n":len(h)}
        with torch.no_grad():
            for task,(x,y,m) in old.items():
                row[task]={"correct":int((model(x).argmax(-1)[m]==y[m]).sum()),"n":int(m.sum())}
        output.append(row)
    (base/"probe_results.json").write_text(json.dumps(output,indent=2)+"\n")
    print(output)


if __name__=="__main__":
    main()
