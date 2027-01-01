"""First data seed: isolate whether learned predictions track changed evidence."""
import json
from pathlib import Path

import torch

from experiments.experience_cognition.run import SEEDS, load, logits, panel

OUT=Path(__file__).parent
torch.set_num_threads(1)
held,_=panel(SEEDS[0]+6000)
results={}
for mode in ("observed","scrambled"):
    model=load(OUT/f"{mode}.npz").eval()
    result={}
    for name in ("one","two","three","four","plan_two","plan_four"):
        eps=[e for e in held[name] if e.answer()!=e.answer(e.old)]
        rows=[(e.render(),e.answer()) for e in eps]
        no_old=[(b"|"+p.split(b"|",1)[1],a) for p,a in rows]
        preds=[]
        preds_no_old=[]
        with torch.no_grad():
            for i in range(0,len(rows),32):
                pred,_=logits(model,rows[i:i+32])
                preds.extend(pred.argmax(-1).tolist())
                pred,_=logits(model,no_old[i:i+32])
                preds_no_old.extend(pred.argmax(-1).tolist())
        result[name]={"n":len(eps),
                      "follows_current":sum(p==e.answer() for p,e in zip(preds,eps,strict=True)),
                      "follows_stale":sum(p==e.answer(e.old) for p,e in zip(preds,eps,strict=True)),
                      "no_old_current":sum(p==e.answer() for p,e in zip(preds_no_old,eps,strict=True))}
    results[mode]=result
(OUT/"diagnostic.json").write_text(json.dumps({"seed":SEEDS[0],"rows":results},indent=2)+"\n")
print(json.dumps(results))
