"""Frozen state-zero intervention, complete output replay and exact CPython ceiling."""
import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_quad import Quad, score
from experiments.causal_assignment_learning.run import SlotMemory, pack

OUT = Path(__file__).parent


class ZeroSlots(SlotMemory):
    def state(self,x,m):
        h,k,v=super().state(x,m)
        return h,torch.zeros_like(k),torch.zeros_like(v)


@torch.no_grad()
def margin(model,qs):
    prompts=[p for q in qs for p in q.prompts]
    x,m,_=pack([(p,b"") for p in prompts])
    h,k,v=model.state(x,m)
    token=torch.zeros(len(x),dtype=torch.long)
    probs=[]
    # Teacher-forced common prefix until first distinguishing byte only.
    # This is a separate diagnostic, never used for free generation.
    max_prefix=max(next(i for i,(a,b) in enumerate(zip(q.answers[0],q.answers[1],strict=False))
                        if a!=b) for q in qs)
    prefixes=[next(i for i,(a,b) in enumerate(zip(q.answers[0],q.answers[1],strict=False))
                   if a!=b) for q in qs]
    for at in range(max_prefix+1):
        logit,h=model.step(token,h,k,v)
        probs.append(logit.softmax(-1))
        token=torch.tensor([a[at] if at<len(a) else 0 for q in qs for a in q.answers])
    values=[]
    for i,(q,j) in enumerate(zip(qs,prefixes,strict=True)):
        p=probs[j][i*4:i*4+4]
        a,b=q.answers[0][j],q.answers[1][j]
        margin=((p[0,a]-p[0,b])-(p[1,a]-p[1,b])+(p[2,a]-p[2,b])-(p[3,a]-p[3,b]))/2
        r=((p[0]-p[1]).abs().sum()+(p[2]-p[3]).abs().sum())/4
        n=((p[0]-p[2]).abs().sum()+(p[1]-p[3]).abs().sum())/4
        values.append([float(margin),float(r),float(n)])
    return values


def main():
    torch.set_num_threads(1)
    report=[]
    rows=json.loads((OUT/"results.json").read_text())
    for row in rows:
        full=SlotMemory(row["recurrent"])
        zero=ZeroSlots(row["recurrent"])
        with np.load(OUT/row["checkpoint"],allow_pickle=False) as w:
            state={k:torch.tensor(w[k]) for k in w.files}
        full.load_state_dict(state)
        zero.load_state_dict(state)
        full.eval()
        zero.eval()
        out={}
        for name, rs in row["panels"].items():
            qs=[Quad(tuple(bytes.fromhex(p) for p in r["prompts"]),
                     tuple(bytes.fromhex(a) for a in r["references"])) for r in rs]
            prompts=[p for q in qs for p in q.prompts]
            old=[bytes.fromhex(o) for r in rs for o in r["outputs"]]
            got,ablated=[],[]
            for i in range(0,len(prompts),32):
                got.extend(full.free(prompts[i:i+32]))
                ablated.extend(zero.free(prompts[i:i+32]))
            assert got==old
            # Only the ceiling receives parsed assignments and expression.
            truth=[]
            for prompt in prompts:
                lines=prompt.decode().removesuffix(" => ").splitlines()
                ns={}
                exec(compile("\n".join(lines[:-1]),"<audit>","exec"),{"__builtins__":{}},ns)  # noqa: S102
                v=eval(compile(lines[-1],"<audit>","eval"),{"__builtins__":{}},ns)
                truth.append((str(v)+"\n").encode())
            exact=[score(q,truth[i*4:i*4+4]) for i,q in enumerate(qs)]
            assert all(x["strict"] for x in exact)
            out[name]=[dict(full_teacher=full_margin,zero_teacher=zero_margin,outputs=[o.hex() for o in ablated[i*4:i*4+4]],
                            **score(q,ablated[i*4:i*4+4])) for i,(q,full_margin,zero_margin) in enumerate(zip(qs,margin(full,qs),margin(zero,qs),strict=True))]
        report.append({"seed": row["seed"],"recurrent": row["recurrent"],"full_replay": True,
                           "exact_ceiling_quads": sum(map(len,out.values())),"panels": out})
        print(row["seed"],row["recurrent"],
              sum(r["strict"] for rs in out.values() for r in rs),flush=True)
    (OUT/"audit.json").write_text(json.dumps(report,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
