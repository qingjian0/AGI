"""Fresh byte-case and indentation stress, same frozen modules."""
import gzip
import json
import re

from agi_ai.causal_quad import Quad
from experiments.learned_frame_boundary.run import Gate, transform
from experiments.scope_acceptance.fixtures import FAMILIES, build
from experiments.scope_factorized_memory.run import FactorizedNet, frozen
from experiments.scope_joint_event_chain.run import OUT, evaluate, load
from experiments.scope_structural_generalization.run import FrameRouter

KEYWORDS={b"def",b"return",b"nonlocal",b"result"}


def data():
    out=[]
    for f in FAMILIES:
        for seed in (19931,19949):
            for c in build(seed,f,8):
                prompts=tuple(transform(re.sub(rb"[a-z]+",lambda m:m.group() if m.group() in KEYWORDS else m.group().upper(),p),"variable") for p in c.quad.prompts)
                q=Quad(prompts,c.quad.answers)
                for p,a in zip(q.prompts,q.answers,strict=True):
                    ns={"__builtins__":{}}
                    # Only byte-case transformed generated sources.
                    exec(compile(p,"<generated-upper>","exec"),ns,ns)  # noqa: S102
                    assert (str(ns["result"])+"\n").encode()==a
                out.append((q,c.operands))
    return out


def main():
    import torch
    torch.set_num_threads(1)
    ar=frozen();cases=data();rows=[]
    for seed in (1823,1831):
        root=OUT.parent
        g=load(Gate(True),root/"learned_frame_boundary"/f"{seed}_1.npz")
        l=load(FactorizedNet(),root/"learned_call_event"/f"{seed}_1.npz")
        fr=load(FrameRouter(True),root/"scope_structural_generalization"/f"{seed}_1.npz")
        result={a:evaluate(cases,gate,l,fr,ar,a) for a,gate in (("oracle_new",None),("joint_learned",g))}
        print(seed,{k:(v["exact"],v["strict"]) for k,v in result.items()},flush=True)
        rows.append({"seed":seed,"arms":result})
    (OUT/"uppercase.json.gz").write_bytes(gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0))
    for row in rows:
        for a in row["arms"].values():
            a.pop("outputs");a.pop("pairs")
    (OUT/"uppercase_summary.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
