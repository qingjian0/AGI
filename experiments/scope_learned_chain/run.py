"""Compose frozen learned lexical roles and learned frame router, explicit control prior."""
import argparse
import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_quad import score
from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_factorized_memory.run import FactorizedNet, batch, frozen, harder
from experiments.scope_structural_generalization.run import (
    DECLARE,
    LOCAL,
    POP,
    PUSH,
    READ,
    UP,
    FrameRouter,
    exact,
)

OUT=Path(__file__).parent
THRESHOLD=.995


@dataclass
class Function:
    name: int
    children: list=field(default_factory=list)
    body: list=field(default_factory=list)
    declared_nonlocal: set=field(default_factory=set)


def compile_events(prompt, words, roles, keys, tail_call=False):
    """Generic learned roles; indentation, frame lifecycle and call semantics supplied.

    No literal identifier comparison or AST. Nearest cluster from learned
    normalized key; ambiguous key or malformed recognized line rejects.
    """
    byline={}
    for i,(w,r) in enumerate(zip(words,roles,strict=True)):
        if r==0:
            continue
        start=prompt.rfind(b"\n",0,w.start())+1
        byline.setdefault(start,[]).append((i,r,w.group()))
    if tail_call:
        # Explicit fixture grammar ablation: a tail return of a call was not
        # labeled as a call by the lexical learner. Supply that missing event
        # only, with the callee ID still determined by learned key geometry.
        all_lines={}
        for i,w in enumerate(words):
            if w.group()==b"\n":
                continue
            start=prompt.rfind(b"\n",0,w.start())+1
            all_lines.setdefault(start,[]).append((i,w.group()))
        for start,line in all_lines.items():
            if (start not in byline and len(line)==4 and line[0][1]==b"return"
                    and line[-2][1]==b"(" and line[-1][1]==b")"):
                byline[start]=[(line[1][0],3,line[1][1])]
    clusters=[]

    def name(i):
        match=[j for j,k in enumerate(clusters) if float(keys[i]@k)>=THRESHOLD]
        if len(match)>1:
            raise ValueError("ambiguous learned name")
        if match:
            return match[0]
        clusters.append(keys[i])
        return len(clusters)-1

    entry=None
    frames=[]
    for offset,line in sorted(byline.items()):
        first=prompt[offset:].split(b"\n",1)[0]
        depth=len(first)-len(first.lstrip(b" "))
        # Fixture grammar uses 4-space indents, not supplied relative roles.
        if depth%4:
            raise ValueError("invalid indentation")
        while frames and frames[-1][0]>=depth:
            frames.pop()
        kinds=[r for _,r,_ in line]
        if kinds==[1]:
            f=Function(name(line[0][0]))
            if frames:
                frames[-1][1].children.append(f)
            elif entry is None and depth==0:
                entry=f
            else:
                raise ValueError("multiple entry functions")
            frames.append((depth,f))
            continue
        if not frames:
            raise ValueError("unrecognized entry event")
        function=frames[-1][1]
        if depth!=frames[-1][0]+4:
            raise ValueError("nonlocal event indentation")
        if kinds==[2]:
            function.declared_nonlocal.add(name(line[0][0]))
        elif kinds==[4,5]:
            val=line[1][2]
            if not val.isdigit() or (len(val)>1 and val[0]==48):
                raise ValueError("invalid predicted literal")
            function.body.append(("write",name(line[0][0]),int(val)))
        elif kinds==[3]:
            function.body.append(("call",name(line[0][0])))
        elif kinds==[6,7]:
            function.body.append(("query",name(line[0][0]),name(line[1][0])))
        else:
            raise ValueError("unrecognized learned event roles")
    if entry is None:
        raise ValueError("no entry")
    events=[]
    values=[]
    maxdepth=0

    def visit(f,depth):
        nonlocal maxdepth
        maxdepth=max(maxdepth,depth)
        if depth>12:
            raise ValueError("unsupported recursive calls")
        local=set()
        for item in f.body:
            if item[0]=="write":
                n,v=item[1:]
                op=UP if n in f.declared_nonlocal else LOCAL if n in local else DECLARE
                if op==DECLARE:
                    local.add(n)
                events.append((op,n))
                values.append(v)
            elif item[0]=="call":
                target=[x for x in f.children if x.name==item[1]]
                if len(target)!=1:
                    raise ValueError("unresolved learned call")
                events.append((PUSH,0))
                done=visit(target[0],depth+1)
                if done:
                    return True
                events.append((POP,0))
            else:
                events.extend(((READ,item[1]),(READ,item[2])))
                return True
        return False

    if not visit(entry,0):
        raise ValueError("no reachable learned query")
    if not values or not clusters:
        raise ValueError("no literal state")
    return events,values,len(clusters),maxdepth+1


def result_pair(packet,model,hard):
    events,values,names,frames=packet
    if model is None:
        ids=exact(events,values)
    else:
        p=model(torch.tensor([events]),len(values),names,frames,hard=hard)
        ids=p.argmax(-1)[0].tolist()
        if p[0].sum(-1).min()<=0:
            return None
    return tuple(values[i] for i in ids)


def flat(pair):
    return b"" if pair is None else f"a={pair[0]}\nb={pair[1]}\na-b => ".encode()


def diagnostics(data,words,roles,keys,tail_call=False):
    packets=[]
    errors={}
    for p,w,r,k in zip(data,words,roles,keys,strict=True):
        try:
            packets.append(compile_events(p,w,r[:len(w)].argmax(-1).tolist(),k[:len(w)],tail_call=tail_call))
        except ValueError as e:
            packets.append(None)
            errors[str(e)]=errors.get(str(e),0)+1
    return packets,errors


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wrapper",action="store_true")
    parser.add_argument("--tail-call",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    bands={f:[(c.quad,c.operands) for s in SEEDS for c in build(s,f)] for f in FAMILIES}
    bands["pass_ood"]=[harder(c) for s in SEEDS for f in FAMILIES for c in build(s,f,8)]
    cell=frozen()
    rows=[]
    for seed in (1823,1831):
        root=OUT.parent
        lex=FactorizedNet()
        lp=root/"scope_factorized_memory"/f"{'wrapper_' if args.wrapper else ''}{seed}.npz"
        with np.load(lp) as w:
            lex.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        lex.eval()
        frame_models={}
        for enabled in (False,True):
            fp=root/"scope_structural_generalization"/f"{seed}_{int(enabled)}.npz"
            m=FrameRouter(enabled)
            with np.load(fp) as w:
                m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            m.eval()
            frame_models[f"learned_{int(enabled)}"]=m
        record={"seed":seed,"wrapper":args.wrapper,"tail_call_prior":args.tail_call,"lexical_sha256":hashlib.sha256(lp.read_bytes()).hexdigest(),
                "panels":{}}
        for f,cases in bands.items():
            prompts=[p for q,_ in cases for p in q.prompts]
            gold=[x for _,ps in cases for x in ps]
            packets=[];errors={}
            for i in range(0,len(prompts),32):
                data=prompts[i:i+32]
                x,mask,_,words=batch(data)
                roles,keys=lex(x,mask)
                pp,ee=diagnostics(data,words,roles,keys,tail_call=args.tail_call)
                packets.extend(pp)
                for k,v in ee.items():errors[k]=errors.get(k,0)+v
            results={}
            for name,model in (("explicit_stack",None),*frame_models.items()):
                pairs=[]
                for packet in packets:
                    try:
                        pair=None if packet is None else result_pair(packet,model,True)
                    except (AssertionError,StopIteration,KeyError,IndexError):
                        pair=None
                    pairs.append(pair)
                outputs=cell.generate([flat(p) for p in pairs],limit=16)
                ss=[score(q,outputs[4*i:4*i+4]) for i,(q,_) in enumerate(cases)]
                results[name]={"exact":sum(s["exact"] for s in ss),"strict":sum(s["strict"] for s in ss),
                               "pair_exact":sum(p is not None and p==g for p,g in zip(pairs,gold,strict=True)),
                               "nonempty":sum(bool(o) for o in outputs),"outputs":[o.decode() for o in outputs],
                               "operands":pairs}
            record["panels"][f]={"n":len(prompts),"quads":len(cases),
                                 "compiled":sum(p is not None for p in packets),"errors":errors,"arms":results}
            print(seed,f,record["panels"][f]["compiled"],{k:(v["exact"],v["strict"]) for k,v in results.items()},
                  flush=True)
        rows.append(record)
    evidence=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    suffix=("_wrapper" if args.wrapper else "")+("_tail" if args.tail_call else "")
    (OUT/f"evidence{suffix}.json.gz").write_bytes(evidence)
    for r in rows:
        for p in r["panels"].values():
            for a in p["arms"].values():
                a.pop("outputs");a.pop("operands")
    (OUT/f"results{suffix}.json").write_text(json.dumps({"frozen":True,"rows":rows,
        "evidence_sha256":hashlib.sha256(evidence).hexdigest()},indent=2)+"\n")


if __name__=="__main__":
    main()
