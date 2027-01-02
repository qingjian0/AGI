"""Explicit longest-prefix/suffix lookup on training source, no neural claims."""
import json
import random
from collections import Counter
from pathlib import Path

from agi_ai.sequence_data import TRAIN, SequenceData
from experiments.continual_execution.run import OPS, make_groups
from experiments.longer_real_training.run import independent_code

OUT=Path(__file__).parent


def lookup(docs, prefix, suffix=None):
    # Short context matching, vote over exact 12-byte completions.
    for n in (16,8,4,2,1):
        candidates=Counter()
        for doc in docs:
            at=0
            needle=prefix[-n:]
            while True:
                i=doc.find(needle,at)
                if i<0:
                    break
                at=i+1
                end=i+n+12
                if end>len(doc):
                    continue
                if suffix is not None and doc[end:end+n]!=suffix[:n]:
                    continue
                candidates[doc[i+n:end]]+=1
        if candidates:
            return candidates.most_common(1)[0][0]
    return b""


def main():
    data=SequenceData(1301)
    code,_=independent_code(data)
    rng=random.Random(9137)
    result={"causal":{"exact":0,"correct":0,"abstain":0},
            "ordered":{"exact":0,"correct":0,"abstain":0}}
    docs=[data.docs[n] for n in TRAIN]
    for row in code[0].tolist():
        start=rng.randrange(24,65)
        prefix,target,suffix=bytes(row[:start]),bytes(row[start:start+12]),bytes(row[start+12:])
        shuffled=list(suffix)
        rng.shuffle(shuffled)
        for mode, metrics in result.items():
            answer=lookup(docs,prefix,suffix if mode=="ordered" else None)
            metrics["exact"]+=answer==target
            metrics["correct"]+=sum(a==b for a,b in zip(answer,target))
            metrics["abstain"]+=not answer
    (OUT/"baseline.json").write_text(json.dumps({"n":len(code[0]),"bytes":len(code[0])*12,
                                               "lookup":result},indent=2)+"\n")
    print(result)
    held={"same":make_groups(13001,8), "long":make_groups(13002,8,100,1000),
          "style":make_groups(13003,8,100,1000,style=1)}
    forbidden={r[1] for gs in held.values() for g in gs for r in g}
    all_scores={}
    for seed in (1301,1303):
        train=[r for g in make_groups(seed,48,forbidden=forbidden) for r in g]
        scores={}
        for key,groups in held.items():
            hits={"nearest":[],"interpreter":[]}
            for name,_,answer,a,b in (r for g in groups for r in g):
                near=min((r for r in train if r[0]==name),
                         key=lambda r:abs(a-r[3])+abs(b-r[4]))
                hits["nearest"].append(near[2]==answer)
                hits["interpreter"].append(f"{OPS[name](a,b)}\n".encode()==answer)
            scores[key]={m:{"exact":sum(h),"n":len(h),"all_four":sum(
                all(h[i:i+4]) for i in range(0,len(h),4))} for m,h in hits.items()}
        all_scores[str(seed)]=scores
    (OUT/"numeric_baseline.json").write_text(json.dumps(all_scores,indent=2)+"\n")
    print(all_scores)


if __name__=="__main__":
    main()
