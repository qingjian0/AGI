"""Python 3 standard library. Byte program induction and macro transfer."""
import random,json,statistics,collections
ops=[lambda x:(2*x%256)+(x>>7),lambda x:x^1,lambda x:x^(x>>1),lambda x:((x&85)<<1)|((x&170)>>1)]
def table(p):
    a=bytes(range(256))
    for i in p:a=a.translate(base[i])
    return a
base=[bytes(map(f,range(256))) for f in ops]
atoms=[(i,) for i in range(4)]
def library(actions,limit):
    seen={table(()):()}
    paths=[(table(()),())]
    trans=[(p,table(p)) for p in actions]
    count=0
    for x,s in paths:
        for p,t in trans:
            count+=1
            y=x.translate(t)
            if y not in seen:
                seen[y]=s+p
                paths.append((y,s+p))
            if count==limit:return list(seen.items()),count
    return list(seen.items()),count
pool,_=library(atoms,90000)
def chunks(p):return [p[i:i+3] for i in range(len(p)-2)]
def run(seed):
    r=random.Random(seed)
    # Task generator biases training and related tests toward one hidden motif.
    motif=r.choice(sorted(set(c for _,p in pool if len(p)==5 for c in chunks(p))))
    train=r.sample([p for _,p in pool if len(p) in (5,6) and motif in chunks(p)],24)
    counts=collections.Counter(c for p in train for c in chunks(p))
    macro=counts.most_common(1)[0][0]
    alt=r.choice(sorted({p for _,p in pool if len(p)==3}-{macro}))
    tests={}
    for group in ['related','uniform','unrelated']:
        population=[y for y,p in pool if len(p)==8 and (group=='uniform' or (motif in chunks(p))==(group=='related'))]
        tests[group]=[(y,bytes(r.sample(range(256),12))) for y in r.sample(population,120)]
    out={}
    for budget in (6000,15000):
      for name,actions in [('base',atoms),('reuse',[macro]+atoms),('random',[alt]+atoms)]:
        name=str(budget)+"_"+name
        lib,n=library(actions,budget)
        for group,cases in tests.items():
            scores=[]
            for target,inputs in cases:
                goal=inputs.translate(target)
                # Check examples only. Entire mapping used solely for evaluation.
                for rank,(y,p) in enumerate(lib,1):
                    if inputs.translate(y)==goal:
                        scores.append([int(y==target),rank,len(p),int(y!=target)])
                        break
                else:scores.append([0,len(lib),0,0])
            out[name+'_'+group]=[sum(c)/len(scores) for c in zip(*scores)]
        out[name+'_unique']=len(lib)
    return dict(seed=seed,motif=motif,macro=macro,control=alt,frequency=counts[macro],results=out)
raw=[run(i) for i in range(10)]
mean={k:([statistics.mean(c) for c in zip(*(d['results'][k] for d in raw))] if not k.endswith('unique') else statistics.mean(d['results'][k] for d in raw)) for k in raw[0]['results']}
print(mean,sum(d['macro']==d['motif'] for d in raw))
with open('native_cognition_192_results.json','w') as f:json.dump(dict(columns=['exact','candidate_checks','expanded_steps_per_task_zero_if_unsolved','false_match'],mean=mean,raw=raw),f,indent=2)
