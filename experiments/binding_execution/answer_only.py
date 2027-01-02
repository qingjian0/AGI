"""PYTHONPATH=.:src python -m experiments.binding_execution.answer_only
Finite program induction. No byte labels, pointer labels or prior weights.
Given: lexical classes, alternating bindings, infix grammar, integer primitives.
"""
import itertools
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .byte_roles import layout
from .run import build, score

GLYPHS=(b'+',b'-',b'*')
# All 13 weak orders over three operators. Equal priority associates left.
ORDERS=[p for p in itertools.product(range(3),repeat=3) if set(p)==set(range(max(p)+1))]
BANK=list(itertools.product(range(2),(-1,0,1),range(2),itertools.permutations(range(3)),ORDERS))


def lex(p):
    return re.findall(rb'[a-z]+|[0-9]+|[+*-]',p)


def run(tokens,h):
    latest,offset,reverse,mapping,priority=h
    memory={}
    i=0
    while i+1<len(tokens) and tokens[i+1].isdigit():
        key=tokens[i+2*offset] if i+2*offset>=0 else tokens[-1]
        if latest or key not in memory:
            memory[key]=int(tokens[i+1])
        i+=2
    stack=[]
    ops=[]
    def reduce_one():
        b,a=stack.pop(),stack.pop()
        if reverse:
            a,b=b,a
        op=ops.pop()
        stack.append((a+b,a-b,a*b)[op])
    try:
        for j in range(i,len(tokens)):
            if (j-i)%2==0:
                stack.append(memory[tokens[j]])
            else:
                op=mapping[GLYPHS.index(tokens[j])]
                while ops and priority[ops[-1]]>=priority[op]:
                    reduce_one()
                ops.append(op)
        while ops:
            reduce_one()
        return stack[0] if len(stack)==1 else None
    except (IndexError,KeyError,ValueError):
        return None


def filter_answers(bank,p,y):
    t=lex(p)
    return [h for h in bank if run(t,h)==y]


def generate(r,mapping,n,overwrite=True):
    names=r.sample([b'q',b'qq',b'qqq',b'z',b'rs',b'tt'],4)
    lines=[]
    env={}
    for _ in range(2 if overwrite else 1):
        r.shuffle(names)
        for k in names:
            env[k]=r.randint(2,19)
            lines.append(k+b' = '+str(env[k]).encode()+b'\n')
    expr=r.choice(names)
    for _ in range(n):
        expr+=r.choice(GLYPHS)+r.choice(names)
    # Only internally generated variable names and three binary operators.
    source=expr.translate(bytes.maketrans(b'+-*',bytes(b'+-*'[i] for i in mapping)))
    return b''.join(lines)+expr+b' => ',source,env


def oracle(case):
    return eval(case[1],{'__builtins__':{}},{k.decode():v for k,v in case[2].items()})


def acquire(bank,pool,active):
    left=pool.copy()
    history=[len(bank)]
    for _ in range(4):
        if active:
            def diversity(case, bank=bank):
                t=lex(case[0])
                return -sum(v*v for v in Counter(run(t,h) for h in bank).values())
            case=max(left,key=diversity)
        else:
            case=left[0]
        left.remove(case)
        bank=filter_answers(bank,case[0],oracle(case))
        assert bank
        history.append(len(bank))
    return bank,history


def worker(seed):
    r=random.Random(seed)
    out={}
    for regime,mapping in [('plain',(0,1,2)),('coded',r.choice(list(itertools.permutations(range(3)))[1:]))]:
        bank=BANK.copy()
        r.shuffle(bank)
        for f in ('sub','square_add'):
            for q in build(700000+seed*10+int(f=='sub'),f,'short',8):
                p=q.prompts[0].translate(bytes.maketrans(bytes(b'+-*'[i] for i in mapping),b'+-*'))
                bank=filter_answers(bank,p,int(q.answers[0]))
        assert bank
        pool=[generate(r,mapping,r.randint(1,3),i%3==0) for i in range(64)]
        balanced=[]
        br=random.Random(seed+80000)
        for j in range(64):
            p,_,env=generate(br,mapping,2,True)
            a,b,c=br.sample(list(env),3)
            expr=a+bytes([b'+-*'[j%3]])+b+bytes([b'+-*'[(j//3)%3]])+c
            src=expr.translate(bytes.maketrans(b'+-*',bytes(b'+-*'[i] for i in mapping)))
            balanced.append((p.rsplit(b'\n',1)[0]+b'\n'+expr+b' => ',src,env))
        test=[generate(r,mapping,r.randint(3,6)) for _ in range(512)]
        expected=[oracle(c) for c in test]
        tokens=[lex(c[0]) for c in test]
        modes={'passive':(bank,[len(bank)]),'random':acquire(bank,pool,False),
               'active':acquire(bank,pool,True),'balanced':acquire(bank,balanced,True),
               'balanced_random':acquire(bank,br.sample(balanced,64),False)}
        record={}
        for mode,(survivors,history) in modes.items():
            pred=[run(t,survivors[0]) for t in tokens]
            correct=sum(a==b for a,b in zip(pred,expected))
            worst=min(sum(run(t,h)==y for t,y in zip(tokens,expected)) for h in survivors)
            record[mode]={'worst': worst,'history': history,'correct': correct,'chosen': survivors[0],
                              'remaining': [h[-1] for h in survivors]}
        out[regime]=record
        if regime=='plain':
            # Independent old-task regression with unseen names and layouts.
            totals=[0]*len(modes)
            for f in ('sub','square_add'):
                for j,panel in enumerate(('short','renamed','overwritten','prefix','unseen','compact','wide','longgap','tabs')):
                    for raw in build(9000000+seed*30+j+10*int(f=='sub'),f,panel if j<3 else 'overwritten',16):
                        q=layout(raw,panel)
                        ts=list(map(lex,q.prompts))
                        for index,(survivors,_) in enumerate(modes.values()):
                            outputs=[f'{run(t,survivors[0])}\n'.encode() for t in ts]
                            totals[index]+=score(q,outputs)['strict']
            out['strict']=totals
    return dict(seed=seed,**out)


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(worker,range(5101,5133)))
    for name in ('plain','coded'):
        for mode in ('passive','random','active','balanced','balanced_random'):
            print(name,mode,sum(row[name][mode]['correct'] for row in rows),
                  Counter(row[name][mode]['history'][-1] for row in rows))
    print([sum(r['strict'][i] for r in rows) for i in range(5)])
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows))
