"""第54课。Python 3 + NumPy。无噪声，已知候选族，等先验。"""
import numpy as np
from collections import Counter
from random import Random
from math import log2
from statistics import mean
H = tuple(range(2,10)) + (float('inf'),)
pool = tuple(range(3,11))
def value(x,h,mode):
    extra = max(x-h,0)**2 if mode=='curve' else int(x>h)
    return x*x+extra

def entropy(x,possible,mode):
    counts = Counter(value(x,h,mode) for h in possible)
    n = len(possible)
    return sum(c/n*log2(n/c) for c in counts.values())

def trial(truth,mode,policy,seed,trace=False):
    rng = Random(seed)
    # 所有候选在初始32点的输出均为x²
    possible = list(H)
    remaining = list(pool)
    for step in range(1,len(pool)+1):
        if policy=='active':
            x = max(remaining,key=lambda x:entropy(x,possible,mode))
        elif policy=='random':
            x = rng.choice(remaining)
        else:
            x = remaining[0]
        remaining.remove(x)
        y = value(x,truth,mode)
        possible = [h for h in possible if value(x,h,mode)==y]
        if trace:
            print('x',x,'y',y,'remaining',possible)
        if not possible:
            return None
        if len(possible)==1:
            return step,possible[0]
    raise AssertionError('未能区分候选')

for mode in ('curve','step'):
    for h in H:
        assert all(value(x,h,mode)==x*x for x in np.linspace(-2,2,32))
    print(mode,'9 truths, queries 3..10, uniform prior')
    for policy in ('active','random','ascending'):
        runs = 1000 if policy=='random' else 1
        steps = []
        for h in H:
            for seed in range(runs):
                n,guess = trial(h,mode,policy,seed)
                assert guess==h
                steps.append(n)
        print(policy,'N',len(steps),'mean',round(mean(steps),4),
              'max',max(steps),'identified by 3',round(mean(n<=3 for n in steps),4))
    print('active trace h=2')
    trial(2,mode,'active',0,True)
print('out of family: step h=2.5')
n,g = trial(2.5,'step','active',0,True)
print('selected',g,'x=2.25 predicted',value(2.25,g,'step'),'actual',value(2.25,2.5,'step'))
