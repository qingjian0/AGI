"""Compare positional and parsed variable bindings on generated Python."""
import ast,csv
from pathlib import Path
import numpy as np

def evaluate(source):
    env={}
    def value(n):
        if isinstance(n,ast.Constant) and type(n.value)==int: return n.value
        if isinstance(n,ast.Name): return env[n.id]
        if isinstance(n,ast.BinOp):
            a,b=value(n.left),value(n.right)
            if isinstance(n.op,ast.Add): return a+b
            if isinstance(n.op,ast.Sub): return a-b
        raise ValueError(type(n))
    for n in ast.parse(source).body:
        if isinstance(n,ast.Assign): env[n.targets[0].id]=value(n.value)
        else: return value(n.value.args[0])
    raise ValueError('missing output')

with open(Path(__file__).with_name('results.csv'),'w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['condition','tasks','position_accuracy','binding_accuracy'])
    for mode in ('original','rename','reorder','both'):
        rng=np.random.default_rng(100100)
        hits=0; correct=0
        for _ in range(2000):
            vals=rng.integers(0,10,size=3).tolist()
            names=['a','b','c'] if mode in ('original','reorder') else rng.choice(list('uvwxyz'),3,replace=False).tolist()
            order=rng.permutation(3) if mode in ('reorder','both') else range(3)
            lines=[f'{names[j]} = {vals[j]}' for j in order]
            src='\n'.join(lines+[f'print({names[0]} - {names[1]} + {names[2]})'])
            truth=vals[0]-vals[1]+vals[2]
            # Position baseline reads values in assignment order and assumes a,b,c.
            ordered=[node.value.value for node in ast.parse(src).body if isinstance(node,ast.Assign)]
            correct+=evaluate(src)==truth
            hits+=int(ordered[0]-ordered[1]+ordered[2]==truth)
        w.writerow([mode,2000,hits/2000,correct/2000])
