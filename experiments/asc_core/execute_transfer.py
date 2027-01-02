"""Replay joint seed 0. Execute only local-name edits of installed colorsys."""
import colorsys
import json
import random
from pathlib import Path
import numpy as np
from source_transfer import TRAIN, TEST, dataset, features, read, tasks


def evaluate():
    data = json.loads(Path('source-transfer.json').read_text())
    w,v = map(np.array, data['runs'][0]['weights'])
    seen = set()
    dataset(TRAIN,seen)
    rows = dataset(TEST,seen)
    hits = sum(int((np.tanh(x@w)@v).argmax()==y) for _,x,y in rows)
    assert hits == data['runs'][0]['joint']
    rng = random.Random(1087)
    checks = [(0.,0.,0.),(.3,.5,.8)]
    hidden = [tuple(rng.random() for _ in range(3)) for _ in range(256)]
    result = []
    for left,right,names,gold in tasks(read('colorsys')):
        name = left.split(b'(')[0].split()[1].decode()
        ref = getattr(colorsys,name)
        scores = np.tanh(np.array([features(left,right,n) for n in names])@w)@v
        order = sorted(range(len(names)),key=lambda i:-scores[i])
        def run(sequence, probes):
            for count,i in enumerate(sequence,1):
                ns = vars(colorsys).copy()
                exec(left+names[i]+right+b'\n',ns)
                fn = ns[name]
                if all(fn(*x)==ref(*x) for x in probes):
                    return count,int(all(fn(*x)==ref(*x) for x in hidden)),int(names[i]==gold)
            raise AssertionError(name)
        result.append([name,run(order,[]),run(order,checks[:1]),run(order,checks),
                       run(range(len(names)),checks)])
    return result


if __name__ == '__main__':
    rows = evaluate()
    print(json.dumps(dict(fields=['function','first','zero','two','alphabetical_two'],
        metrics=['attempts','held256','exact'],rows=rows,
        totals=np.array([r[1:] for r in rows]).sum(axis=0).tolist())))
