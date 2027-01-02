"""Replay all checkpoints and audit learned transition rules and edge lengths."""
import gzip
import hashlib
import json
import random

import numpy as np
import torch

from agi_ai.causal_computation import DecimalTransducer
from experiments.causal_computation.run import OUT, evaluate, panels


def stress_rows():
    rng = random.Random(27183)
    pairs = []
    for width in (1,2,3,12,32,64):
        pairs += [(10**(width-1),1),(1,10**(width-1)),(0,10**(width-1)),
                  (10**(width-1),0),(10**width-1,10**width-1),(0,0)]
        for _ in range(32):
            # Different operand lengths, not present in long equal-width quads.
            smaller = rng.randrange(0,10**rng.randint(1,width))
            large = rng.randrange(10**(width-1),10**width)
            pairs += [(smaller,large),(large,smaller)]
    prompts = [f'left={a}\nright={b}\nleft-right => '.encode() for a,b in pairs]
    expected = [f'{a-b}\n'.encode() for a,b in pairs]
    return prompts,expected


@torch.no_grad()
def hard_table(model):
    kernel=model.transition.softmax(-1).reshape(10,10,2,10,2)
    correct = [0,0]
    for a in range(10):
        for b in range(10):
            for s in (0,1):
                target = a-b-s
                # Analytic state assignment is a diagnostic ONLY.
                expected = (target % 10)*2 + int(target < 0)
                predicted = int(kernel[a,b,s].flatten().argmax())
                correct[s] += int(predicted==expected)
    return correct


def main():
    torch.set_num_threads(1)
    held=panels()
    prompts,expected=stress_rows()
    report=[]
    for name in ('initial','anchor'):
        payload=(OUT/f'{name}_evidence.json.gz').read_bytes()
        summary=json.loads((OUT/f'{name}.json').read_text())
        assert hashlib.sha256(payload).hexdigest()==summary['evidence_sha256']
        evidence=json.loads(gzip.decompress(payload))
        for row in evidence['rows']:
            suffix='_anchor' if row['terminal_anchor'] else ''
            path=OUT/f"{row['seed']}_{int(row['recurrent'])}{suffix}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['weight_sha256']
            model=DecimalTransducer(row['recurrent'])
            with np.load(path,allow_pickle=False) as w:
                model.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
            assert evaluate(model,held)==row['panels']
            prediction=model.generate(prompts,limit=66)
            correct=sum(a==b for a,b in zip(prediction,expected,strict=True))
            table=hard_table(model)
            report.append({'seed':row['seed'],'recurrent':row['recurrent'],
                           'terminal_anchor':row['terminal_anchor'],
                           'exact_replay':True,'stress_exact':correct,'stress_n':len(expected),
                           'state0_correct_of100':table[0],'state1_correct_of100':table[1],
                           'stress_output_hex':[p.hex() for p in prediction]})
            print(row['seed'],row['recurrent'],row['terminal_anchor'],correct,len(expected),table,flush=True)
    raw = json.dumps({'prompts_hex':[p.hex() for p in prompts],
        'expected_hex':[p.hex() for p in expected],'rows':report},separators=(',',':')).encode()+b'\n'
    path = OUT/'verify_evidence.json.gz'
    path.write_bytes(gzip.compress(raw,mtime=0))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = {'evidence_sha256':digest,'rows':[
        {k:v for k,v in row.items() if k!='stress_output_hex'} for row in report]}
    (OUT/'verify.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
