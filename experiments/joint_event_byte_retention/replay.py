"""Reload all six weights, verify raw scope outputs and held metric counts."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.sequence_data import TRAIN, SequenceData
from experiments.joint_event_byte_retention.run import (
    SEEDS,
    EventSequence,
    assess,
    code_batches,
    lexical,
)
from experiments.scope_acceptance.fixtures import build
from experiments.unified_sequence.run import TASKS

OUT=Path(__file__).parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    panels={f:[c.quad for c in build(193001,f,8)] for f in ('siblings','dispatch','shadow','deep')}
    replay=[]
    for seed in ([args.seed] if args.seed else SEEDS):
        data=SequenceData(seed)
        _,held=code_batches(data,seed+18)
        old={t:data.batch(t,split='held',batch_size=16,rng=random.Random(19500+i)) for i,t in enumerate(TASKS)}
        rows=json.loads((OUT/f'results_{seed}.json').read_text())
        assert len(rows)==3 and len({r['train_sha'] for r in rows})==1
        majority=np.bincount(np.concatenate([lexical(data.docs[n]) for n in TRAIN])).argmax()
        majority_accuracy={k:int((v[2]==int(majority)).sum()) for k,v in held.items()}
        for row in rows:
            path=OUT/f'{seed}_{row["arm"]}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['weight_sha']
            model=EventSequence()
            with np.load(path) as z:
                model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
            result=assess(model,held,old,panels)
            assert result==row['final'],(seed,row['arm'])
            with torch.no_grad():
                model.decode_event.weight.zero_()
            model.eval()
            with torch.no_grad():
                no_bridge={k:float(torch.nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten()))/math.log(2)
                           for k,(x,y,e) in held.items()}
            replay.append({'seed':seed,'arm':row['arm'],'exact_metrics_and_outputs':True,
                           'majority_event_correct':majority_accuracy,'no_bridge_code_bpb':no_bridge})
            print(seed,row['arm'],'exact replay',flush=True)
    (OUT/f'replay_{args.seed or "all"}.json').write_text(json.dumps(replay,indent=2)+'\n')


if __name__=='__main__':
    main()
