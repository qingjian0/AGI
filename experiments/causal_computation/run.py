"""From-scratch matched recurrence vs reset, final-answer-only digit learning."""
import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_computation import DecimalTransducer, digit_tensor, operands
from agi_ai.causal_quad import Quad, score
from experiments.causal_dependency.run import build

OUT = Path(__file__).parent
SEEDS = (1583, 1597, 1601)


def labels(pairs, width):
    # Offline final signed answer labels; no borrow/digit transition traces.
    diffs = [int(a)-int(b) for a, b in pairs]
    diffs += [-d for d in diffs]
    digits = [[int(c) for c in str(d % 10**width).zfill(width)[::-1]] for d in diffs]
    return torch.tensor(digits), torch.tensor([int(d < 0) for d in diffs])


def long_quad(rng, digits):
    # Fixed causal/nuisance intervention; every answer exact CPython arithmetic.
    def numbers():
        v = set()
        while len(v) < 4:
            v.add(rng.randrange(10**(digits-1), 10**digits))
        r = sorted(v)
        rng.shuffle(r)
        return r
    values = numbers()
    names = ("renamed_left", "renamed_right", "nuisance0", "nuisance1")
    order = rng.sample(range(4), 4)
    stale = numbers()
    prompts, answers = [], []
    for c, n in ((False,False),(True,False),(False,True),(True,True)):
        v = values.copy()
        if c:
            v[0], v[1] = v[1], v[0]
        if n:
            v[2], v[3] = v[3], v[2]
        p = b''.join(f'{names[i]} = {stale[i]}\n'.encode() for i in order)
        p += b''.join(f'{names[i]}={v[i]}\n'.encode() for i in reversed(order))
        p += b'renamed_left\t- renamed_right => '
        prompts.append(p)
        answers.append(f'{v[0]-v[1]}\n'.encode())
    return Quad(tuple(prompts), tuple(answers))


def pair_key(a,b):
    return tuple(sorted((int(a),int(b))))


def data(steps, batch, seed, blocked):
    rng = random.Random(seed)
    for _ in range(steps):
        width = 2
        rows = []
        while len(rows) < batch:
            a,b = rng.randrange(10**width),rng.randrange(10**width)
            if tuple(sorted((a,b))) in blocked:
                continue
            rows.append((str(a).encode(),str(b).encode()))
        yield rows,width


def panels():
    # Reuse frozen strict *noncopy* causal panels of prior batch. New lengthy
    # test sets change formatting, names, overwrites and length jointly.
    result = {p: [q for s in (1481,1483,1487) for q in build(s,'sub',p)]
              for p in ('short','renamed','overwritten')}
    for width in (3,6,12,32):
        rng = random.Random(8391+width)
        result[f'long{width}'] = [long_quad(rng,width) for _ in range(64)]
    # CPython prior benchmark cap 16; long panels explicitly use 64 cap.
    return result


def evaluate(model, held):
    out = {}
    for name, quads in held.items():
        cap = 64 if name.startswith('long') else 16
        flat = [p for q in quads for p in q.prompts]
        generated = model.generate(flat,limit=cap)
        evidence = []
        for i,q in enumerate(quads):
            pred = generated[i*4:i*4+4]
            evidence.append(dict(prompt_hex=[p.hex() for p in q.prompts],
                                 answer_hex=[a.hex() for a in q.answers],
                                 output_hex=[o.hex() for o in pred],
                                 **score(q,pred,max_bytes=cap)))
        # Explicit arithmetic oracle, not included in the neural model.
        oracle = sum((str(int(a)-int(b))+'\n').encode()==y
                     for q in quads for p,y in zip(q.prompts,q.answers,strict=True)
                     for a,b in (operands(p),))
        out[name] = {"n": len(flat),"quads": len(quads),"oracle": oracle, "cap": cap,
                         "exact": sum(r['exact'] for r in evidence),
                         "strict": sum(r['strict'] for r in evidence),
                         "nuisance_unchanged": sum(r['nuisance_output_unchanged'] for r in evidence),
                         "causal_changed": sum(r['causal_output_changed'] for r in evidence),
                         "records": evidence}
    return out


def write_results(results, name):
    # Keep raw evidence compressed and the concise report independently readable.
    raw = json.dumps(results, separators=(',',':')).encode() + b'\n'
    (OUT/f'{name}_evidence.json.gz').write_bytes(gzip.compress(raw, mtime=0))
    summary = {**results, 'rows': [
        {**r, 'panels': {k: {a: b for a,b in p.items() if a != 'records'}
                          for k,p in r['panels'].items()}} for r in results['rows']]}
    summary['evidence_sha256'] = hashlib.sha256((OUT/f'{name}_evidence.json.gz').read_bytes()).hexdigest()
    (OUT/f'{name}.json').write_text(json.dumps(summary, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--initial-only',action='store_true')
    p.add_argument('--anchor-only',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    held = panels()
    blocked = {pair_key(*operands(p)) for quads in held.values() for q in quads for p in q.prompts}
    results = {"steps": args.steps,"batch": args.batch,"excluded_operand_pairs": len(blocked),"rows": []}
    for seed in SEEDS:
        batches = list(data(args.steps,args.batch,seed,blocked))
        train_pairs = {pair_key(a,b) for batch,_ in batches for a,b in batch}
        assert train_pairs.isdisjoint(blocked)
        blob = json.dumps([[[(a.decode(),b.decode()) for a,b in batch],width]
                           for batch,width in batches]).encode()
        arms = [(r, t) for t in (False, True) for r in (False, True)
                if (not args.initial_only or not t) and (not args.anchor_only or t)]
        for recurrent, anchor in arms:
            torch.manual_seed(seed)
            model = DecimalTransducer(recurrent, terminal_anchor=anchor)
            opt = torch.optim.AdamW(model.parameters(),lr=.03)
            for batch,width in batches:
                x = digit_tensor(batch,width)
                y,s = labels(batch,width)
                opt.zero_grad(set_to_none=True)
                loss=model.objective(x,y,s)
                loss.backward()
                opt.step()
            suffix = '_anchor' if anchor else ''
            path = OUT/f'{seed}_{int(recurrent)}{suffix}.npz'
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row = {"seed": seed,"recurrent": recurrent,"terminal_anchor": anchor,"updates": args.steps,
                       "params": sum(v.numel() for v in model.parameters()),
                       "unique_train_pairs": len(train_pairs),"train_sha256": hashlib.sha256(blob).hexdigest(),
                       "weight_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "last_loss": float(loss.detach()),"panels": evaluate(model,held)}
            results['rows'].append(row)
            print(seed,recurrent,anchor,row['last_loss'],[(k,(v['exact'],v['strict']))
                  for k,v in row['panels'].items()],flush=True)
            write_results(results, 'anchor' if args.anchor_only else 'initial' if args.initial_only else 'results')

if __name__=='__main__':
    main()
