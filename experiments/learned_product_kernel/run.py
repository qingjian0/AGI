"""Three-seed local digit product -> long exact composition, scoped experiment."""
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.learned_product import DigitProduct, HardFrozenAddition, product_digits
from agi_ai.native_multioperation import SharedDecimalCell, parse

ROOT = Path(__file__).parent
SEEDS = (18101, 18121, 18133)
WIDTHS = (2, 4, 8, 16, 32, 64)
STEPS = 200
BATCH = 64


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decimal(rows, w):
    return torch.tensor([[int(c) for c in str(v).zfill(w)[::-1]] for v in rows])


def decode(rows):
    return [(''.join(map(str, row[::-1])).lstrip('0') or '0')+'\n' for row in rows.tolist()]


def panel():
    """Same multiset intervention: swap used a with unused c, then unused d/e."""
    rng = random.Random(193091)
    rows = []
    for w in WIDTHS:
        num = 0
        while num < 32:
            alphabet = rng.sample("0123456789", 4)
            def number(alphabet=alphabet, w=w):
                return int(rng.choice([c for c in alphabet if c != '0']) + ''.join(rng.choices(alphabet, k=w-1)))
            a,b,c,d,e = [number() for _ in range(5)]
            if len({a,b,c,d,e}) != 5 or a*b == c*b:
                continue
            answers = [str(a*b)+'\n', str(c*b)+'\n']
            if not all(set(x) & (set('0123456789') - set(alphabet)) for x in answers):
                continue
            variants = [(a,b,c,d,e),(c,b,a,d,e),(a,b,c,e,d),(c,b,a,e,d)]
            assert all(sorted(prompt(v))==sorted(prompt(variants[0])) for v in variants)
            rows.append([w, variants, [answers[0],answers[1],answers[0],answers[1]]])
            num += 1
    return rows


def prompt(vals):
    return (''.join(f'{name}={value}\n' for name,value in zip("abcde",vals,strict=True))
            +'a*b => ').encode()


def evaluate(table, adder, rows):
    outputs = []
    for w in WIDTHS:
        qs = [r for r in rows if r[0]==w]
        raw = [prompt(v) for _,vs,_ in qs for v in vs]
        pairs = [parse(p.replace(b"*",b"+"))[0] for p in raw]
        a = decimal([int(x) for x,_ in pairs],w)
        b = decimal([int(y) for _,y in pairs],w)
        out = decode(product_digits(a,b,table,adder))
        outputs.extend([out[i:i+4] for i in range(0,len(out),4)])
    result = {}
    for w in WIDTHS:
        items = [(out,ans) for (width,_,ans),out in zip(rows,outputs,strict=True) if width==w]
        result[str(w)] = {"exact":sum(sum(x==y for x,y in zip(out,ans,strict=True)) for out,ans in items),
                          "total":len(items)*4, "strict":sum(out==ans for out,ans in items),"quads":len(items)}
    return result,outputs


def load_adder(seed):
    m = SharedDecimalCell(anchored=True)
    p = ROOT.parent/'native_multioperation_cell'/f'{seed}_source_add.npz'
    with np.load(p) as w:
        m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    return m.eval(),p


def add_check(model,hard):
    rng = random.Random(889)
    a,b = [rng.randrange(10**32) for _ in range(128)],[rng.randrange(10**32) for _ in range(128)]
    prompts = [f'a={x}\nb={y}\na+b => '.encode() for x,y in zip(a,b,strict=True)]
    want = [f'{x+y}\n' for x,y in zip(a,b,strict=True)]
    soft = [s.decode() for s in model.generate(prompts)]
    pred = decode(hard(decimal(a,33),decimal(b,33)))
    return {"hard":sum(x==y for x,y in zip(pred,want,strict=True)),
            "soft":sum(x==y for x,y in zip(soft,want,strict=True)), "hard_soft_equal":pred==soft,
            "n":len(a)}


def main():
    torch.set_num_threads(1)
    cases = panel()
    summaries, raw = [], []
    for seed in SEEDS:
        torch.manual_seed(seed+17)
        net = DigitProduct()
        initial = net.table.detach().argmax(-1)
        rng = random.Random(seed+1989)
        opt = torch.optim.AdamW(net.parameters(),lr=.15)
        for _ in range(STEPS):
            batch = [(rng.randrange(10),rng.randrange(10)) for _ in range(BATCH)]
            x = torch.tensor(batch)
            y = torch.tensor([((a*b)%10,(a*b)//10) for a,b in batch])
            loss = net.objective(x,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        path = ROOT/f'{seed}.npz'
        np.savez_compressed(path,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
        table = net.table.detach().argmax(-1)
        exact = torch.tensor([[( (a*b)%10,(a*b)//10) for b in range(10)] for a in range(10)])
        digits_correct = int((table==exact).all(-1).sum())
        model,source = load_adder(seed)
        source_before = {k:v.clone() for k,v in model.state_dict().items()}
        hard = HardFrozenAddition(model)
        torch.manual_seed(seed+77)
        random_adder = SharedDecimalCell(anchored=True)
        controls = {"learned_product_learned_add":(table,hard),
                    "learned_product_random_add":(table,HardFrozenAddition(random_adder)),
                    "learned_product_reset_add":(table,HardFrozenAddition(model,recurrent=False)),
                    "untrained_product_learned_add":(initial,hard),
                    "given_digit_table_learned_add":(exact,hard)}
        metrics, evidence = {}, {}
        for arm,(t,adder) in controls.items():
            metrics[arm],evidence[arm] = evaluate(t,adder,cases)
        frozen = all(torch.equal(v,source_before[k]) for k,v in model.state_dict().items())
        row = {"seed":seed,"steps":STEPS,"exposures":STEPS*BATCH,"trainable":net.table.numel(),
               "loss":float(loss.detach()),"digit_pairs_correct":digits_correct,"weight_sha256":digest(path),
               "source_sha256":digest(source),"source_frozen_equal":frozen,"add_retention":add_check(model,hard),
               "metrics":metrics}
        assert frozen
        summaries.append(row)
        raw.append(evidence)
        print(seed,digits_correct,row['add_retention'],metrics,flush=True)
    data = gzip.compress(json.dumps({"cases":cases,"outputs":raw},separators=(',',':')).encode(),mtime=0)
    (ROOT/'evidence.json.gz').write_bytes(data)
    (ROOT/'results.json').write_text(json.dumps({"rows":summaries,"raw_sha256":hashlib.sha256(data).hexdigest()},indent=2)+'\n')


if __name__ == '__main__':
    main()
