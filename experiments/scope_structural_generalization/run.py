"""Learn shared frame-routing updates on structured scope events, not Python."""
import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_computation import DecimalTransducer
from agi_ai.causal_quad import Quad, score

HERE = Path(__file__).parent
SEEDS = (1811, 1823, 1831)
EVAL_SEEDS = (99181, 99191)
DECLARE, PUSH, POP, LOCAL, UP, READ = range(6)
PANELS = ((1, 4), (2, 4), (4, 8), (8, 16))


def plan(rng, depth, names, strict=False, width=2):
    """Grammar supplies event kind, frame boundaries, variable and literal IDs."""
    n = names
    target = rng.sample(range(n), 2)
    nuisance = rng.sample([i for i in range(n) if i not in target], 2)
    prefix = [(DECLARE, j) for j in rng.sample(range(n), n)]
    for _ in range(depth - 1):
        prefix.append((PUSH, 0))
        prefix.extend((DECLARE, v) for v in rng.sample(range(n), 2))
        # Same operation across every counterfactual; it may alter target.
        prefix.append((LOCAL, prefix[-1][1]))
    prefix.append((PUSH, 0))
    prefix.extend((DECLARE, v) for v in target)
    prefix.extend((DECLARE, v) for v in nuisance)
    # Two interventions swap LOCAL/UP assignments and nuisance values.
    events = prefix + [(UP, target[0]), (LOCAL, target[1]),
                       (LOCAL, nuisance[0]), (LOCAL, nuisance[1]),
                       (POP, 0), (READ, target[0]), (READ, target[1])]
    literal_count = sum(k in (DECLARE, LOCAL, UP) for k, _ in events)
    alphabet = list("0123456789")
    if strict:
        alphabet = rng.sample(alphabet, 4)
    values = []
    while len(values) < literal_count:
        v = int(rng.choice([a for a in alphabet if a != "0"]) +
                "".join(rng.choices(alphabet, k=width - 1)))
        if v not in values:
            values.append(v)
        if width <= 2 and literal_count > 9 and not strict and len(values) < literal_count:
            # Train literal slots are unique even when decimal values repeat.
            values.extend(rng.randrange(10, 100) for _ in range(literal_count-len(values)))
    return events, values


def variants(events, values):
    out = []
    for swap_scope, swap_noise in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ops = list(events)
        vals = list(values)
        if swap_scope:
            ops[-7] = (LOCAL, ops[-7][1])
            ops[-6] = (UP, ops[-6][1])
        if swap_noise:
            vals[-2], vals[-1] = vals[-1], vals[-2]
        out.append((ops, vals))
    return out


def exact(events, values):
    """Strong supplied-grammar stack oracle, separate from candidate."""
    frames = [{}]
    labels = []
    i = 0
    for op, name in events:
        if op == PUSH:
            frames.append({})
        elif op == POP:
            frames.pop()
        elif op in (DECLARE, LOCAL):
            frames[-1][name] = i
            i += 1
        elif op == UP:
            dest = next(f for f in frames[-2::-1] if name in f)
            dest[name] = i
            i += 1
        elif op == READ:
            labels.append(next(f[name] for f in frames[::-1] if name in f))
    assert i == len(values) and len(labels) == 2
    return labels


def tensor_batch(rows, names, depth):
    batch = len(rows)
    event = torch.tensor([r[0] for r in rows], dtype=torch.long)
    labels = torch.tensor([exact(*r) for r in rows], dtype=torch.long)
    return event, labels, len(rows[0][1]), names, depth + 1, batch


class FrameRouter(nn.Module):
    """Shared routing logits and recurrent soft memory over literal slots.

    Explicit declaration placement/stack lifecycle are supplied as the
    experimental induction bias. Other write/read destinations are learned.
    """
    def __init__(self, declared=True):
        super().__init__()
        self.declared = declared
        self.score = nn.Parameter(torch.randn(3, 3) * .1)

    def forward(self, event, slots, names, frames, hard=False):
        batch = event.shape[0]
        memory = self.score.new_zeros(batch, frames, names, slots)
        declared = self.score.new_zeros(batch, frames, names)
        axis = torch.arange(frames, device=event.device)
        b = torch.arange(batch, device=event.device)
        active = 0
        lit = 0
        result = []
        for step in range(event.shape[1]):
            op, var = event[:, step].unbind(1)
            kind = int(op[0])
            if kind == PUSH:
                assert bool((op == PUSH).all())
                active += 1
                continue
            if kind == POP:
                assert bool((op == POP).all())
                keep = (axis < active).to(memory.dtype)
                memory = memory * keep[None, :, None, None]
                declared = declared * keep[None, :, None]
                active -= 1
                continue
            name_mask = F.one_hot(var, names).to(memory.dtype)
            if kind == DECLARE:
                assert bool((op == DECLARE).all())
                gate = (axis == active).to(memory.dtype).expand(batch, -1)
                declared = torch.maximum(declared, gate[:, :, None] * name_mask[:, None, :])
            else:
                # Bounded distance feature avoids an unbounded age penalty
                # out of training range; learn all sign/magnitude coefficients.
                d = active - axis
                age = d.clamp_min(0) / (d.clamp_min(0) + 1.)
                present = declared[b, :, var]
                if self.declared == "density":
                    present = declared.mean(-1)
                elif not self.declared:
                    present = present * 0
                features = torch.stack([age.expand(batch, -1),
                                        (axis == active).expand(batch, -1).to(memory.dtype),
                                        present], -1)
                index = torch.where(op == LOCAL, 0, torch.where(op == UP, 1, 2))
                logits = (features * self.score[index, None]).sum(-1)
                logits = logits.masked_fill(axis > active, -1e9)
                gate = logits.softmax(-1)
                if hard:
                    gate = F.one_hot(gate.argmax(-1), frames).to(memory.dtype)
            if kind == READ:
                result.append((memory[b, :, var, :] * gate[:, :, None]).sum(1))
                continue
            # No gold destination index is used. Shared learned update mixes
            # previous state and the input literal identity.
            write = gate[:, :, None, None] * name_mask[:, None, :, None]
            inp = F.one_hot(torch.tensor(lit, device=event.device), slots).to(memory.dtype)
            memory = memory * (1 - write) + write * inp
            lit += 1
        return torch.stack(result, 1)


def objective(probs, labels):
    # Loss uses final operand pointers only; no write destination labels.
    p = probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return -p.clamp_min(1e-9).log().mean()


def frozen():
    m = DecimalTransducer(True, True)
    p = HERE.parent / "causal_computation" / "1583_1_anchor.npz"
    with np.load(p) as w:
        m.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    return m.eval(), hashlib.sha256(p.read_bytes()).hexdigest()


def prompt(pair):
    a, b = pair
    return f"a={a}\nb={b}\na-b => ".encode()


def test_quads(seed, depth, names, count=32):
    rng = random.Random(seed + depth * 100 + names)
    states = []
    tries = 0
    width = 4 if depth < 4 else 6
    while len(states) < count:
        tries += 1
        events, values = plan(rng, depth, names, True, width)
        rows = variants(events, values)
        gold = [[v[j] for j in exact(e, v)] for e, v in rows]
        ans = [str(a-b).encode()+b"\n" for a,b in gold]
        visible = set("".join(map(str, values)).encode())
        if ans[0] == ans[1] or ans[0] != ans[2] or ans[1] != ans[3]:
            continue
        if not all((set(x) & set(b"0123456789")) - visible for x in ans):
            continue
        # Canonical textual serialization of the structured event input.
        prompts = []
        for ev, vs in rows:
            it = iter(vs)
            prompts.append("\n".join(f"{k}:{v}:{next(it) if k in (DECLARE, LOCAL, UP) else ''}"
                                      for k,v in ev).encode())
        states.append((rows, Quad(tuple(prompts), tuple(ans)), gold))
    return states, tries


@torch.no_grad()
def evaluate(model, cell, cases, depth, names, hard):
    rows = [row for data, _, _ in cases for row in data]
    gold = [p for _, _, pairs in cases for p in pairs]
    predictions = []
    ptrs = []
    for offset in range(0, len(rows), 32):
        group = rows[offset:offset+32]
        ev, _, slots, n, f, _ = tensor_batch(group, names, depth)
        probs = model(ev, slots, n, f, hard)
        indices = probs.argmax(-1).tolist()
        ptrs.extend(indices)
        predictions.extend([[values[i] for i in pair] for (_,values),pair in zip(group,indices,strict=True)])
    outputs = cell.generate([prompt(p) for p in predictions], limit=16)
    refs = [prompt(p) for p in gold]
    oracle = cell.generate(refs, limit=16)
    records = []
    for i, (_, quad, _) in enumerate(cases):
        o = outputs[4*i:4*i+4]
        oo = oracle[4*i:4*i+4]
        m = score(quad, o)
        m["oracle_exact"] = score(quad, oo)["exact"]
        m["pair_exact"] = sum(a == b for a,b in zip(gold[4*i:4*i+4],predictions[4*i:4*i+4],strict=True))
        m["pointer_exact"] = sum(exact(*r) == p for r,p in zip(rows[4*i:4*i+4],ptrs[4*i:4*i+4],strict=True))
        records.append({"prompts":[p.decode() for p in quad.prompts],"answers":[a.decode() for a in quad.answers],
                        "pairs":gold[4*i:4*i+4],"predicted":predictions[4*i:4*i+4],
                        "outputs":[a.decode() for a in o], "metrics": m})
    return {k:sum(r["metrics"][k] for r in records) for k in records[0]["metrics"]}, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=300)
    ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--seed",type=int,choices=SEEDS)
    ap.add_argument("--density-only",action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cell, cell_sha = frozen()
    held = {(d,n): [q for seed in EVAL_SEEDS for q in test_quads(seed,d,n)[0]] for d,n in PANELS}
    seeds = (args.seed,) if args.seed else SEEDS
    results = []
    for seed in seeds:
        rng = random.Random(seed)
        train = []
        for step in range(args.steps):
            depth = 1 + step % 2
            # Select independently generated counterfactual variants.
            rows = [variants(*plan(rng,depth,4))[rng.randrange(4)] for _ in range(args.batch)]
            train.append((rows,depth))
        digest = hashlib.sha256(json.dumps(train).encode()).hexdigest()
        for declared in (("density",) if args.density_only else (False,True)):
            torch.manual_seed(seed)
            model=FrameRouter(declared)
            opt=torch.optim.AdamW(model.parameters(),lr=.08)
            for i,(rows,depth) in enumerate(train):
                ev,y,slots,n,f,_=tensor_batch(rows,4,depth)
                loss=objective(model(ev,slots,n,f),y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if (i+1)%100==0:
                    print(seed,declared,i+1,float(loss.detach()),flush=True)
            arm = declared if declared == "density" else int(declared)
            path=HERE/f"{seed}_{arm}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row = {"seed":seed,"declared_state":declared,"params":sum(p.numel() for p in model.parameters()),
                   "steps":args.steps,"batch":args.batch,"train_sha256":digest,
                   "weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                   "frozen_cell_sha256":cell_sha,"learned_score":model.score.detach().tolist(),"panels":{}}
            for (d,n),cases in held.items():
                for hard in (False,True):
                    metrics, records=evaluate(model,cell,cases,d,n,hard)
                    key=f"{d}/{n}/{int(hard)}"
                    row["panels"][key]={"quads":len(cases),"metrics":metrics,"records":records}
            results.append(row)
            print(seed,declared,{k:v["metrics"] for k,v in row["panels"].items()},flush=True)
            filename=f"results_{seed}" if args.seed else "results"
            if args.density_only:
                filename += "_density"
            raw=json.dumps(results,separators=(",",":")).encode()+b"\n"
            (HERE/f"{filename}_evidence.json.gz").write_bytes(gzip.compress(raw,mtime=0))
            compact=[{**r,"panels":{k:{a:b for a,b in p.items() if a!="records"} for k,p in r["panels"].items()}} for r in results]
            (HERE/f"{filename}.json").write_text(json.dumps(compact,indent=2)+"\n")


if __name__=="__main__":
    main()
