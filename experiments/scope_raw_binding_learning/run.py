"""Raw-byte span routing into frozen learned subtraction; CPU-only."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_computation import DecimalTransducer
from agi_ai.causal_quad import score
from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build

OUT = Path(__file__).parent
CAP = 16
WIDTH = 32
TRAIN_SEEDS = (17441, 17449)
TRAIN_FAMILY = 'siblings'
BATCH = 16
LITERAL = re.compile(rb'(?m)^[ \t]*[a-zA-Z]+[ \t]*=[ \t]*([0-9]+)[ \t]*$')


def offline_spans(prompt, pair):
    """Training/evaluation labels only, using unique fixture values."""
    spans = {int(m.group(1)): (m.start(1), m.end(1)-1) for m in LITERAL.finditer(prompt)}
    assert len(spans) == len(list(LITERAL.finditer(prompt)))
    return (*spans[pair[0]], *spans[pair[1]])


def encode(prompts):
    lengths = torch.tensor([len(p) for p in prompts])
    x = torch.full((len(prompts), int(lengths.max())), 256, dtype=torch.long)
    for i, p in enumerate(prompts):
        x[i, :len(p)] = torch.tensor(list(p))
    mask = torch.arange(x.shape[1])[None] < lengths[:, None]
    return x, mask


def positions(length, width=WIDTH):
    angle = torch.arange(length, dtype=torch.float32)[:, None] / (
        10000. ** (torch.arange(0, width, 2, dtype=torch.float32)[None] / width))
    return torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        self.k = nn.Linear(WIDTH, WIDTH, bias=False)
        self.v = nn.Linear(WIDTH, WIDTH, bias=False)
        self.o = nn.Linear(WIDTH, WIDTH)
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH*2), nn.GELU(), nn.Linear(WIDTH*2, WIDTH))

    @staticmethod
    def split(x):
        return x.reshape(x.shape[0], x.shape[1], 4, WIDTH//4).transpose(1, 2)

    def forward(self, x, pos, mask, content):
        features = self.norm1(x)
        source = features if content else pos[None].expand(len(x), -1, -1)
        q = self.split(self.q(source))
        k = self.split(self.k(source))
        v = self.split(self.v(features))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.o(attn.transpose(1, 2).reshape_as(x))
        return x + self.ff(self.norm2(x))


class SourceRouter(nn.Module):
    """Fully byte-level; no supplied token boundaries or scopes."""
    def __init__(self, content=True):
        super().__init__()
        self.content = content
        self.embed = nn.Embedding(257, WIDTH, padding_idx=256)
        self.local = nn.Conv1d(WIDTH, WIDTH, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 4)

    def forward(self, x, mask):
        pos = positions(x.shape[1]).to(x.device)
        z = self.embed(x)
        z = z + self.local(z.transpose(1, 2)).transpose(1, 2)
        z = z + pos
        for b in self.blocks:
            z = b(z, pos, mask, self.content)
        return self.head(self.norm(z)).transpose(1, 2).masked_fill(~mask[:, None], -1e9)


def predicted_pair(prompt, indices):
    """Decode predicted endpoints only. Invalid selections abstain."""
    out = []
    for start, end in zip(indices[::2], indices[1::2], strict=True):
        value = prompt[start:end+1]
        if not value or len(value) > 64 or not value.isdigit() or (len(value)>1 and value[0]==48):
            return None
        out.append(value)
    return tuple(out)


def arithmetic_prompt(pair):
    if pair is None:
        return b''
    return b'a='+pair[0]+b'\nb='+pair[1]+b'\na-b => '


def frozen(seed=1583):
    m = DecimalTransducer(True, True)
    p = OUT.parent/'causal_computation'/f'{seed}_1_anchor.npz'
    with np.load(p) as w:
        m.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    return m.eval()


@torch.no_grad()
def eval_cases(m, arithmetic, cases):
    prompts = [p for c in cases for p in c.quad.prompts]
    labels = [p for c in cases for p in c.operands]
    gold = [offline_spans(p, pair) for p,pair in zip(prompts, labels,strict=True)]
    pairs = []
    indices_all = []
    for i in range(0, len(prompts), BATCH):
        group = prompts[i:i+BATCH]
        xs, mask = encode(group)
        indices = m(xs, mask).argmax(-1).tolist()
        indices_all += indices
        pairs += [predicted_pair(p, idx) for p,idx in zip(group, indices,strict=True)]
    outputs = arithmetic.generate([arithmetic_prompt(p) for p in pairs], limit=CAP)
    correct_pair = [p is not None and tuple(map(int,p))==label for p,label in zip(pairs, labels,strict=True)]
    results = Counter()
    records = []
    for i,c in enumerate(cases):
        s = score(c.quad, outputs[4*i:4*i+4], max_bytes=CAP)
        rr = dict(pair_exact=sum(correct_pair[4*i:4*i+4]), pair_strict=all(correct_pair[4*i:4*i+4]),
                  valid_pairs=sum(p is not None for p in pairs[4*i:4*i+4]),
                  start_end_exact=sum(tuple(p)==g for p,g in zip(indices_all[4*i:4*i+4], gold[4*i:4*i+4], strict=True)),
                  **s)
        results.update(rr)
        records.append({'seed': c.seed,'index': c.index,'family': c.family,'metrics': rr,
                            'predicted_pairs': [None if p is None else [v.decode() for v in p] for p in pairs[4*i:4*i+4]],
                            'outputs': [v.decode() for v in outputs[4*i:4*i+4]]})
    return {'prompts': len(prompts),'quadruples': len(cases), 'metrics': dict(results), 'records': records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=320)
    p.add_argument('--train-cases', type=int, default=400)
    p.add_argument('--eval-count', type=int, default=24)
    p.add_argument('--seed', type=int, choices=TRAIN_SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    held = {family: [c for s in SEEDS for c in build(s,family,args.eval_count)] for family in FAMILIES}
    arithmetic = frozen()
    configs = [args.seed] if args.seed else TRAIN_SEEDS
    all_rows = []
    for seed in configs:
        train_cases = build(seed+100_000, TRAIN_FAMILY,args.train_cases,strict_noncopy=False)
        train = [(p,offline_spans(p,pair)) for c in train_cases
                 for p,pair in zip(c.quad.prompts,c.operands,strict=True)]
        assert {p for p,_ in train}.isdisjoint(p for cases in held.values() for c in cases for p in c.quad.prompts)
        rng = random.Random(seed)
        batches = [rng.sample(range(len(train)), BATCH) for _ in range(args.steps)]
        exposure_sha = hashlib.sha256(json.dumps(batches).encode()).hexdigest()
        source_sha = hashlib.sha256(b'\0'.join(p for p,_ in train)).hexdigest()
        for content in (False, True):
            torch.manual_seed(seed)
            m = SourceRouter(content)
            opt = torch.optim.AdamW(m.parameters(), lr=.0015)
            for step, batch in enumerate(batches):
                prompts, labels = zip(*(train[i] for i in batch), strict=True)
                x, mask = encode(prompts)
                y = torch.tensor(labels)
                pred = m(x,mask)
                loss = F.cross_entropy(pred.flatten(0,1), y.flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if (step+1)%80==0:
                    print(seed,content,step+1,float(loss.detach()),flush=True)
            m.eval()
            path = OUT/f'{seed}_{int(content)}.npz'
            np.savez_compressed(path, **{k:v.detach().numpy() for k,v in m.state_dict().items()})
            rows = {family:eval_cases(m, arithmetic, cases) for family,cases in held.items()}
            row = {'seed': seed,'content_attention': content,'updates': args.steps,
                       'params': sum(v.numel() for v in m.parameters()),'training_prompts': len(train),
                       'exposures': args.steps*BATCH,'source_sha256': source_sha,'exposure_sha256': exposure_sha,
                       'weight_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),'panels': rows}
            all_rows.append(row)
            print(seed,content,{k:v['metrics'] for k,v in rows.items()},flush=True)
            out = OUT/f'results_{seed}.json' if args.seed else OUT/'results.json'
            out.write_text(json.dumps(all_rows,indent=2)+'\n')


if __name__=='__main__':
    main()
