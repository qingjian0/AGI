"""Content-adaptive event state candidate sharing the UnifiedSequence byte decoder.

No event boundary targets are used in optimization. Held boundary labels are
used only to diagnose a latent gate; answer labels are generated offline.
"""
import hashlib
import json
import math
import random
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence

OUT = Path(__file__).parent
GROUPS = ("abcd", "efgh", "ijkl", "mnop", "qrst", "uvwx")
SEEDS = (541, 547)
STEPS = 250
BATCH = 16
EOS = 10


class EventSequence(UnifiedSequence):
    """Causal soft reset, with a shared latent event count and local event state."""

    def __init__(self, content=True, width=24, signal=None):
        super().__init__(width=width, memory=True)
        self.content = content
        if signal not in (None, "surprise", "entropy"):
            raise ValueError("invalid signal")
        self.signal = signal
        self.boundary = nn.Linear(width, 1)
        self.event_read = nn.Linear(width+1, width)

    def advance(self, ids, state=None, mask=None):
        raise NotImplementedError("reference event state has no incremental implementation")

    def forward(self, ids, mask=None, *, diagnostic=False, auxiliary=False):
        # This candidate exclusively accepts contiguous padded streams.
        valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask
        if valid.shape != ids.shape or valid.dtype != torch.bool:
            raise ValueError("invalid mask")
        if (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("only contiguous observations supported")
        packed = ids.masked_fill(~valid, 0)
        x, _ = self.recurrent(self.embedding(packed))
        y = self.context(x, valid)
        base_logits = None
        if self.signal is not None:
            # Decode the state before its event update. The t-1 distribution
            # and current observation are legitimate causal information.
            base_logits = self.decoder(self.norm(x+y))
            prior = base_logits[:, :-1].log_softmax(-1)
            surprise = -prior.gather(-1, packed[:, 1:, None]).squeeze(-1)
            entropy = -(prior.exp()*prior).sum(-1)
            signal = surprise if self.signal == "surprise" else entropy
            signal = F.pad(signal.detach(), (1, 0)) / 6
            gate_input = torch.cat((x[..., :-1], signal[..., None]), -1)
        elif self.content:
            gate_input = x
        else:
            t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
            j = torch.arange(x.shape[2], device=x.device, dtype=x.dtype)
            gate_input = (t[:, None] * (0.17 + j[None] * 0.09)).sin()
            gate_input = gate_input.expand_as(x)
        g = self.boundary(gate_input).sigmoid().squeeze(-1) * valid
        # Causal exponential survival of past resets; O(T^2) reference.
        survival = torch.log1p(-g.clamp(max=1-1e-6)).cumsum(1)
        index = torch.arange(x.shape[1], device=x.device)
        causal = index[:, None] >= index[None, :]
        coeff = (survival[:, :, None] - survival[:, None, :]).masked_fill(
            ~causal, -torch.inf).exp() * valid[:, None, :]
        mass = coeff.sum(-1, keepdim=True).clamp_min(1)
        local = coeff.bmm(x) / mass
        hazard = g.cumsum(1)[..., None] / 8.0
        logits = self.decoder(self.norm(x+y+self.event_read(torch.cat([local, hazard], -1))))
        logits = logits.masked_fill(~valid[..., None], 0)
        if auxiliary:
            return logits, base_logits
        return (logits, g) if diagnostic else logits


def episode(rng, regime="train"):
    groups = []
    n = rng.randint(2, 5) if regime != "many" else rng.randint(6, 8)
    events = []
    for _ in range(n):
        group = rng.choice([g for g in GROUPS if not groups or g != groups[-1]])
        groups.append(group)
        length = rng.randint(3, 6) if regime != "long" else rng.randint(7, 10)
        if regime == "overlap":
            # Full overlapping emission supports: true boundary not identifiable.
            alphabet = "".join(GROUPS)
        else:
            alphabet = group
        events.append("".join(rng.choice(alphabet) for _ in range(length)).encode())
    return make_episode(events)


def make_episode(events):
    raw = b"".join(events)
    starts = []
    pos = 0
    for event in events:
        if pos:
            starts.append(pos)
        pos += len(event)
    return raw+b"?", f"{len(events)}/{len(events[-1])}\n".encode(), starts


def counterfactual(ep):
    prompt, _, boundaries = ep
    ends = [0, *boundaries, len(prompt)-1]
    events = [prompt[a:b] for a,b in pairwise(ends)]
    # Same total length; split last event in two without revealing a separator.
    last = events.pop()
    half = len(last)//2
    group = next(g for g in GROUPS if chr(last[0]) in g)
    alt = next(g for g in GROUPS if g != group)
    changed = bytes(ord(alt[group.index(chr(c))]) for c in last[half:])
    return make_episode([*events,last[:half],changed])


def packed(rows):
    seq = [p+a for p,a,_ in rows]
    length = max(map(len,seq))-1
    x = torch.zeros(len(seq),length,dtype=torch.long)
    y = torch.zeros_like(x)
    valid = torch.zeros_like(x,dtype=torch.bool)
    answer = torch.zeros_like(valid)
    for i,(s,(p,_,_)) in enumerate(zip(seq,rows,strict=True)):
        n=len(s)-1
        x[i,:n]=torch.tensor(list(s[:-1]))
        y[i,:n]=torch.tensor(list(s[1:]))
        valid[i,:n]=True
        answer[i,len(p)-1:n]=True
    return x,y,valid,answer


def group_baseline(prompt):
    """Strong supplied emission-family prior; not available to neural arms."""
    group = {ord(c):i for i,g in enumerate(GROUPS) for c in g}
    rows = [group[c] for c in prompt[:-1]]
    starts=[i for i in range(1,len(rows)) if rows[i]!=rows[i-1]]
    return f"{len(starts)+1}/{len(rows)-(starts[-1] if starts else 0)}\n".encode()


@torch.no_grad()
def generate(model, prompts, cap=8):
    outputs=[bytearray() for _ in prompts]
    stopped=[False]*len(prompts)
    for _ in range(cap):
        seq=[p+o for p,o in zip(prompts,outputs,strict=True)]
        lengths=torch.tensor([len(s) for s in seq])
        x=torch.zeros(len(seq),int(lengths.max()),dtype=torch.long)
        for i,s in enumerate(seq):
            x[i,:len(s)]=torch.tensor(list(s))
        valid=torch.arange(x.size(1))[None] < lengths[:,None]
        guesses=model(x,valid)[torch.arange(len(x)),lengths-1].argmax(-1).tolist()
        for i,v in enumerate(guesses):
            if not stopped[i]:
                outputs[i].append(v)
                stopped[i]=v==EOS
        if all(stopped):
            break
    return list(map(bytes,outputs))


@torch.no_grad()
def evaluate(model, rows):
    preds=[]
    gates=[]
    labels=[]
    total_loss=total_targets=0.
    for i in range(0,len(rows),32):
        chunk=rows[i:i+32]
        x,y,valid,answer=packed(chunk)
        logits,g=model(x,valid,diagnostic=True)
        total_loss+=float(F.cross_entropy(logits[answer],y[answer],reduction="sum"))
        total_targets+=int(answer.sum())
        preds.extend(generate(model,[p for p,_,_ in chunk]))
        for j,(p,_,boundaries) in enumerate(chunk):
            for pos in range(1,len(p)-1):
                gates.append(float(g[j,pos]))
                labels.append(pos in boundaries)
    gates=np.array(gates)
    labels=np.array(labels,bool)
    # Pairwise AUROC with exact ties; gate is not assumed calibrated.
    pos,neg=gates[labels],np.sort(gates[~labels])
    auc=float((np.searchsorted(neg,pos,"left")+np.searchsorted(neg,pos,"right")).sum()
              / (2*len(neg)*len(pos)))
    correct=[pred==row[1] for pred,row in zip(preds,rows,strict=True)]
    return {"n":len(rows),"correct":sum(correct),"stopped":sum(p.endswith(b"\n") for p in preds),
            "bpb":total_loss/total_targets/math.log(2),"boundary_auc":auc,
            "mean_gate_boundary":float(pos.mean()),"mean_gate_nonboundary":float(neg.mean()),
            "boundary_positions":int(labels.sum()),
            "group_baseline":sum(group_baseline(p)==a for p,a,_ in rows),
            "correct_vector":correct,"predictions_hex":[p.hex() for p in preds]}


def run():
    torch.set_num_threads(1)
    rows=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        data=SequenceData(seed,context=64)
        held_code=data.batch("language",split="held",batch_size=32,rng=random.Random(seed+15))
        train=[]
        for _ in range(STEPS):
            train.append((packed([episode(rng) for _ in range(BATCH)]),
                          data.batch("language",batch_size=4,rng=rng)))
        held_rng=random.Random(seed+100000)
        panels={mode:[episode(held_rng,mode) for _ in range(128)]
                for mode in ("train","long","many","overlap")}
        originals=[episode(held_rng) for _ in range(64)]
        panels["paired"]=[row for original in originals for row in (original,counterfactual(original))]
        train_hash=hashlib.sha256()
        for b,code in train:
            for t in (*b,*code):
                train_hash.update(t.numpy().tobytes())
        for content in (False,True):
            torch.manual_seed(seed)
            model=EventSequence(content=content)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            begin=perf_counter()
            for (x,y,valid,answer),(cx,cy,cm) in train:
                opt.zero_grad(set_to_none=True)
                logits=model(x,valid)
                loss=F.cross_entropy(logits[answer],y[answer])
                # Self-supervised dynamics, including the next observed raw byte,
                # trains the same state without event-boundary supervision.
                raw_loss=F.cross_entropy(logits[valid & ~answer],y[valid & ~answer])
                code_loss=F.cross_entropy(model(cx)[cm],cy[cm])
                objective=loss+.5*raw_loss+.5*code_loss
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                opt.step()
            seconds=perf_counter()-begin
            model.eval()
            scores={k:evaluate(model,v) for k,v in panels.items()}
            paired=scores["paired"]["correct_vector"]
            scores["paired"]["both_correct"]=sum(a and b for a,b in zip(
                paired[::2],paired[1::2],strict=True))
            cx,cy,cm=held_code
            with torch.no_grad():
                bpb=float(F.cross_entropy(model(cx)[cm],cy[cm]))/math.log(2)
            p=OUT/f"{seed}_{'content' if content else 'clock'}.npz"
            np.savez_compressed(p,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row={"seed":seed,"content":content,"steps":STEPS,"examples":STEPS*BATCH,
                 "code_target_bytes":STEPS*4*64,"parameter_count":sum(p.numel() for p in
                 model.parameters()),"training_seconds":seconds,"held_code_bpb":bpb,
                 "training_hash":train_hash.hexdigest(),"sources":data.manifest(),
                 "weights_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"panels":scores}
            rows.append(row)
            (OUT/"results.json").write_text(json.dumps({"rows":rows,"torch":torch.__version__,
                "updates":sum(r["steps"] for r in rows),"threads":1},indent=2,allow_nan=False)+"\n")
            print(seed,content,seconds,bpb,{k:(v["correct"],round(v["boundary_auc"],3))
                       for k,v in scores.items()},scores["paired"]["both_correct"],flush=True)


if __name__=="__main__":
    run()
