"""Learn discrete transition hypotheses; preserve versus resample episode law."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N = 12
K = 96
TRAIN = (0, 1, 2, 4, 5, 6, 7, 8, 10, 11)
HELD = (3, 9)
OUT = Path(__file__).parent


class LawBank(nn.Module):
    """Learn all expert mappings; observed pairs induce law posterior."""
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(K, N, N) * .5)
        self.prior = nn.Parameter(torch.zeros(K))

    def forward(self, support, start, depth, persistent, hard=False):
        soft = self.logits.softmax(-1)
        # For each observed pair, expert likelihood depends only on that pair.
        x, y = support.unbind(-1)
        likelihood = soft[:, x, y].permute(1, 0, 2).clamp_min(1e-8)
        posterior = (self.prior + likelihood.log().sum(-1)).softmax(-1)
        if hard:
            maps = F.one_hot(soft.argmax(-1), N).float()
        else:
            maps = soft
        h = F.one_hot(start, N).float()
        if persistent:
            h = h[:, None].expand(-1, K, -1)
            for _ in range(depth):
                h = torch.einsum("bki,kij->bkj", h, maps)
            return torch.einsum("bk,bkj->bj", posterior, h)
        mix = torch.einsum("bk,kij->bij", posterior, maps)
        for _ in range(depth):
            h = torch.bmm(h[:, None], mix).squeeze(1)
        return h


def generate(rng, count, depth, family, train=False):
    a = rng.choice(TRAIN if family == "seen" else HELD if family == "held"
                   else tuple(range(N)), size=count)
    b = rng.integers(N, size=count)
    maps = (a[:, None] * (np.arange(N)**(2 if family == "square" else 1))
            + b[:, None]) % N
    keys = []
    starts = []
    for _ in range(count):
        while True:
            ks = rng.choice(N, 4, replace=False)
            if (int(np.sum(1 << ks)) % 5 != 0) == train:
                break
        keys.append(ks)
        starts.append(rng.choice(np.setdiff1d(np.arange(N), ks), 2, replace=False))
    keys, starts = np.array(keys), np.array(starts)
    support = np.stack((keys, maps[np.arange(count)[:, None], keys]), -1)
    result = starts.copy()
    for _ in range(depth):
        result = maps[np.arange(count)[:, None], result]
    return support, starts, result


def analytic(support, starts, depth):
    # Correct-family oracle explicitly knows affine and square families.
    candidates = np.unique(np.array([(a*np.arange(N)**power+b)%N
        for power in (1,2) for a in range(N) for b in range(N)]), axis=0)
    ans = np.zeros(starts.shape, dtype=np.int64)
    valid = np.zeros(starts.shape, dtype=bool)
    for i, (pairs, start) in enumerate(zip(support, starts, strict=True)):
        ok = (candidates[:, pairs[:,0]] == pairs[:,1]).all(-1)
        cand = candidates[ok]
        h = np.broadcast_to(start, (len(cand),2)).copy()
        for _ in range(depth):
            h = cand[np.arange(len(cand))[:,None], h]
        if len(cand):
            ans[i] = h[0]
            valid[i] = (h == h[0]).all(0)
    return ans, valid


def train(seed, persistent, steps=600):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+1000)
    model = LawBank()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.015)
    digest = hashlib.sha256()
    loss_history = []
    for i in range(steps):
        depth = 1 + i % 3
        ex, start, out = generate(rng, 48, depth, "seen", train=True)
        for a in (ex, start, out):
            digest.update(a.tobytes())
        ex2 = torch.from_numpy(np.repeat(ex, 2, axis=0))
        x = torch.from_numpy(start.reshape(-1))
        y = torch.from_numpy(out.reshape(-1))
        p = model(ex2, x, depth, persistent)
        loss = F.nll_loss(p.clamp_min(1e-9).log(), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach()))
    return model, digest.hexdigest(), loss_history


def evaluate(model, seed, persistent):
    rng = np.random.default_rng(seed+2000)
    digest = hashlib.sha256()
    rows = []
    with torch.no_grad():
        for family in ("seen","held","square"):
            for depth in (1,4,8,16):
                ex, start, out = generate(rng, 256, depth, family)
                for a in (ex,start,out):
                    digest.update(a.tobytes())
                inputs = torch.from_numpy(np.repeat(ex, 2, axis=0))
                x = torch.from_numpy(start.reshape(-1))
                correct = {}
                for hard in (False, True):
                    p = model(inputs, x, depth, persistent, hard)
                    pred = p.argmax(-1).numpy().reshape(-1,2)
                    good = pred == out
                    distinct = out[:,0] != out[:,1]
                    confidence = p.max(-1).values.numpy().reshape(-1,2)
                    accepted = confidence >= .9
                    nll = -p[torch.arange(len(x)),torch.from_numpy(out.reshape(-1))].clamp_min(1e-9).log().mean()
                    correct[str(hard)] = {"correct":int(good.sum()),"pairs":int(good.all(-1).sum()),
                        "distinct_pairs":int((good.all(-1)&distinct).sum()),
                        "distinct_total":int(distinct.sum()), "nll":float(nll),
                        "accepted":int(accepted.sum()),"wrong_accepted":int((accepted&~good).sum())}
                oracle, valid = analytic(ex,start,depth)
                rows.append({"family":family,"depth":depth,"n":int(out.size),
                    "soft":correct["False"],"hard":correct["True"],
                    "oracle_correct":int(((oracle==out)&valid).sum()),"oracle_covered":int(valid.sum())})
    return digest.hexdigest(), rows


def main():
    torch.set_num_threads(1)
    rows=[]
    for seed in (1331,1337,1341):
        for persistent in (False,True):
            model, train_hash, loss = train(seed,persistent)
            test_hash, panels = evaluate(model,seed,persistent)
            tag = "persistent" if persistent else "resampled"
            np.savez_compressed(OUT/f"{seed}_{tag}.npz",
                **{k:v.detach().numpy() for k,v in model.state_dict().items()})
            rows.append({"seed":seed,"arm":tag,"steps":len(loss),
                "parameters":sum(p.numel() for p in model.parameters()),
                "train_hash":train_hash,"test_hash":test_hash,
                "loss_first":float(np.mean(loss[:30])),"loss_last":float(np.mean(loss[-30:])),
                "panels":panels})
            (OUT/"results.json").write_text(json.dumps(rows,indent=2)+"\n")
            print(seed,tag,round(rows[-1]["loss_last"],4),flush=True)


if __name__ == "__main__":
    main()
