"""Same shared raw-byte model, one action per episode, reward-only learning."""
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.active_structure import ACTIONS, layouts, sample
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import evaluate

OUT = Path(__file__).parent
INIT = OUT.parent / "unified_sequence" / "delta_joint.npz"
SEEDS = (461, 467)
STEPS = 480
BATCH = 48
MODES = ("reward", "random")


def load(path):
    model = UnifiedSequence(width=32, memory=True)
    with np.load(path, allow_pickle=False) as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    return model


def predict(model, rows):
    assert len({len(r) for r in rows}) == 1
    return model(torch.tensor([list(row) for row in rows], dtype=torch.long))[:, -1]


def policy(model, episodes):
    return predict(model, [e.prompt() for e in episodes])[:, list(ACTIONS)]


def outcome(model, episodes, actions):
    return predict(model, [e.observe(a) for e, a in zip(episodes, actions, strict=True)])


@torch.no_grad()
def assess(model, episodes, random_query, seed):
    model.eval()
    rng = random.Random(seed)
    result = {"n": len(episodes), "correct": 0, "both": 0, "informative": 0,
                  "baseline_copy": 0, "baseline_copy_both": 0, "changed": 0}
    for i in range(0, len(episodes), BATCH):
        rows = episodes[i:i+BATCH]
        logits = policy(model, rows)
        acts = ([rng.randrange(4) for _ in rows] if random_query else logits.argmax(-1).tolist())
        other = [e.intervene() for e in rows]
        pred = outcome(model, rows, acts).argmax(-1).tolist()
        switched = outcome(model, other, acts).argmax(-1).tolist()
        for ep, alt, act, p, q in zip(rows, other, acts, pred, switched, strict=True):
            result["correct"] += p == ep.answer()
            result["both"] += (p == ep.answer() and q == alt.answer())
            result["changed"] += p != q
            result["informative"] += ep.keys[act] == ep.goal
            result["baseline_copy"] += ep.values[act] == ep.answer()
            result["baseline_copy_both"] += (ep.values[act] == ep.answer()
                                             and alt.values[act] == alt.answer())
    return result


def main():
    torch.set_num_threads(1)
    records = []
    for seed in SEEDS:
        data = SequenceData(seed=seed, context=128)
        train_rng = random.Random(10000+seed)
        held = {split: [sample(random.Random(seed*100000+i), layouts(split)) for i in range(384)]
                for split in ("held", "novel")}
        old = {t:data.batch(t, split="held", batch_size=32, rng=random.Random(seed+i+40000))
               for i,t in enumerate(("language", "semantic", "memory", "correction"))}
        train_layouts = layouts("train")
        batches = [[sample(train_rng, train_layouts) for _ in range(BATCH)] for _ in range(STEPS)]
        code_rng = random.Random(20000+seed)
        replay = [data.batch("language", batch_size=4, rng=code_rng) for _ in batches]
        prior = evaluate(load(INIT), old)
        for mode in MODES:
            torch.manual_seed(seed)
            model = load(INIT)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            start = perf_counter()
            history = []
            info = 0
            for step,(episodes,code) in enumerate(zip(batches,replay,strict=True),1):
                model.train()
                action_logits = policy(model,episodes)
                dist = torch.distributions.Categorical(logits=torch.zeros_like(action_logits)
                                                       if mode=="random" else action_logits)
                actions = dist.sample()
                labels = torch.tensor([e.answer() for e in episodes], dtype=torch.long)
                logits = outcome(model, episodes, actions.tolist())
                losses = F.cross_entropy(logits,labels,reduction="none")
                # Reward depends only on answer score after the single action.
                # Stop gradients through reward and center to reduce variance.
                reward = -losses.detach().clamp(max=8)
                if mode == "reward":
                    loss_action = -(dist.log_prob(actions)*(reward-reward.mean())).mean() -.02*dist.entropy().mean()
                else:
                    # Same forward path, no action training for random baseline.
                    loss_action = action_logits.sum()*0
                x,y,_ = code
                loss_code = F.cross_entropy(model(x).flatten(0,1),y.flatten())
                loss = losses.mean()+loss_action+.35*loss_code
                opt.zero_grad(set_to_none=True)
                loss.backward()
                assert torch.isfinite(loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                info += sum(e.keys[a]==e.goal for e,a in zip(episodes,actions.tolist(),strict=True))
                if step%80==0:
                    history.append({"step":step,"informative_rate":info/(80*BATCH),
                                    "answer_bpb":float(losses.mean().detach())/math.log(2)})
                    info = 0
            after = {split: assess(model,rows,mode=="random",seed+99)
                     for split,rows in held.items()}
            # Random intervention on trained policy weights to separate action
            # selection from downstream evidence read-out.
            forced_random = {s:assess(model,r,True,seed+99) for s,r in held.items()}
            path=OUT/f"{mode}_{seed}.npz"
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            row={"seed": seed,"mode": mode,"steps": STEPS,"queries": STEPS*BATCH,
                     "params": sum(p.numel() for p in model.parameters()),
                     "code_targets": STEPS*4*128, "seconds": perf_counter()-start,
                     "history": history,"held": after,"forced_random": forced_random,
                     "prior": prior,"old": evaluate(model,old),"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            assert {s:assess(load(path),r,mode=="random",seed+99) for s,r in held.items()}==after
            records.append(row)
            print(seed,mode,after,row["old"]["language"]["bpb"],flush=True)
            (OUT/"results.json").write_text(json.dumps({"rows": records,
                "updates": sum(r["steps"] for r in records),"train_layouts": len(train_layouts),
                "held_layouts": len(layouts("held")),"novel_layouts": len(layouts("novel")),
                "initial_sha256": hashlib.sha256(INIT.read_bytes()).hexdigest(),
                "scope": "one inherited common initialization; independent data seeds; one constrained action and unrestricted final byte",
                "torch": torch.__version__,"threads": 1},indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
