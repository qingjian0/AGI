"""Inspect greedy action collapse on held layouts without training."""
import json
import random
from collections import Counter

import torch

from agi_ai.active_structure import layouts, sample
from experiments.active_structure.run import OUT, SEEDS, load, policy


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    result = []
    for seed in SEEDS:
        model = load(OUT/f"reward_{seed}.npz")
        rows = [sample(random.Random(seed*100000+i), layouts("held")) for i in range(384)]
        probs = policy(model, rows).softmax(-1)
        result.append({"seed":seed, "greedy_action_counts":dict(Counter(probs.argmax(-1).tolist())),
                       "mean_action_probability":probs.mean(0).tolist()})
    (OUT/"diagnostic.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__=="__main__":
    main()
