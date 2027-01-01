"""Replay seed 53 and save learned weights for all three comparison modes."""

from pathlib import Path

import numpy as np
import torch

from experiments.partitioned_core.run import loss, samples
from experiments.writer_capacity_next.model import ModeWriter


def main():
    torch.set_num_threads(1)
    records = samples(53, 75, 32)
    weights = {}
    for mode in ("whole", "prefix", "local"):
        torch.manual_seed(53)
        m = ModeWriter(24, mode)
        opt = torch.optim.Adam(m.parameters(), lr=.01)
        for record in records:
            opt.zero_grad(set_to_none=True)
            sum(loss(m, task, record[task]) for task in range(3)).backward()
            opt.step()
        for k, v in m.state_dict().items():
            weights[mode + "." + k] = v.detach().cpu().numpy()
    np.savez_compressed(Path(__file__).with_name("weights_seed53.npz"), **weights)


if __name__ == "__main__":
    main()
