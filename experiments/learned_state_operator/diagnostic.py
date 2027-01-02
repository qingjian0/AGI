"""Measure whether learned stochastic kernels preserve counterfactual state information."""
import json

import numpy as np
import torch

from .run import OPS, OUT, InducedOperator, N, generate, tensors


def main():
    torch.set_num_threads(1)
    rows = []
    for seed in (601, 607):
        model = InducedOperator(True)
        with np.load(OUT/f"weights_{seed}_kernel.npz") as f:
            model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
        rng = np.random.default_rng(seed+3000)
        with torch.no_grad():
            for depth in (1, 3, 4, 8, 16):
                ex, start, chain, _, _ = generate(rng, 256, depth, "seen")
                e, q, c = tensors(ex, start, chain)
                context = model.pair(model.embedding(e).flatten(-2)).mean(-2)
                kernel = model.kernel(context).reshape(-1, OPS, N, N).softmax(-1)
                # Dobrushin coefficient is max total variation between transition rows.
                coeff = ((kernel[..., :, None, :] - kernel[..., None, :, :])
                         .abs().sum(-1).amax((-1, -2))/2)
                selected = coeff.gather(1, c)
                bound = selected.prod(-1)
                probs = torch.nn.functional.one_hot(q, N).float()
                for op in c.unbind(-1):
                    probs = probs.bmm(kernel[torch.arange(len(ex)), op])
                separation = (probs[:, 0]-probs[:, 1]).abs().sum(-1)/2
                entropy = -(probs*probs.clamp_min(1e-12).log()).sum(-1).mean()
                # Floating-point numerical floor allowed.
                assert bool((separation <= bound+2e-6).all())
                rows.append({"seed": seed, "depth": depth, "worlds": len(ex),
                             "mean_one_step_coefficient": float(selected.mean()),
                             "mean_product_bound": float(bound.mean()),
                             "mean_actual_total_variation": float(separation.mean()),
                             "mean_final_entropy_nats": float(entropy)})
    (OUT/"diagnostic.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
