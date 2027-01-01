"""Diagnostic only: replace role predictions by actual offline AST pointers."""

import json
from pathlib import Path

import numpy as np
import torch

from agi_ai.raw_binding import RawBinding
from experiments.paired_semantics.run import SEEN, UNSEEN, panel
from experiments.raw_binding.run import role_labels


def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    model = RawBinding()
    with np.load(root / "weights_seed13.npz") as weights:
        model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
    _, _, train = panel(313, 3000)
    rows = {}
    for i, (name, names, templates) in enumerate(
        (("same", SEEN, (0, 1)), ("renamed", UNSEEN, (0, 1)),
         ("new_template", SEEN, (2,)), ("joint", UNSEEN, (2,)))
    ):
        x, y, texts = panel(13013+i, 512, names, templates, train)
        roles = torch.tensor([role_labels(t) for t in texts])
        with torch.no_grad():
            slots = model.embedding(x.gather(1, roles))
            z = model.execute_slots(slots)
            # Verify the saved checkpoint's normal pathway.
            normal = torch.cat([model(chunk) for chunk in x.split(128)])
        rows[name] = {"n": len(y), "oracle_correct": int(z.ge(0).eq(y.bool()).sum()),
                      "normal_correct": int(normal.ge(0).eq(y.bool()).sum())}
    (root / "oracle_results.json").write_text(json.dumps(rows, indent=2)+"\n")
    print(rows)


if __name__ == "__main__":
    main()
