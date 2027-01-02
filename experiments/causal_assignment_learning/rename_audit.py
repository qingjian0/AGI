"""Separate unseen name combinations of familiar characters from unseen alphabet."""
import json
import keyword

import numpy as np
import torch

from agi_ai.causal_quad import score
from experiments.causal_assignment_learning.run import OUT, TRAIN_NAMES, SlotMemory, retrieval_quads

NAMES=tuple(a+b for a in "ijklmnop" for b in "abcdefgh" if not keyword.iskeyword(a+b))


def main():
    torch.set_num_threads(1)
    # All characters in these names appeared during training as singletons,
    # but no two-character key from this list was present in training.
    assert not set(NAMES) & set(TRAIN_NAMES)
    quads=[q for seed in (1559,1567) for q in retrieval_quads(
        seed,"renamed",24,names_override=NAMES)]
    report=[]
    for row in json.loads((OUT/"results.json").read_text()):
        m=SlotMemory(row["recurrent"])
        with np.load(OUT/row["checkpoint"],allow_pickle=False) as w:
            m.load_state_dict({k:torch.tensor(w[k]) for k in w.files})
        m.eval()
        records=[]
        for q in quads:
            o=m.free(q.prompts)
            records.append(dict(prompts=[p.hex() for p in q.prompts],references=[a.hex() for a in q.answers],
                                outputs=[v.hex() for v in o],**score(q,o)))
        report.append({"seed":row["seed"],"recurrent":row["recurrent"],"records":records})
        print(row["seed"],row["recurrent"],sum(r["exact"] for r in records),
              sum(r["strict"] for r in records),flush=True)
    (OUT/"rename_audit.json").write_text(json.dumps(report,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
