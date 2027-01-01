"""Matched lexical identity versus first-character control."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.role_generalization import LexicalBinding, lexical
from experiments.paired_semantics.run import panel
from experiments.raw_binding.run import role_labels

TRAIN = ("aa", "ab", "ac", "ba", "bb", "bc", "ca", "cb")
TEST = ("zzzz", "zzzx", "zzzy", "zzzxx", "zzzyy", "zzzxy", "zzzzy", "zzzyx")


def prepare(texts):
    tokens, exact, first, roles = [], [], [], []
    for text in texts:
        ids, relation, starts = lexical(text.encode("ascii"))
        _, control, _ = lexical(text.encode("ascii"), first_only=True)
        tokens.append(ids)
        exact.append(relation)
        first.append(control)
        roles.append([starts.index(p) for p in role_labels(text)])
    return torch.stack(tokens), torch.stack(exact), torch.stack(first), torch.tensor(roles)


def main():
    torch.set_num_threads(1)
    rows = []
    out = Path(__file__).parent
    for seed in (13, 29, 47):
        _, y, texts = panel(seed+81000, 2400, TRAIN)
        ids, exact, first, roles = prepare(texts)
        held = {}
        for i,(name,names,templates) in enumerate((
            ("same",TRAIN,(0,1)),("joint_rename",TEST,(0,1)),
            ("new_template",TRAIN,(2,)),("joint",TEST,(2,))
        )):
            _, hy, ht = panel(seed+88000+i, 256,names,templates,texts)
            held[name] = (*prepare(ht),hy,hashlib.sha256("\n".join(ht).encode()).hexdigest())
        batches = torch.randint(len(y)//2,(180,16),generator=torch.Generator().manual_seed(seed))
        for full in (False,True):
            relation = exact if full else first
            torch.manual_seed(seed)
            model = LexicalBinding()
            opt = torch.optim.Adam(model.parameters(),lr=.003)
            for batch in batches:
                idx = (2*batch[:,None]+torch.arange(2)).flatten()
                z,s = model(ids[idx],relation[idx],return_roles=True)
                loss = F.binary_cross_entropy_with_logits(z,y[idx])+F.cross_entropy(s.flatten(0,1),roles[idx].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            row = {"seed":seed,"full_identity":full,"updates":180,"parameters":sum(p.numel() for p in model.parameters()),"panels":{}}
            for name,(hi,he,hf,hr,hy,sha) in held.items():
                with torch.no_grad():
                    z,s = model(hi,he if full else hf,return_roles=True)
                ok = z.ge(0).eq(hy.bool()).reshape(-1,2)
                row["panels"][name] = {"correct":int(ok.sum()),"n":len(hy),"both":int(ok.all(1).sum()),"pairs":len(ok),"role_correct":int(s.argmax(-1).eq(hr).sum()),"role_total":hr.numel(),"sha256":sha}
            if seed==13 and full:
                np.savez_compressed(out/"weights_seed13.npz",**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            rows.append(row)
            (out/"results.json").write_text(json.dumps(rows,indent=2)+"\n")
            print(row,flush=True)


if __name__=="__main__":
    main()
