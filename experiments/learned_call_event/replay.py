"""Reload hashes and replay every held free response."""
import argparse
import gzip
import hashlib
import json

import numpy as np
import torch

from experiments.learned_call_event.run import OUT, FactorizedNet, evaluate, panel


def main():
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser()
    ap.add_argument("--pass-arm",action="store_true")
    args=ap.parse_args()
    bands=panel()
    evidence=json.loads(gzip.decompress((OUT/('pass_evidence.json.gz' if args.pass_arm else 'evidence.json.gz')).read_bytes()))
    n=0
    for row in evidence:
        seed=row['seed']
        path=OUT/(f"pass_{seed}.npz" if args.pass_arm else f"{seed}_{int(row['labels'])}.npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['weight_sha256']
        model=FactorizedNet()
        with np.load(path) as w:
            model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        result=evaluate(model,seed,bands)
        # JSON canonicalization normalizes tuples.
        assert json.loads(json.dumps(result))==row['panels']
        n+=sum(p['n'] for p in result.values())
    print('Exact replay',len(evidence),'weights',n,'actual free prompts',flush=True)


if __name__=='__main__':
    main()
