"""Real held-code stream continuation using the actual shared trained checkpoint."""
import hashlib
import json
import math
import sysconfig
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import HELD
from agi_ai.unified_sequence import UnifiedSequence

ROOT = Path(__file__).resolve().parents[1]


def evaluate():
    torch.set_num_threads(1)
    result = {"training_updates": 0, "scope": "held CPython files, contiguous raw bytes; no new learning"}
    result["rows"] = []
    for name in ("gru_joint", "delta_joint"):
        path = ROOT / "unified_sequence" / f"{name}.npz"
        model = UnifiedSequence(width=32, memory=name=="delta_joint")
        with np.load(path, allow_pickle=False) as weights:
            model.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
        model.eval()
        for module in HELD:
            raw = (Path(sysconfig.get_path("stdlib")) / f"{module}.py").read_bytes()
            x = torch.tensor(list(raw[2048:6144]), dtype=torch.long)[None]
            y = torch.tensor(list(raw[2049:6145]), dtype=torch.long)[None]
            assert len(x[0]) == len(y[0]) == 4096
            with torch.no_grad():
                full = model(x)
                full_bpb = F.cross_entropy(full.flatten(0,1), y.flatten()).item()/math.log(2)
                for chunk in (32, 128, 512):
                    state = None
                    start = perf_counter()
                    blocks = []
                    for j in range(0, x.shape[1], chunk):
                        logits, state = model.advance(x[:,j:j+chunk], state)
                        blocks.append(logits)
                    elapsed = perf_counter()-start
                    stream = torch.cat(blocks, 1)
                    err = (stream-full).abs().max().item()
                    assert err < 2e-5, err
                    reset = torch.cat([model(x[:,j:j+chunk]) for j in range(0,x.shape[1],chunk)],1)
                    def bpb(logits, y=y):
                        return F.cross_entropy(logits.flatten(0,1), y.flatten()).item()/math.log(2)
                    result["rows"].append({
                        "model": name, "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "module": module, "source_sha256": hashlib.sha256(raw).hexdigest(),
                        "byte_span": [2048,6145], "chunk":chunk, "targets":len(x[0]),
                        "full_bpb": full_bpb, "stream_bpb":bpb(stream), "reset_bpb":bpb(reset),
                        "max_logit_error":err, "elapsed_seconds":elapsed,
                        "recurrent_state_bytes": sum(v.nelement()*v.element_size()
                                                    for v in (state.recurrent,state.context)),
                    })
    return result


if __name__ == "__main__":
    data=evaluate()
    (Path(__file__).parent/"results.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,allow_nan=False))
