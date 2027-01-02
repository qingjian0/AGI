"""Real-source held-prefix admission benchmark; previous outputs not needed."""
import argparse
import hashlib
import inspect
import json
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.adaptive_cognition_training import CopySequence
from agi_ai.copy_stream import CopyState
from agi_ai.sequence_stream import SequenceState

from .run import WEIGHTS

OUT = Path(__file__).parent
MODES = ("dense","blocked","tiled")


@torch.no_grad()
def prepare(model,source,lengths):
    recurrent,context,keys,tokens=[],[],[],[]
    for i,n in enumerate(lengths):
        state=None
        parts=[]
        ids=torch.tensor(list(source[271*i:271*i+n]),dtype=torch.long)
        for start in range(0,n,256):
            hidden=[]
            hook=model.base.norm.register_forward_hook(
                lambda _m,_a,o,buf=hidden:buf.append(o))
            try:
                _,state=model.base.advance(ids[None,start:start+256],state)
            finally:
                hook.remove()
            parts.append(model.key(hidden[0][0]))
        if state is None:
            p=model.embedding.weight
            state=SequenceState(p.new_zeros(1,1,model.width),
                                p.new_zeros(1,model.width,model.width))
        recurrent.append(state.recurrent)
        context.append(state.context)
        keys.append(torch.cat(parts) if parts else model.embedding.weight.new_empty(0,model.width))
        tokens.append(ids)
    return CopyState(SequenceState(torch.cat(recurrent,1),torch.cat(context,0)),
                     tuple(keys),tuple(tokens))


@torch.no_grad()
def case(mode,path):
    torch.set_num_threads(1)
    source=Path(inspect.__file__).read_bytes()
    lengths=[12288,8192,0,4096]
    n=512
    model=CopySequence(31).eval()
    with np.load(WEIGHTS,allow_pickle=False) as z:
        model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    start=perf_counter()
    prefix=prepare(model,source,lengths)
    warm=perf_counter()-start
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    continuation=torch.tensor([list(source[i*271+x:i*271+x+n])
                               for i,x in enumerate(lengths)],dtype=torch.long)
    kwargs={"grouped":True}
    if mode!="dense":
        kwargs["pointer_block_size"]=64
    if mode=="tiled":
        kwargs["key_tile_size"]=128
    durations=[]
    out=None
    for _ in range(3):
        start=perf_counter()
        current,state=model.advance(continuation,prefix,**kwargs)
        durations.append(perf_counter()-start)
        if out is not None:
            assert torch.equal(current,out)
        out=current
        assert [len(ids) for ids in state.ids]==[x+n for x in lengths]
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.save(path,out.numpy(),allow_pickle=False)
    return {"mode":mode,"lengths":lengths,"current_length":n,
            "observed_source_bytes_per_repeat":len(lengths)*n,
            "repeats":3,"prefix_seconds":warm,"seconds":durations,
            "median_seconds_after_first":statistics.median(durations[1:]),
            "prefix_peak_rss_kib":before,"total_peak_rss_kib":after,
            "new_highwater_kib":after-before,
            "source":"CPython stdlib inspect.py",
            "source_sha256":hashlib.sha256(source).hexdigest(),
            "weight_sha256":hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--path",type=Path)
    args=p.parse_args()
    if args.mode:
        print(json.dumps(case(args.mode,args.path)),flush=True)
        return
    rows=[]
    for mode in MODES:
        raw=subprocess.check_output([sys.executable,"-m",
            "experiments.unified_stream_correctness.long_history","--mode",mode,
            "--path",str(Path("/tmp")/f"nc_long_pointer_{mode}.npy")],text=True)
        row=json.loads(raw)
        rows.append(row)
        print(raw,flush=True)
    ref=np.load("/tmp/nc_long_pointer_dense.npy",allow_pickle=False)
    for row in rows:
        val=np.load(f"/tmp/nc_long_pointer_{row['mode']}.npy",allow_pickle=False)
        row["max_abs_diff"]=float(np.abs(ref-val).max())
        row["argmax_equal"]=bool(np.array_equal(ref.argmax(-1),val.argmax(-1)))
    (OUT/"long_history.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
