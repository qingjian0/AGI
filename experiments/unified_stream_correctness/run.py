"""Actual real-source grouped streaming training with exact pointer tiling."""
import argparse
import hashlib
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

OUT = Path(__file__).parent
WEIGHTS = OUT.parent / "adaptive_cognition_training/copy31.npz"
MODES = ("grouped_dense","grouped_blocked","grouped_tiled","whole_recompute")


def fixture(length):
    source = Path(__import__("dataclasses").__file__).read_bytes()
    chunk = length//3
    counts = [[chunk//4,chunk,chunk],
              [chunk//2,chunk,chunk],
              [chunk,chunk,chunk],
              [0,chunk,chunk],
              [chunk//3,chunk,chunk],
              [chunk,chunk,0]]
    ids = torch.full((len(counts),length),-1,dtype=torch.long)
    targets = ids.clone()
    for i,row in enumerate(counts):
        offset = 321*i+351
        for j,n in enumerate(row):
            obs = source[offset:offset+n+1]
            assert len(obs)==n+1
            # Intermittent tensor holes: actual observed data stays contiguous.
            pos = torch.arange(chunk)[(torch.arange(chunk)*17+i*13)%chunk<n]
            assert len(pos)==n
            ids[i,j*chunk+pos] = torch.tensor(list(obs[:-1]),dtype=torch.long)
            targets[i,j*chunk+pos] = torch.tensor(list(obs[1:]),dtype=torch.long)
            offset += n
    return source,ids,targets,counts


def case(length,mode,path):
    torch.set_num_threads(1)
    torch.manual_seed(8201)
    source,ids,targets,counts = fixture(length)
    mask=ids>=0
    model=CopySequence(31)
    with np.load(WEIGHTS,allow_pickle=False) as z:
        model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    times,saved,losses=[],[],[]
    first={}
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        num_bytes=0

        def pack(t):
            nonlocal num_bytes
            num_bytes+=t.numel()*t.element_size()
            return t

        start=perf_counter()
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            if mode=="whole_recompute":
                logits=model(ids,mask,pointer_block_size=64,recompute_pointer=True)
            else:
                kwargs={"grouped":True}
                if mode!="grouped_dense":
                    kwargs.update(pointer_block_size=64,recompute_pointer=True)
                if mode=="grouped_tiled":
                    kwargs["key_tile_size"]=128
                state,outputs=None,[]
                for j in range(0,length,length//3):
                    sl=slice(j,j+length//3)
                    y,state=model.advance(ids[:,sl],state,mask[:,sl],**kwargs)
                    outputs.append(y)
                logits=torch.cat(outputs,1)
            loss=-logits[mask].gather(-1,targets[mask][:,None]).mean()
        loss.backward()
        opt.step()
        times.append(perf_counter()-start)
        losses.append(float(loss.detach()))
        saved.append(num_bytes)
        if step==0:
            first={"logits":logits.detach().numpy(),"grads":np.concatenate(
                [p.grad.detach().numpy().ravel() for p in model.parameters()])}
    np.savez_compressed(path,**first,final=np.concatenate(
        [p.detach().numpy().ravel() for p in model.parameters()]))
    return {"length":length,"mode":mode,"counts":counts,"updates":3,
            "targets":int(mask.sum())*3,"times":times,
            "median_after_first":statistics.median(times[1:]),
            "saved_forward_logical_bytes":saved,"losses":losses,
            "peak_process_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source":"CPython stdlib dataclasses.py",
            "source_sha256":hashlib.sha256(source).hexdigest(),
            "weight_sha256":hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
            "torch":torch.__version__}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--length",type=int)
    ap.add_argument("--mode",choices=MODES)
    ap.add_argument("--path",type=Path)
    args=ap.parse_args()
    if args.mode:
        print(json.dumps(case(args.length,args.mode,args.path)),flush=True)
        return
    rows=[]
    for length in (768,1536):
        group=[]
        for mode in MODES:
            path=Path("/tmp")/f"nc_tiled_{length}_{mode}.npz"
            raw=subprocess.check_output([sys.executable,"-m",
                "experiments.unified_stream_correctness.run","--length",str(length),
                "--mode",mode,"--path",str(path)],text=True)
            r=json.loads(raw)
            group.append(r)
            print(raw.strip(),flush=True)
        with np.load(Path("/tmp")/f"nc_tiled_{length}_grouped_dense.npz") as ref:
            for row in group:
                with np.load(Path("/tmp")/f"nc_tiled_{length}_{row['mode']}.npz") as got:
                    row["max_abs_diff"]={k:float(np.max(np.abs(got[k]-ref[k])))
                                         for k in ref.files}
                    row["argmax_equal"]=bool(np.array_equal(got["logits"].argmax(-1),
                                                            ref["logits"].argmax(-1)))
        rows.extend(group)
        (OUT/"results.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
