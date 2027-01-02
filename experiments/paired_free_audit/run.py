"""Frozen-model unseen-call noncopy generation: actual CPython operations."""
import hashlib
import inspect
import json
import math
import random
import string
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_session import consume, generate
from agi_ai.free_acceptance import FreeCase, compare, evaluate, summarize
from experiments.adaptive_cognition_training import run as prior
from experiments.generation_acceptance.run import edit_copy, nearest

OUT = Path(__file__).parent
FUNCTIONS = {"math.isqrt": math.isqrt, "divmod": divmod,
             "str.title": str.title, "str.swapcase": str.swapcase}
SEED = 83465


def example(name, args):
    return prior.Example(name, (name+"("+", ".join(map(repr,args))+")").encode(),
                         (repr(FUNCTIONS[name](*args))+"\n").encode())


def pair(name, rng):
    if name == "math.isqrt":
        s = str(rng.randint(111,999))
        a,b = (int(s),), (int(s[::-1]),)
    elif name == "divmod":
        x,y = rng.sample(range(11,99),2)
        a,b = (x,y),(y,x)
    else:
        x,y = ("".join(rng.sample(string.ascii_lowercase,4)) for _ in range(2))
        a,b = (x+" "+y,), (y+" "+x,)
    return example(name,a), example(name,b)


def panel():
    rng = random.Random(SEED)
    used = set()
    rows, details = [], []
    for family, fn in FUNCTIONS.items():
        doc = inspect.getdoc(fn).splitlines()[0].encode()+b"\n"
        for index in range(6):
            for _ in range(50000):
                a,b = pair(family,rng)
                supports = [pair(family,rng)[0] for _ in range(2)]
                calls = {c.call for c in (a,b,*supports)}
                if (len(calls) != 4 or calls & used or a.result == b.result
                        or Counter(a.call) != Counter(b.call)):
                    continue
                prefix = doc+b"".join(s.call+b" => "+s.result for s in supports)
                ps = [prefix+c.call+b" => " for c in (a,b)]
                if not all(set(c.result)-set(p)-{10} for c,p in zip((a,b),ps,strict=True)):
                    continue
                used.update(calls)
                for c,p in zip((a,b),ps,strict=True):
                    rows.append(FreeCase(family, f"{index}", p,c.result))
                    details.append((c,supports))
                break
            else:
                raise RuntimeError(f"cannot sample {family} with new bytes")
    return rows,details


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    cases, details = panel()
    results = {"seed": SEED,"training_updates":0,"selection":"each paired target has a byte absent from complete prompt",
               "families": list(FUNCTIONS),"limit":24,"models":[],
               "input_sha256":hashlib.sha256(b"".join(c.prompt for c in cases)).hexdigest()}
    refs = []
    for key,fn in (("nearest",nearest),("edit_projection",edit_copy)):
        outputs = [fn(c,s) for c,s in details]
        evidence = evaluate(cases,lambda p, outputs=outputs, **kw: outputs)
        refs.append((key,evidence))
        results["models"].append({"name":key,"summary":summarize(evidence),"cases":evidence})
    for mode in ("delta32","copy31"):
        path = OUT.parent/"adaptive_cognition_training"/f"{mode}.npz"
        model = prior.new_model(mode).eval()
        with np.load(path,allow_pickle=False) as weights:
            model.load_state_dict({k:torch.tensor(weights[k]) for k in weights.files})
        def predict(prompts, *, max_bytes, stop_byte, model=model):
            out = []
            for i in range(0,len(prompts),8):
                part,_ = generate(model,consume(model,prompts[i:i+8]),
                                  max_bytes=max_bytes,stop_byte=stop_byte)
                out.extend(part)
            return out
        evidence = evaluate(cases,predict)
        results["models"].append({"name":mode,"weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
           "summary":summarize(evidence),"cases":evidence,
           "against_nearest":compare(refs[0][1],evidence),
           "against_edit":compare(refs[1][1],evidence)})
    (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps({r["name"]:r["summary"] for r in results["models"]},indent=2))


if __name__=="__main__":
    main()
