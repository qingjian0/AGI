"""Fixed-budget free generating from real held calls, same trained weights."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.behavior_learning import HELD, evaluation_panel, prompt
from agi_ai.causal_session import consume, generate
from agi_ai.independent_semantics import _greedy
from agi_ai.unified_sequence import UnifiedSequence

OUT=Path(__file__).parent
ROOT=OUT.parent


def main():
    torch.set_num_threads(1)
    rows=[]
    panels,_=evaluation_panel(HELD,347,2)
    cases=[x for p in panels.values() for pair in p for x in pair]
    prompts=[prompt(c,s) for c,s in cases]
    answers=[c.answer for c,_ in cases]
    for label,memory,path in [
        ("gru_joint",False,ROOT/"unified_sequence"/"gru_joint.npz"),
        ("delta_joint",True,ROOT/"unified_sequence"/"delta_joint.npz"),
        ("behavior_contrast",True,ROOT/"behavior_learning"/"contrast"/"contrastive.npz"),
    ]:
        model=UnifiedSequence(width=32,memory=memory)
        with np.load(path,allow_pickle=False) as z:
            model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
        model.eval()
        for size in (1,8):
            times={"repeat_full":[],"stream":[]}
            result=None
            with torch.no_grad():
                for rep in range(2):
                    # Alternate order to reduce systematic warmup bias.
                    outputs={}
                    for method in (("repeat_full","stream") if rep%2==0 else ("stream","repeat_full")):
                        start=perf_counter()
                        generated=[]
                        for i in range(0,len(prompts),size):
                            p=prompts[i:i+size]
                            if method=="repeat_full":
                                generated.extend(_greedy(model,p,limit=24))
                            else:
                                s=consume(model,p)
                                g,_=generate(model,s,max_bytes=24)
                                generated.extend(g)
                        times[method].append(perf_counter()-start)
                        outputs[method]=generated
                    assert outputs["repeat_full"]==outputs["stream"]
                    result=outputs["stream"]
            correct=[a==b for a,b in zip(result,answers,strict=True)]
            rows.append({"model":label,"batch":size,"n":len(correct),"exact":sum(correct),
                         "pairs_both":sum(correct[i] and correct[i+1] for i in range(0,len(correct),2)),
                         "outputs_sha256":hashlib.sha256(b"\x00".join(result)).hexdigest(),
                         "checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                         "seconds":times,"max_prompt_bytes":max(map(len,prompts)),
                         "fixed_max_generated_bytes":24,"matching_outputs":True})
            print(rows[-1],flush=True)
    (OUT/"results.json").write_text(json.dumps({"updates":0,"rows":rows},indent=2)+"\n")


if __name__=="__main__":
    main()
