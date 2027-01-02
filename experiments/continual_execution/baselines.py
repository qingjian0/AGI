"""Explicit nearest observation and interpreter references on the frozen panels."""
import json
from pathlib import Path

from experiments.continual_execution.run import OPS, make_groups

OUT = Path(__file__).parent


def main():
    held = {"same":make_groups(12100,12), "long":make_groups(12101,12,100,1000),
            "format":make_groups(12102,12,100,1000,style=1)}
    forbidden={r[1] for gs in held.values() for g in gs for r in g}
    def canonical(groups):
        return {(r[0], *sorted(r[3:])) for g in groups for r in g}

    def records(groups):
        return [(r[0],r[1].decode(),r[2].decode(),r[3],r[4]) for g in groups for r in g]

    results={}
    manifest={"held":{k:records(gs) for k,gs in held.items()},"train":{}}
    assert not canonical(held["long"]).intersection(canonical(held["format"]))
    for seed in (1161,1171):
        gs=make_groups(seed,72,forbidden=forbidden)
        assert not canonical(gs).intersection(set().union(*(canonical(g) for g in held.values())))
        manifest["train"][seed]=records(gs)
        train=[r for g in gs for r in g]
        panel={}
        for key,groups in held.items():
            hits={"nearest":[],"interpreter":[]}
            for name,p,y,a,b in (r for g in groups for r in g):
                near=min((r for r in train if r[0]==name),
                         key=lambda r:abs(a-r[3])+abs(b-r[4]))
                hits["nearest"].append(near[2]==y)
                hits["interpreter"].append(f"{OPS[name](a,b)}\n".encode()==y)
            panel[key]={method:{"exact":sum(h),"all_four":sum(
                all(h[i:i+4]) for i in range(0,len(h),4)),"n":len(h)}
                for method,h in hits.items()}
        results[seed]=panel
    (OUT/"baselines.json").write_text(json.dumps(results,indent=2)+"\n")
    (OUT/"data_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    main()
