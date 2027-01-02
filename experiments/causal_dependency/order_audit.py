"""Posthoc proximity diagnostic on existing matched intervention outputs."""
import json
import re
from pathlib import Path

OUT=Path(__file__).parent


def audit(report):
    groups={}
    for row in report["rows"]:
        key=row["model"]
        for item in row["records"]:
            prompt=bytes.fromhex(item["prompts"][0]).decode()
            lines=prompt.splitlines()
            relevant=set(re.findall(r"[a-z]+",lines[-1]))
            # Last four assignments are current. The query always follows.
            last4=[line.split("=")[0].strip() for line in lines[-5:-1]]
            assert len(relevant)==2 and len(last4)==4 and set(last4)>=relevant
            positions=[i for i,name in enumerate(last4) if name in relevant]
            dist=sum(positions)-3
            s=groups.setdefault((key,"near" if dist>0 else "far" if dist<0 else "tie"),
                                {"n":0,"relevant_gt_nuisance":0,"tv_difference":0.,"margin":0.})
            s["n"]+=1
            s["relevant_gt_nuisance"]+=item["relevant_tv"]>item["nuisance_tv"]
            s["tv_difference"]+=item["relevant_tv"]-item["nuisance_tv"]
            s["margin"]+=item["directed"]
    return [{"model":m,"position":p,**s,
             "mean_tv_difference":s["tv_difference"]/s["n"],
             "mean_directed":s["margin"]/s["n"]} for (m,p),s in sorted(groups.items())]


if __name__=="__main__":
    rows=audit(json.loads((OUT/"results.json").read_text()))
    (OUT/"order_audit.json").write_text(json.dumps(rows,indent=2)+"\n")
    for r in rows:
        print(r)
