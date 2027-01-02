"""Explicit latest-write parser ceiling; not used by neural model."""
import json
import re
from pathlib import Path


def parse(prompt):
    text=prompt.decode()
    if "get " in text:
        matches=re.findall(r"([a-h]{2}) -> (\d{2})\n", text)
        query=re.search(r"get ([a-h]{2}):$",text)[1]
    elif "[" in text:
        matches=re.findall(r"\[([a-h]{2}):(\d{2})\]",text)
        query=re.search(r"\?([a-h]{2}):$",text)[1]
    else:
        matches=re.findall(r"([a-h]{2})=(\d{2});",text)
        query=re.search(r"([a-h]{2})\?$",text)[1]
    return (dict(matches)[query]+"\n").encode()


if __name__=="__main__":
    p=Path(__file__).parent
    rows=json.loads((p/"results.json").read_text())
    results=[]
    for row in rows:
        panels={}
        for name,data in row["panels"].items():
            cases=data["cases"]
            correct=[parse(bytes.fromhex(c["prompt"])).hex()==c["answer"] for c in cases]
            panels[name]={"n":len(cases),"correct":sum(correct)}
        results.append({"seed":row["seed"],"pooled":row["pooled"],"panels":panels})
    (p/"baseline.json").write_text(json.dumps(results,indent=2)+"\n")
