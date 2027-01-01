"""Audit shortcut strengths in the matched grounded-reading panels."""
import json
import math
from collections import Counter
from pathlib import Path

from agi_ai.grounded_reading import TRAIN, LexicalGrounder, load_notes, panel

from .run import count


def _cosine(a,b):
    scale=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    return sum(v*b.get(k,0) for k,v in a.items())/scale if scale else 0.


def _byte_cosine(a,b):
    return _cosine(Counter(a.lower().encode()),Counter(b.lower().encode()))


def main():
    notes=load_notes()
    train={x[0] for x in TRAIN}
    lexical=LexicalGrounder([d for d in notes.values() if d.source in train])
    train_examples=[e for g in panel(notes,"train",9411,1,variant=0) for e in g]
    results={}
    for label,rows in (
        ("seen",panel(notes,"train",9423,8,variant=1)),
        ("held",panel(notes,"held",9427,12,variant=None)),
    ):
        examples=[e for g in rows for e in g]
        def predict(e, score):
            values=[score(d,e) for d in e.notes]
            d=e.notes[max(range(2),key=values.__getitem__)]
            return (d.name+"\n").encode()
        def name_score(d,e):
            text=d.name.replace("."," ").replace("_"," ")
            return lexical._sim(e.desired,text)-lexical._sim(e.excluded,text)
        def byte_score(d,e):
            return _byte_cosine(e.desired,d.doc)-_byte_cosine(e.excluded,d.doc)
        def nearest(e):
            match=max(train_examples,key=lambda x: lexical._sim(x.desired,e.desired))
            return match.answer
        result={}
        for arm,guess in (
            ("intact_lexical",lexical.guess),
            ("name_only",lambda e:predict(e,name_score)),
            ("doc_byte_bag",lambda e:predict(e,byte_score)),
            ("query_only_train_nearest",nearest),
        ):
            result[arm]=count([guess(e)==e.answer for e in examples])
        results[label]=result
    (Path(__file__).parent/"surface.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
