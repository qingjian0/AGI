"""Lexical coverage only. Run python name_coverage.py."""
import keyword
import json
import open_name as o


def coverage():
    widths = [192,384,768,1536]
    counts = {p:[0]*len(widths) for p in o.PACKAGES}
    for group,l,r,gold in o.examples(raw=True):
        if group=='cal':
            continue
        for j,w in enumerate(widths):
            words = o.h.IDENT.findall(l[-w:]+bytes([0])+r[:63])
            counts[group][j] += gold not in words or keyword.iskeyword(gold.decode())
    total = list(map(sum,zip(*counts.values())))
    assert total[0]==560
    return dict(left=widths,missing=counts,total=total)


if __name__=='__main__':
    print(json.dumps(coverage()))
