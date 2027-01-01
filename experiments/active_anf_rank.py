"""Noise-free active query rank benchmark, standard library only."""
import itertools
import random


def run():
    terms=[sum(1<<i for i in c) for k in range(4) for c in itertools.combinations(range(8),k)]
    rows=[sum(1<<j for j,t in enumerate(terms) if x&t==t) for x in range(256)]
    def rank(ids):
        b={}
        for i in ids:
            v=rows[i]
            while v:
                p=v.bit_length()-1
                if p in b: v^=b[p]
                else:
                    b[p]=v
                    break
        return len(b)
    active=[i for i in range(256) if i.bit_count()<=3]
    assert len(active)==rank(active)==93
    print("active",len(active),rank(active))
    for n in (93,96,100,112,128):
        r=[rank(random.Random(s).sample(range(256),n)) for s in range(100)]
        print(n,sum(x==93 for x in r),sum(r)/100)

if __name__=="__main__":
    run()
