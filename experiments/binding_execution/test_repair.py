"""New seeds. Score unqueried outer points, contrasting two access radii."""
import json
from pathlib import Path

import numpy as np

from .repair import ALL, BUDGET, repair, spaced, train


def audit():
    outer=ALL[np.max(np.abs(ALL),axis=1)>11]
    out={}
    for seed in range(12001,12009):
        r=np.random.default_rng(seed)
        prefix,net=train(seed,True)
        order=spaced(prefix)
        for _ in range(32):
            a=int(r.integers(-9,5))
            b=a+int(r.integers(3,6))
            start=int(r.integers(-7,4))
            amp=int(r.choice([-3,2]))
            for label,end in [('stop',10),('continue',16),('partial',13),('wide_partial',13)]:
                wide=label.startswith("wide")
                def truth(x,y, a=a, amp=amp, b=b, end=end, start=start):
                    return amp*int(a<=x<=b and start<=y<=end)
                used=set()
                def observe(x,y, used=used, wide=wide):
                    assert max(abs(x),abs(y))<=(16 if wide else 11) and (x,y) not in used
                    used.add((x,y))
                    return truth(x,y)
                pred,cache,_=repair(observe,order,net,'verify',wide=wide)
                assert used==set(cache) and len(used)<=BUDGET
                ok=pred[np.max(np.abs(ALL),axis=1)>11]==[truth(x,y) for x,y in outer]
                ok=ok[[tuple(p) not in used for p in outer]]
                row=out.setdefault(label,[0,0,0,0])
                row[3]+=len(ok)
                row[0]+=int(ok.all())
                row[1]+=int((~ok).sum())
                row[2]+=len(used)
    return {'points': len(outer),'episodes': 256,'fields': ['perfect','errors','queries','scored'],'results': out}


if __name__=='__main__':
    report=audit()
    print(report)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report))
