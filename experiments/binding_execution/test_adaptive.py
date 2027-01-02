"""Independent parameter draws and deliberately hidden interior changes."""
from .adaptive import HELD,POOL,cases,learn,predict
import json
from pathlib import Path


def evaluate():
    out={}
    for name in ('combined','mixed','blind','blind_checked'):
        counts=[0,0,0]
        for (a,b),k,d,s in cases(61571):
            def target(x,y):
                if name=='combined':
                    return s*abs(a*x+b*y-k)//d
                if name=='mixed':
                    return a*x*x*y+b*y*y+k*x+s*x*y*y*y+d
                return x*x+y*y+k+int(3<=x<=7 and y>=0)
            seen=set()
            def observe(x,y):
                assert (x,y) in POOL and (x,y) not in seen
                seen.add((x,y))
                return target(x,y)
            h,n,_,_=learn(observe)
            assert len(seen)==n<=72
            if name=='blind_checked' and h:
                # Additional fixed interior guard; only reject, never repair.
                for p in [(5,5),(-5,5),(5,-5),(-5,-5)]:
                    if p not in seen and predict(h,p)!=observe(*p):
                        h=None
                        break
            if not h:
                counts[2]+=1
            else:
                counts[int(any(predict(h,p)!=target(*p) for p in HELD))]+=1
        out[name]=counts
    return out


if __name__=='__main__':
    report=evaluate()
    print(report)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(
        fields=['perfect','wrong','no_model'],results=report)))
