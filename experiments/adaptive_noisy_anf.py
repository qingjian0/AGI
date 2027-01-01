import math
import random

def run(trials=2000):
    rng=random.Random(2027)
    for p in (.05,.1,.2):
        h=math.ceil(math.log(9300)/math.log((1-p)/p))
        hits=cost=0
        for _ in range(trials):
            ok=True
            for _ in range(93):
                s=0
                while abs(s)<h:
                    s+=1 if rng.random()>=p else -1
                    cost+=1
                ok &= s>0
            hits+=ok
        print(p,h,hits,trials,cost/trials)
if __name__=='__main__': run()
