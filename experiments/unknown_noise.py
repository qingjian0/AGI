import math
import random


def run(trials=2000):
    for p in (.05,.1,.2,.3):
        rng=random.Random(2027)
        hits=cost=0
        for _ in range(trials):
            ok=True
            for _ in range(93):
                s=n=0
                while True:
                    n+=1; s+=1 if rng.random()>=p else -1
                    if abs(s)>=math.sqrt(2*n*math.log(2*93*n*(n+1)/.01)):
                        break
                ok &= s>0; cost+=n
            hits+=ok
        print(p,hits,trials,cost/trials,flush=True)
if __name__=='__main__': run()
