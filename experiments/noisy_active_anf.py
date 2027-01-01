import random
import math

def run(trials=2000):
    rng=random.Random(2027)
    for p in (.05,.1,.2):
        for r in (1,3,5,9,15):
            q=sum(math.comb(r,i)*p**i*(1-p)**(r-i) for i in range(r//2+1,r+1))
            hits=sum(all(rng.random()>=q for _ in range(93)) for _ in range(trials))
            print(p,r,hits,trials,round((1-q)**93,6))
if __name__=='__main__': run()
