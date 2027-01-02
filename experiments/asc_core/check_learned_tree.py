"""Run python check_learned_tree.py beside learned_tree.py."""
from itertools import product
from random import Random
from learned_tree import TREES, fit, oracle, program


def check():
    rng = Random(98431)
    n = 0
    for shape, pos, a, b in product(TREES, range(3), range(5), range(5)):
        ops = [a,b]
        ops.insert(pos,5)
        w = (2,-1,3,-2)
        fn = program(shape,ops,w)
        for x in product((-4,0,7),repeat=4):
            assert fn(x) == oracle(shape,ops,w,x)[0]
            n += 1
    assert fit([(i,0,i) for i in range(8)]) is None
    bad = 0
    for _ in range(1024):
        w = tuple(rng.randint(-10,10) for _ in range(4))
        c,u,v,t = w
        def obs(x,y):
            return x,y,c+u*x+v*y+t*x*y+max(0,x-3)
        support = [obs(x,y) for x,y in product((-3,3),(-3,-1,1,3))]
        assert fit(support)==w
        bad += int(obs(4,0)[2] != c+4*u)
        assert fit(support+[obs(4,0)]) is None
    print(n,bad)


if __name__ == '__main__':
    check()
