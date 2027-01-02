"""Exhaustive bounded check for the two remaining precedence conventions."""
from itertools import product

from .answer_only import BANK, lex, run, worker


def test_equivalence():
    assert len(BANK)==936
    rules=[(1,0,0,(0,1,2),p) for p in ((0,0,1),(0,1,2))]
    for ops in product('+-*',repeat=5):
        for vals in product(range(3),repeat=3):
            env=dict(zip('abc',vals))
            expression='a'+''.join(op+k for op,k in zip(ops,'bcaab'))
            prompt=''.join(f'{k}={v}\n' for k,v in env.items())+expression
            expected=eval(expression,{'__builtins__':{}},env)
            assert all(run(lex(prompt.encode()),h)==expected for h in rules)


if __name__=='__main__':
    test_equivalence()
    for seed in (8119,8123,8147,8161):
        row=worker(seed)
        print(seed,[row[k]['balanced']['worst'] for k in ('plain','coded')])
