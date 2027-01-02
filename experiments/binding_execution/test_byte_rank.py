"""Regression for finite, nonempty lowercase keys and present queries."""
import json
from pathlib import Path

import numpy as np

from .byte_rank import retrieve, train


def test_report():
    data=json.loads(Path(__file__).with_name('byte_rank.json').read_text())
    assert len(data['runs'])==16
    for run in data['runs']:
        bit,age=run['weights'][-1]
        # Normalized position differences are strictly below 1.
        # Any different key costs at least one bit. Ties favor newer writes.
        assert -bit>age>0
        assert all(row[0] for row in run['stress'].values())
        assert all(row[0]==[48,48,192] for row in run['counts'].values())


def test_new_seed():
    models,_=train(31299)
    rng=np.random.default_rng(791)
    for n in (4,33,257,8192):
        for _ in range(16):
            keys=rng.choice([b'a',b'aa',b'aaa',b'ab',b'q',b's',b'xyz'],n).tolist()
            keys[:2]=[b'q',b'aa']
            keys[-1]=b's'
            p=b''.join(k+b' = 11\n' for k in keys)+b'q-aa => '
            reads=retrieve(p,models)
            assert list(reads[0])==reads[-1]


if __name__=='__main__':
    test_report()
    test_new_seed()
