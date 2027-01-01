import random
from collections import Counter

import pytest

pytest.importorskip("torch")

from experiments.source_joint_transfer.run import FAMILIES, examples, pair


def test_source_train_pairs_and_labels_are_matched():
    for function in FAMILIES:
        rng = random.Random(913)
        calls, returns = pair(rng, function)
        assert Counter(calls[0]) == Counter(calls[1])
        assert returns[0] != returns[1]
        # Matched generation reuses RNG as actual experiment does.
        a = examples(random.Random(914),function,True)
        b = examples(random.Random(914),function,False)
        assert [y for _,y in a] == [y for _,y in b]
        assert [y for _,y in a[1::2]] in ([b"0",b"1"],[b"1",b"0"])
        assert all(x.endswith(z) for (x,_),(z,_) in zip(a,b,strict=True))
