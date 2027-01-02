"""Verify actual saved product/selector weights and source-add hard realization."""
import gzip
import json

import numpy as np
import torch

from agi_ai.learned_product import DigitProduct, HardFrozenAddition
from agi_ai.native_multioperation import SharedDecimalCell
from experiments.learned_product_kernel.multiplicity import candidates
from experiments.learned_product_kernel.run import (
    ROOT,
    add_check,
    digest,
    evaluate,
    load_adder,
    panel,
)


def main():
    torch.set_num_threads(1)
    cases=panel()
    checked=0
    summary=json.loads((ROOT/'results.json').read_text())
    archived=json.loads(gzip.decompress((ROOT/'evidence.json.gz').read_bytes()))
    assert json.loads(json.dumps(cases))==archived['cases']
    for row,raw in zip(summary['rows'],archived['outputs'],strict=True):
        seed=row['seed']
        torch.manual_seed(seed+17)
        m=DigitProduct()
        initial=m.table.detach().argmax(-1)
        path=ROOT/f'{seed}.npz'
        assert digest(path)==row['weight_sha256']
        with np.load(path) as w:
            m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        learned,src=load_adder(seed)
        assert digest(src)==row['source_sha256']
        adder=HardFrozenAddition(learned)
        torch.manual_seed(seed+77)
        random_adder=HardFrozenAddition(SharedDecimalCell(anchored=True))
        table=m.table.detach().argmax(-1)
        exact=torch.tensor([[[(a*b)%10,(a*b)//10] for b in range(10)] for a in range(10)])
        controls={"learned_product_learned_add":(table,adder),
                  "learned_product_random_add":(table,random_adder),
                  "learned_product_reset_add":(table,HardFrozenAddition(learned,recurrent=False)),
                  "untrained_product_learned_add":(initial,adder),
                  "given_digit_table_learned_add":(exact,adder)}
        for k,(t,a) in controls.items():
            stats,preds=evaluate(t,a,cases)
            assert stats==row['metrics'][k] and preds==raw[k]
        assert add_check(learned,adder)==row['add_retention']
        checked+=1
    summary=json.loads((ROOT/'chart_results.json').read_text())
    archived=json.loads(gzip.decompress((ROOT/'chart_evidence.json.gz').read_bytes()))
    assert json.loads(json.dumps(cases))==archived['cases']
    for row,raw in zip(summary['rows'],archived['outputs'],strict=True):
        seed,mode=row['seed'],row['mode']
        m,src=load_adder(seed)
        assert digest(src)==row['source_sha256']
        torch.manual_seed(seed+28)
        random_model=SharedDecimalCell(anchored=True)
        adder=HardFrozenAddition(m if mode=='learned' else random_model)
        path=ROOT/f'{seed}_chart_{mode}.npz'
        assert digest(path)==row['weight_sha256']
        with np.load(path) as w:
            chart=torch.from_numpy(w['chart'])
        table=candidates(adder)[:,chart.argmax(-1)]
        stats,preds=evaluate(table,adder,cases)
        assert stats==row['metrics'] and preds==raw
        assert add_check(m,HardFrozenAddition(m))==row['add_retention']
        checked+=1
    print('exact replay of all',checked,'new checkpoints and all 16,128 arithmetic output records')


if __name__=='__main__':
    main()
