"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.transfer_repeat"""
from concurrent.futures import ProcessPoolExecutor
import json
from .test_graph_transfer import fresh, np, ROOT, START, LINE, batch, measure, compile_scores, rr
from .graph_transfer import train


def evaluate(seed):
    data,groups,hashes=fresh()
    p=START if seed==0 else train(seed,'shared')
    old=[*p[:2],*rr.BASE[2:]]
    order=np.linspace(0,440,72,dtype=int)
    used=batch(data,order,compile_scores(old,1),LINE,'long')
    return dict(seed=seed,total=measure(data,used),
                by_file={k:measure(data[groups==k],used[groups==k]) for k in sorted(set(groups))},
                hashes=hashes if not seed else None)


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        results=list(pool.map(evaluate,[0,*range(8411,8419)]))
    print([r['total'] for r in results])
    (ROOT/'transfer_repeat.json').write_text(json.dumps(results))
