"""Matched-cost path-posterior audit stress under revisions and correlated bias."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from agi_ai.path_uncertainty import allocate, posterior, walk


def report(rng, truth, regime, size):
    other = (truth + rng.randrange(1, size)) % size
    cut = rng.randrange(1, 9) if rng.random() < .25 else 0
    if regime == 'late' and cut:
        cut = rng.choice([7, 8])
    shared = regime in ('shared', 'coupled') and rng.random() < .05
    seq = tuple(other if ((t < cut) ^ (rng.random() < .1) or shared) else truth
                for t in range(9))
    return seq, other if shared else None


def pattern(seq):
    return ''.join('1' if x == seq[-1] else '0' for x in seq)


def fit():
    rng = Random(8100)
    counts = defaultdict(lambda: [1, 2])
    for _ in range(100000):
        seq, _ = report(rng, 0, 'mixed', 128)
        row = counts[pattern(seq)]
        row[0] += int(seq[-1] == 0)
        row[1] += 1
    return {k: a/b for k, (a,b) in counts.items()}


def overwrite(rows, start, audit, budget, mode):
    values = [max(range(len(p)), key=p.__getitem__) for p in rows]
    confidence = [p[k] for p,k in zip(rows,values,strict=True)]
    checked = set()
    for _ in range(budget):
        path = walk(values, confidence, start).path
        candidates = [k for k in path if k not in checked] if mode == 'path' else []
        if not candidates:
            candidates = [k for k in range(len(rows)) if k not in checked]
        # Strong path-ranked baseline: highest estimated risk on current path,
        # and global risk if path audit exhausted.
        k = min(candidates, key=confidence.__getitem__)
        values[k] = audit(k)
        confidence[k] = .98
        checked.add(k)
    return walk(values, confidence, start)


def main():
    model = fit()
    results = []
    for seed in (13, 29, 47, 71, 101):
        for depth in (12, 48, 96):
            for regime in ('mixed','late','shared','coupled'):
                rng = Random(seed*100000 + depth*100 + ('mixed','late','shared','coupled').index(regime))
                scores = defaultdict(Counter)
                for _ in range(6):
                    chain = rng.sample(range(128), depth+1)
                    truth = [rng.randrange(128) for _ in range(128)]
                    for i,node in enumerate(chain):
                        truth[node] = chain[min(i+1,depth)]
                    observations = [report(rng,t,regime,128) for t in truth]
                    ps = [posterior(s,model.get(pattern(s),.5),128) for s,_ in observations]
                    # Deterministic shared per-key random tapes across policies.
                    tape_seed = rng.randrange(10**9)
                    for budget in (32,64):
                        for mode in ('path','global'):
                            for variant in ('bayes','overwrite'):
                                noise_rng = [Random(tape_seed+k) for k in range(128)]
                                def audit(k, noise_rng=noise_rng, observations=observations,
                                          truth=truth, regime=regime):
                                    # Oracle noise is independent except in coupled regime,
                                    # where persistently wrong reports share wrong audit answers.
                                    alt = observations[k][1]
                                    if regime == 'coupled' and alt is not None:
                                        return alt
                                    r = noise_rng[k]
                                    if r.random() < .02:
                                        return (truth[k]+r.randrange(1,128))%128
                                    return truth[k]
                                if variant == 'bayes':
                                    answer,calls = allocate(ps,chain[0],audit,budget,.02,mode=mode)
                                    assert len(calls) == budget
                                else:
                                    answer = overwrite(ps,chain[0],audit,budget,mode)
                                for threshold in (0., .5, .8, .95):
                                    label = f'{variant}_{mode}_{budget}_{threshold}'
                                    row = scores[label]
                                    accepted = answer.answer is not None and answer.confidence >= threshold
                                    correct = answer.answer == (chain[-1],depth)
                                    row['correct' if accepted and correct else 'wrong' if accepted else 'abstain'] += 1
                                    row['calls'] += budget
                results.append({'seed':seed,'depth':depth,'regime':regime,'scores':scores})
    Path(__file__).with_name('results.json').write_text(json.dumps(results,indent=2)+'\n')
    for regime in ('mixed','late','shared','coupled'):
        print(regime)
        for name in ('overwrite_global_64_0.0','overwrite_path_64_0.0','bayes_global_64_0.0',
                     'bayes_path_64_0.0','bayes_path_64_0.5','bayes_path_64_0.8','bayes_path_64_0.95'):
            sums = Counter()
            for row in results:
                if row['regime']==regime:
                    sums.update(row['scores'][name])
            print(name, dict(sums))


if __name__ == '__main__':
    main()
