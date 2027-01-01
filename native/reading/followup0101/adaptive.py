"""Noiseless finite-grammar query comparison. No training or external data."""
import csv
from collections import Counter
from grammar122 import make_data

masks = [m for m, _ in make_data()]
n = len(masks)
assert n == len(set(masks)) == 456
fixed = [[] for _ in range(17)]
for subset in range(1 << 16):
    groups = len({m & subset for m in masks})
    fixed[subset.bit_count()].append(groups)

# Each leaf contains a set of equally likely hypotheses. Pick the most balanced
# unqueried input, breaking ties by index. Stop when the hypothesis is unique.
leaves = [masks]
rows = []
for budget in range(17):
    counts = fixed[budget]
    rows.append(dict(budget=budget, fixed_random_accuracy=sum(counts)/len(counts)/n,
                     fixed_best_accuracy=max(counts)/n,
                     fixed_best_unique_fraction=None,
                     adaptive_accuracy=len(leaves)/n,
                     adaptive_unique_fraction=sum(len(v)==1 for v in leaves)/n))
    new = []
    for candidates in leaves:
        if len(candidates)==1:
            new.append(candidates)
            continue
        splits = [[m for m in candidates if (m>>j)&1] for j in range(16)]
        j = min(range(16), key=lambda j: abs(len(candidates)-2*len(splits[j])))
        yes = splits[j]
        no = [m for m in candidates if not ((m>>j)&1)]
        assert yes and no
        new.extend([yes,no])
    leaves = new
# Best fixed subset can be selected for maximum singleton fraction, separately
# from accuracy, so compute and label the two optima separately.
for row in rows:
    k = row['budget']
    best = 0
    for subset in range(1 << 16):
        if subset.bit_count() == k:
            freq = Counter(m & subset for m in masks)
            best = max(best, sum(v==1 for v in freq.values()))
    row['fixed_best_unique_fraction'] = best/n
with open('results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
for row in rows:
    if row['budget'] in (4,6,8,10,12,14,16):
        print(row)
