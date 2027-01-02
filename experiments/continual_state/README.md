# Constrained rehearsal through prompt-state coverage

A small, testable alternative to static replay weights or Adam proposal
filters. From a finite bank of old string-operation episodes, choose the same
number of retained examples per old operation family using one of:

* Uniform: stratified random selection.
* Histogram: farthest-first coverage of normalized observed-byte counts.
* State: farthest-first coverage of normalized concatenated final and mean
  learned prompt states from the inherited CopySequence model; no answer
  bytes are read when constructing the representation.

For cosine distance `d(x,y) = 1 - cosine(x,y)`, begin with the same random
example in each family and iteratively add the point that maximizes its
minimum distance to the selected points.
Each arm uses the same available episode bank, retained episode count,
family schedule, sampled slot sequence, novel CPython casing calls,
auxiliary code/semantic/memory/correction supervision and optimizer
settings. Only the retained old examples differ.

This is **buffer selection**, not a new autonomous operation or a universal
continual-learning algorithm. Family balance is supplied to every arm; only
within-family geometry changes. The model is inherited from the previous
native CopySequence training experiment, not an external pretrained model.
The candidate bank and geometric computation add preparation cost; selection
uses full candidate prompts, and example lengths and replay target-byte
counts may differ despite matched episode counts. The reported selected
prompt/result payload is a logical buffer size, not peak memory or
serialization overhead. Geometry coverage is measured on the bank used to
select it and therefore is not an independent capability improvement.

Held free generation stops on model-generated newline or the fixed 24-byte
cap with no answer length provided. Old auxiliary single-byte tasks use the
existing masked-span diagnostic; this is not full unbounded generation.

Reproduce from the repository root:

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:. python -m experiments.continual_state.run --steps 36
PYTHONPATH=src:. python -m pytest tests/test_continual_state.py
```

Raw per-family answers, generated predictions, bank indices, hashes,
retention sizes, and all actual per-arm updates are in `results.json`.

## Actual CPU results

Two data-order seeds, one inherited initialization, 36 AdamW updates per arm
(216 actual optimizer updates, six saved checkpoints). Each arm retains
20 of 80 candidate episodes (four per each of five families), replays
180 old episodes and trains on 144 new calls. All modes observe 2 auxiliary
examples per task per update. No paid compute.

Lower BPB (bits per answer byte) is better. State radius is the mean
across families of the maximum cosine distance to the closest retained
hidden state, measured on the candidate bank.

| Seed | Replay | Old copy BPB | Novel held BPB | State radius | Old code BPB | Replay target bytes |
|---|---|---:|---:|---:|---:|---:|
| 941 | uniform | 2.5673 | 3.7556 | 0.003972 | 4.1050 | 2632 |
| 941 | histogram | 2.5837 | 3.7608 | 0.003540 | 4.1016 | 2570 |
| 941 | state | 2.5721 | 3.7698 | 0.001938 | 4.1025 | 2742 |
| 947 | uniform | 2.6256 | 3.6276 | 0.002596 | 4.1723 | 2640 |
| 947 | histogram | 2.6339 | 3.6484 | 0.002401 | 4.1714 | 2668 |
| 947 | state | 2.6144 | 3.6381 | 0.001869 | 4.1722 | 2682 |

Warm old copy BPB is 2.5234; warm novel held BPB is 4.9839.
All arms return zero exact free outputs on the old copy panel (48 calls),
seen new panel (24 calls), and held novel panel (24 calls) for each seed.
No mechanism is promoted on this evidence. The state selection improves
its in-bank state coverage by construction; it does not establish better
retention or generation.

Three targeted tests pass, including a query-answer perturbation test
that confirms the representation cannot read the withheld query result.
