# Fixed-state causal writer-gain intervention

Reference mainm ff3e725. Five seeds, 160 original capacity-training updates
each, frozen codebooks and learned writer. For each trained/random embedding,
two matched routes (fixed ID modulo and label-free balanced geometry),
64/256-key cycles and 256-key with 512 additional writes to other keys.
32 worlds per seed/panel; 480 generated episodes, 11,520 arm-world evaluations.
Depth 1/8/32; delayed and recent queries both evaluated on the gap panel.
All 6 writer gain arms see identical observations, fixed matrix memory 65,536
bytes/episode; geometry route table adds 256 static bytes. Overlap gain
computed before observations; cached FP32 rate table would add 1,024 bytes.
All keys normalized. Direct latest-value table is a strong exact control
(256 bytes payload, all queried keys observed, not a general semantic memory).

Overlap gain minimizes the local surrogate (1−β)^2+cβ², with
c=sum of squared correlations with other keys in same bank.
This assumes equal cost and fixed codebook; does not model actual accumulated
errors. No additional trained gate and no answer labels.

Reproduce CPU:
```
PYTHONPATH=src python experiments/writer_saturation/run.py > /tmp/writer.log
PYTHONPATH=src python -m pytest tests/test_writer_saturation.py
```

| 256 active, 32 hops (trained embedding) | learned saturated | fixed .5 | fixed .75 | overlap |
|---|---:|---:|---:|---:|
| fixed route, cycle | 89/160 | 132/160 | 124/160 | 115/160 |
| fixed route, gap | 80/160 | 101/160 | 105/160 | 93/160 |
| geometric, cycle | 160/160 | 160/160 | 160/160 | 160/160 |
| geometric, gap | 155/160 | 156/160 | 157/160 | 155/160 |

On fixed-route cycle .5 beats learned in all five seeds (27,25,26,27,27 vs
17,17,15,20,20). Gap .75 beats learned in all five. This is causal evidence
that writer gain saturation harms fixed-route capacity at this tested load;
the geometry intervention can largely eliminate that penalty. The proposed
overlap heuristic loses to simple fixed gains, and .25 is unreliable.
Sweep is exploratory, not held-out hyperparameter confirmation; no promotion.
Training used known 12-key tasks and inference holds given routing and steps.
No semantic generalization or efficient advantage over exact table.
