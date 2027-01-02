# Raw name relation transfer and length dilution

Scope: a learned scorer for **provided newest-first local write histories**,
not a Python parser, scope resolver, or autonomous semantic model. Input is
the query name and candidate writer names as raw UTF-8 bytes. Identifiers
and trace frames are segmented externally. Age, alignment by character
position, shared embeddings, and symmetry are explicit inductive biases.
No bitwise name difference, equality flag, AST roles, or pretrained weight
is supplied to the model at inference.

## Training

Three independent random initialization/ordering seeds 17491,17497,17509.
Each model has 3,733 trainable parameters: 257 byte embeddings, symmetric
absolute mismatch and product features pooled across positions, and a
shared MLP with age. Source examples are real NAME-token histories from
six CPython standard library files (8,236 eligible sampled examples);
the target is 1,549 actual local STORE_FAST/LOAD_FAST history examples
from distinct runtime module workloads. Offline labels select the most
recent matching name; the target labels come from CPython trace. Source
tokenization and trace history are external, not learned. Source has
overlap with some *training* runtime modules but held modules are outside
both training sets. JSON records source hashes, CPython files, exact data
hashes, each weight hash; no external user data.

Matched 32-example batches, AdamW .003, per seed four arms:

- fresh60: 60 target updates only (short exposure reference).
- related: 180 source + 60 target updates.
- shuffled: same 180 source examples but deliberately wrong pointer labels
  + same 60 target updates.
- target240: 240 target updates, matching total update budget.

The final 60 target batches are identical within seed. Three seeds and
all arms: 2,340 actual updates, 74,880 example exposures, 12 trained weights.
The comparison is equal updates rather than equal byte count or wall time.
No model is selected by held outcomes.

## Independent held panels

Five effective independent stdlib source modules, 2,500 NAME
histories; 897 actual runtime history16 and 861 history64 samples
from three held modules; 897 independent label-preserving within-episode
bijective renamings of history16. Total 5,155 cases/model. (The rename
audit reuses the runtime16 labels; not an independent set of programs.)
Held sampling is capped per module; runtime heavily represented by
difflib, not broadly representative of Python. Exact symbolic most-recent
matching is perfect by construction. Recent-only baseline: source177/2500,
runtime16 271/897, runtime64 350/861, renamed271/897.

| equal-mean architecture | source/7500 | runtime16+renamed/5382 | runtime64/2583 |
|---|---:|---:|---:|
| fresh60 | 7497 | 5382 | 2579 |
| related | 7485 | 5380 | 2575 |
| shuffled | 7496 | 5382 | 2578 |
| target240 | 7483 | 5379 | 2575 |
| explicit most-recent name match | 7500 | 5382 | 2583 |

Actual model gains relative recent-only are substantial, but a 60-update
fresh model is already near ceiling. Related transfer *does not improve*
target or previous source panels; even wrong pretraining was overwritten.
Thus no positive transfer claim. Original input names are usually easy
to distinguish, and the baseline rule is much simpler than the model.

## Frozen stress and pooling mechanism

The original mean character distance is

`d(q,w)=sum_j |E(q_j)-E(w_j)| / number_of_occupied_positions`.

For one differing character in an otherwise identical long identifier,
this expression decreases as 1/length, so a recent near-match can outrank
an older exact match. The opt-in **max** mismatch pool keeps the largest
learned coordinate difference regardless of length. The product feature
and all weights remain unchanged. This is a fixed inference-only geometry
change, proposed after seeing original near-ceiling results, not a learned
new operation or a blind held confirmation.

Fresh held trace episodes (new sample cap400/module, labels preserved)
were renamed bijectively to same-prefix near-colliding identifiers of
8,32,48 bytes. Same real trace history and labels, synthetic adversarial
names. There are 958 trace episodes per width, 2,874 per frozen model, and
12 frozen models: 34,488 model-example predictions per pooling mode.
All symbolic reference answers exact. Aggregate across 12 weights:

| name width | mean | max | total |
|---|---:|---:|---:|
| 8 | 8912 | 11485 | 11496 |
| 32 | 4678 | 11488 | 11496 |
| 48 | 4114 | 11493 | 11496 |

Within the 3 fresh60 weights, mean5217→max8622/8622;
related3753→8608; shuffled4960→8622; target2403774→8614.
All twelve unchanged-weight max scorers also yield 5,155/5,155 on the original held panels (61,860/61,860 aggregate), versus near-ceiling mean. All twelve weight hashes and original mean counts replay exactly.
Thus the max geometry recovers long near-match behavior, whereas longer
training with mean pooling can worsen it. This is not a universal proof:
coordinate max can lose multi-character graded similarity, and the hard
byte equality rule remains simpler and exact. No scope/call or output
execution claim follows. The max pool remains an **opt-in** raw name scorer
in `src/agi_ai/raw_name_relation.py`, not a replacement for the unified
cognition model/default. Original default mean remains unchanged. No
additional gradient updates in frozen evaluation.

## Reproduction

Use CPython 3.12 (runtime traces vary with interpreter version), CPU PyTorch,
numpy and a fresh environment. Data regenerated from local Python standard
library and fixed workloads; all source and trace file hashes recorded.
The experiments archive no external raw source text.

```sh
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.raw_shared_relation_transfer.run
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.raw_shared_relation_transfer.replay
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.raw_shared_relation_transfer.adversary
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_raw_shared_relation_transfer.py
```

No paid resources, no external pretrained parameters. Model can score
provided raw aligned names but not independently infer lexical boundaries,
scope stack, return/call relations, computation, or program semantics.
