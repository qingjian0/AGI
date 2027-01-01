# Shared-model capacity and learned causal copy

A model that generates new UTF-8 bytes from raw observations should also be
able to reproduce input content while predicting the effect of a real
transformation. The same 256-byte output distribution is used for both code
prediction and supervised behavior. A learned scalar mixture of a normal
decoder and a causal query-key pointer distribution can copy any byte seen in
the prefix. No task ID, parsed fields, token roles or answer construction are
supplied. This is a standard pointer-generator idea, not a claim of novel
mathematics. Copying is only a possible component of semantic understanding.

Three fresh randomly initialized models:
- UnifiedSequence delta width 32 (29,409 parameters).
- UnifiedSequence delta width 64 (83,137 parameters).
- Shared CopySequence width 31 (30,080 parameters, 2.28% more than delta32).

For each of two initialization/data seeds, all arms receive the identical
samples and exact number of AdamW updates. Increasing width or adding a dense
pointer changes work per step; this is exposure-matched, not equal-FLOP.
The pointer implementation is quadratic in sequence length, has no streaming
cache, and does not preserve the constant-size prefix-state property of the
base delta operator.

The offline oracle executes only allowlisted CPython string/path functions.
Training uses five built-in string transformation functions: removeprefix,
removesuffix, replace, join and partition. Each example includes the actual
installed docstring's first line, two short sampled executions and a query.
The paired query changes output but preserves the entire prompt byte
multiset. Training nonce words have length 2–3; same-family evaluation uses
longer 4–5 letter nonce words. Held functions are operator.concat,
ntpath.basename, and ntpath.dirname; their families are absent from training.
The prior independent calendar.weekday/string.capwords/textwrap.shorten
source-and-call panel is also evaluated, without any answer access. The
source separation is function/module-level, not an independent language
ecosystem. All are generated calls to real Python APIs, not natural-language
comprehension or arbitrary program execution. Prompts and source hashes
are pinned in results.json. These data and model weights are produced from
scratch; there is no external pretrained backbone.

The same model trains on code windows from seven CPython modules, with the
previous held-module 32-byte overlap screen, and the previous synthetic
memory/correction and Boolean diagnostic datasets. Rehearsal weights:
0.50 real transformations, 0.25 code, 0.05 Boolean, 0.10 memory, 0.10
correction. No task-specific head. Because all arms start from scratch,
the prior tasks measure simultaneous capability, not checkpoint retention.
The evaluation includes mean teacher-forced answer BPB, true-versus-
counterpart answer rank, complete free generation (fixed 24-byte limit;
stop only on generated newline), and both members exact. In-context nearest
demonstration is a simple comparator; it does not compute the function.
An offline true interpreter computes reference labels, not model outputs.
The copy branch is also disabled during held evaluation as a mechanism
ablation.

Reproduce (CPU; one thread; no paid compute):

```bash
PYTHONPATH=src:. python -m experiments.adaptive_cognition_training.run --steps 140 --seeds 283 293
PYTHONPATH=src:. python -m pytest tests/test_adaptive_cognition_training.py -q
ruff check src/agi_ai/adaptive_cognition_training.py tests/test_adaptive_cognition_training.py experiments/adaptive_cognition_training/run.py
```

The three first-seed weights are reloaded and checked against the exact prior
task panel metric. Deterministic sample seeds, total target bytes, execution time, held
outputs and objective curves are recorded.

## Results

Completed 840 actual AdamW updates, six arms (two seeds × three modes ×
140 updates). Across all six arms: 52,695 supervised behavior target bytes,
430,080 code target bytes, and 3,360 bytes for each Boolean/memory/correction
diagnostic. The two seeds are evaluated on identical fixed panels; pooled
counts below are repeated model-panel evaluations, not 96 distinct held
examples. Seen-long has 80 examples per run, held families 48, independent
source 24.

| Metric (delta32 / delta64 / copy31) | Delta32 | Delta64 | Copy31 |
|---|---:|---:|---:|
| Held code BPB | 4.0572 | 3.7480 | 3.9389 |
| Seen-long macro answer BPB | 3.8781 | 3.8486 | 2.3843 |
| Seen-long both-answer rank / 80 | 1 | 0 | 60 |
| Held-family macro answer BPB | 3.7210 | 3.5799 | 2.5898 |
| Held both-answer rank / 48 | 0 | 0 | 15 |
| Held actual complete generation / 96 | 0 | 0 | 0 |
| Independent source both-answer rank / 24 | 1 | 0 | 6 |
| Independent source complete generation / 48 | 0 | 0 | 0 |
| Synthetic memory correct / 64 | 11 | 19 | 31 |
| Synthetic correction correct / 64 | 14 | 16 | 20 |

The copy head's learned prefix distribution improves teacher-forced
conditional scoring and changed-answer ranking, even though wider vanilla
delta actually predicts code more accurately. Turning off copy at inference
changes held macro answer BPB from 2.5898 to 6.2422 and both-answer ranking
from 15/48 to 0/48. This ablation removes the trained head, not a matched
retraining comparator.

A non-training diagnostic (`python -m experiments.adaptive_cognition_training.diagnostic`)
uses first-seed weights and 60 of the same-length calls excluded from all 1,680
unique training query/demo calls, not just those present in the held families.
Both-answer rank / 30: 0 / 0 / 24. Macro answer BPB 3.2892 / 2.9706 / 1.5782.
Yet all three models generate exactly 0/60, even though every answer byte
appears somewhere in its prompt (634/634 short, 1166/1166 seen-long, 428/428
held). Having each byte in the prefix is a support condition, not proof the
model can select or compose the right output. Attribution to a generalized
operator is unproven; teacher forcing provides the correct or foil earlier
answer bytes during scoring. The actual greedy evaluation provides neither.

No candidate should be promoted. A valuable follow-up is a sequence-level
learning signal that reduces the gap between teacher-forced ranking and
uncued output generation without giving the model explicit roles or
execution results at inference.
