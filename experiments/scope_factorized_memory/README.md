# Factorized lexical scope memory: conditional learned event extraction

This deliberately **supplies generic lexical run segmentation**, supervises
event roles offline, and supplies a restricted symbolic scope transition.
It tests whether learned event extraction and shared character keys can
drive the previously trained decimal cell, not autonomous Python execution
or a unified architecture promotion.

## Method and budgets

Two independent random-init/data seeds 1823 and 1831, each 24,848 trainable
parameters. Each uses 400 fresh generated sibling + dispatch quadruples,
1,600 prompts, 240 AdamW updates of batch 16, 3,840 presentations per seed
(480 updates / 7,680 presentations total). No overlap with held prompts.
Offline labels from generated source mark def/decl/call/write/value/ordered
query tokens; contrastive loss separates different supervised role tokens
in a learned character key metric. Two local convolution layers classify
events, without a runtime AST or parser. Generic lexer groups letter runs,
digit runs and punctuation; fixed max run capacity12. The learned key
shares a character embedding and positional concatenation across all
instances. Identical inputs necessarily have identical deterministic keys.

Inference predicts event roles and keys only from source. A **given**
transition associates a declaration with the nearest earlier predicted
definition; it matches active calls by cosine similarity >=.995, then
selects the last matching write for that declared variable and the next
most recent write for the other. This is a restricted fixed scope-update
law with ordered query heads and decimal format prior. It does not infer
new language execution rules. Ambiguous predictions abstain; the learned
frozen 4,004-parameter subtraction cell sees only predicted values in its
flat input format, with a fixed cap16 and no true output tokens/length.

Matched readout controls reuse the very same weights, labels, examples,
parameter count and calls: first declaration (ignore call) and last-write
(ignore scope). They do not introduce new optimization runs. The exact
called-declaration hand rule in scope_acceptance already scores 100%;
this learned component has **not exceeded it**.

## Actual held results

3 held data seeds, 72 quads / 288 unique prompts per family. Siblings,
dispatch same training family; deep and shadow are entirely omitted from
training. Main table aggregates 2 models x 3 readouts, identical held data.
The same learned lexical-event model distinguishes the source interference
when the supplied state update is applicable.

| Family | Factorized exact / strict | First decl | Last write |
|---|---:|---:|---:|
| siblings | 576/576;144/144 | 192/576;48/144 |0 |
| dispatch | 576/576;144/144 | 192/576;48/144 |0 |
| deep | 576/576;144/144 | 192/576;48/144 |0 |
| shadow | 0/576;0/144 |0 |0 |
| pass insertion stress | 412/768;103/192 |156/768;39/192 |0 |

Pass insertion inserts a harmless pass after every generated def line,
re-executes restricted generated code in CPython to verify targets, and
inherits the underlying held worlds (not an independent generated world
count). Results varied: seed1823 124/384, seed1831 288/384. Main includes
9,216 model prompt evaluations across 2 weights, 3 frozen readouts and
1,536 prompt variants (valid operands only trigger actual arithmetic;
invalid pairs abstain and become empty output). Scores are actual free
outputs, not teacher-forced. Per-prompt predictions in evidence.json.gz.

## Frozen negative audits

Two models reloaded; their complete standard-panel prediction records
matched saved records exactly. Replace the learned key with a fresh,
same-initialization character embedding/projector, leaving trained event
logits unchanged. On all four standard held families, **random keys and
trained keys yield identical exact and strict counts** (same 864/1,152 per
seed). New adversarial names share the common six-letter prefix zzzzzz
and differ only in last letter. CPython verifies all renamed fixtures;
each weight scored 432/432 (strict108/108) using either learned or random
keys. Thus the contrastive key-learning claim is unsupported: deterministic
random key identity suffices for this controlled lookup. In particular
this is not evidence of learned semantics via key geometry. These audits
add 6,336 model prompt evaluations but no optimizer steps.

Shadow diagnostic with offline labels: each seed has 288 true left
query-role tokens and predicts 544 / 572; extra tokens in the new wrapper
return cause ambiguity. Right-role correct 40/288 and 280/288 respectively.
No shadow output, so fixed readout cannot compensate for the learned
role-extraction failure. The pass stress also reveals format brittleness.
No stable end-to-end benefit or shared language retention was established;
no promotion to default architecture.

## Reproduction

From repo root with CPU Torch/NumPy and prior frozen cell weights:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_factorized_memory.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scope_factorized_memory.audit
PYTHONPATH=src:. python -m pytest tests/test_scope_factorized_memory.py
ruff check experiments/scope_factorized_memory tests/test_scope_factorized_memory.py
```

Two NPZ state dictionaries, summary and compressed evidence carry weight
and evidence SHA256. Three targeted tests passed; Ruff clean. Because the
role classifier is local and the scope algorithm fixed, unseen structures
and general language remain open.
