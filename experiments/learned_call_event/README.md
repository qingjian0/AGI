# Learned tail-call event removes one explicit cue

Previous wrapper role classifier labels a tail return call as "other".
The prior integrated scope chain needed an inference-time lexical tail-call
rule to compile the nested shadow cases. This study adds the missing event
label on the existing wrapper training sources **only during offline training**.
The matched baseline and candidate start from identical seeded weights, both
use 400 generated sibling/dispatch quadruples (1,600 prompts) per seed, half
wrapped. Same minibatch schedule, 240 AdamW steps, 16 prompts per step, 24,848
trainable parameters. Only the target class at the tail callee changes. The
regularizer retains its existing dependence on positive event labels.
There are 960 actual updates and 15,360 presentations across four models.

At eval, learned roles and learned character keys go to the existing
compiler with `tail_call=False` in diagnostics, then the frozen 9-parameter
learned frame scorer and original 4,004-parameter subtraction model.
No explicit tail-call rule, correct operand or output used. Generic lexical
runs, four-space indentation, call-state topology, operation scheduling,
and declaration-to-write law are still explicitly supplied. The model is
not an unrestricted raw-byte learned interpreter.

## Matched held results

Two seeds, same held sources reused between arms. Primary 7,168 actual
arithmetic prompt calls across four models, 1,792 inputs per model. Standard
held families and pass stress reused from earlier independent panel;
fresh formatted-tail and extra nested wrapper tests generated with new
random seeds are independently CPython-verified and preserve exact target
digits/operands. All quadruples still have identical byte bags within a
quad. New held wrappers and formatting never used for training.

| Panel | Baseline free | Candidate free | Strict baseline→candidate |
|---|---:|---:|---:|
| Siblings |576/576|576/576|144→144/144|
| Dispatch |572/576|576/576|143→144/144|
| Deep |552/576|492/576|138→123/144|
| Shadow |0/576|576/576|0→144/144|
| Pass insertion |292/768|448/768|73→112/192|
| Fresh spaced tail |0/256|256/256|0→64/64|
| Fresh extra nested tail |0/256|252/256|0→63/64|

Learning the missing event restores both shadow seeds and new tail forms,
but deep and pass cases still fail. This is a local role-learning result,
not evidence of language semantics or unassisted frame induction.

## Pass augmentation

A second matched-budget experiment uses tail-call labels in both arms.
The baseline is the prior candidate. New candidate injects harmless
`pass` after each function definition in half the same training cases,
with the same 240 updates/seed, initialization and sampled prompt indices
but more source bytes. No new scope family or held prompts provided;
each transformed training source is independently checked with CPython.

| Panel | Tail labels only | Tail labels + pass training | Strict candidate |
|---|---:|---:|---:|
| Siblings |576/576|572/576|143/144|
| Dispatch |576/576|576/576|144/144|
| Deep |492/576|502/576|125/144|
| Shadow |576/576|576/576|144/144|
| Pass insertion |448/768|738/768|184/192|
| Fresh spaced tail |256/256|256/256|64/64|
| Fresh extra nested tail |252/256|208/256|52/64|

Pass exposure improves robustness on targeted pass stress but harms new
nesting and slightly hurts siblings. No general candidate promotion.
Both experiments combined: 1,440 actual AdamW updates, 23,040 prompt
exposures, six saved NPZ weights, 10,752 model-prompt evaluations.
All six weights hash-verified and reloaded; all 10,752 generated outputs and operand records exactly reproduced. All raw outputs retained.

Reproduce:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_call_event.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_call_event.pass_transfer
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_call_event.replay
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_call_event.replay --pass-arm
PYTHONPATH=src:. python -m pytest tests/test_learned_call_event.py
```
