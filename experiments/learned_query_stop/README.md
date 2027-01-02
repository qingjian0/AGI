# Learned query selection and return-stack stopping (supplied event graph)

## Motivation and actual mechanism

The preceding learned lexical/frame pipeline still stops at the first
reachable subtraction query. A real called function may return a value
that its caller discards before continuing, and a conditional early
return may select a different value. We isolate this failure with an
explicit event graph: CALL, TAIL, BRANCH, QUERY; generic primitive
actions PUSH, JUMP, NEXT, POP, HALT. A shared small learned controller
receives an operation one-hot, branch predicate and stack-empty bit,
and chooses the action. The interpreter performs that primitive only;
invalid operations reject. It does not supply the correct action or
final output index. A query may halt early if the learned model chooses
HALT even with a nonempty stack; this can be scored as wrong.

The program graph, operation roles, branch predicate, call destinations,
stack manipulation and subtraction operands for each query are supplied.
Training uses exact interpreter trajectory action labels on shallow
programs (depths 1 and 2). Thus this is a controlled event/decision
ablation, not autonomous learning from raw Python bytes, no claim of
self-discovery of control semantics, and not an end-to-end model. Output
selection and stopping are learned; numeric output bytes are generated
by the frozen prior 4,004-parameter recurrence (seed 1583 anchored).
Generic exact interpreter plus that same numeric cell is the strong
upper bound. No private or network source; only fixed generated Python
functions with empty builtins, never externally supplied executable text.

## Matched training and evidence

3 seeds × 3 arms × 250 actual AdamW updates, batch64 = **2,250 updates,
144,000 action-exposures**; same 229 nominal parameters, same initialization
and sampled trajectory schedule per seed. Control arms replace either
stack bit or branch flag with a constant; all remaining model inputs
are unchanged, so the ablation has fewer informative features, not fewer
nominal weights. 9 saved NPZ. Frozen inference caches the model's local
actions over 16 possible feature states per model, never answer labels.
Each program execution still traverses its own event graph.

Independent held data seeds 19301/19303/19309; 96 quadruples per depth,
4 variants each: relevant branch flag swap, nuisance unused values
swap, both, neither. All four generated raw sources have the same
byte multiset, both answers contain a novel digit absent from input.
CPython truth verified against explicit graph oracle. Every full model
runs all 1,536 prompt outputs, strict 384 quadruples; three seeds pooled:

| Depths 1,4,8,16 | free /4608 | strict /1152 |
|---|---:|---:|
| stack-blind |0|0|
| flag-blind |2304|0|
| full controller |4608|1152|
| exact interpreter + same cell (single oracle) |1536/1536|384/384|

All 9 checkpoints independently reloaded in early.py and reproduced
all 13,824 archived primary outputs exactly. Frozen held topology changes
at depth3/12 with **additional halfway early-return branch**, fresh held
data seeds 19921/19927/19933. Each seed×arm evaluates 576 outputs/144
quadruples, 5,184 actual output calls across 9 models. Full 1,728/1,728,
strict432/432; stack-blind0/1,728, flag-blind864/1,728, strict0 both.
No extra optimizer updates. Length/depth extrapolation under the known
primitive actions, rather than general Python execution. Do not
promote the controller to an unrestricted architecture: hand-provided
state/action vocabulary, branch and event graph remain the hard part.

Reproduce from repo root:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_query_stop.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_query_stop.early
PYTHONPATH=src:. python -m pytest tests/test_learned_query_stop.py
```

Raw generated output/predicted operand evidence compressed with mtime=0,
reconstruct source and oracle using the deterministic generators in code.
3 regression tests passed; Ruff clean.
