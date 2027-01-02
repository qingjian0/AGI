# Frozen learned components connected in a single execution chain

The point of this integration is to check that improvements survive when
the learned lexical event reader, learned frame router and learned arithmetic
cell are composed, rather than only tested separately. No new optimizer
updates. Load lexical weights (two seeds, original and wrapper-augmented),
two independently trained 9-parameter FrameRouter variants per seed
(no variable declaration identity vs per-variable declaration identity)
and the frozen 4,004-parameter decimal cell. Learned lexical roles and
name similarity determine event inputs; predicted literal slots are the
only inputs to subtraction.

**Explicit priors:** generic lexical segmentation, line boundaries and
four-space indentation; compile a function tree and execute supplied
call/return scheduling; nonlocal declaration event maps to an UP write;
first ordinary write declares a slot, later ordinary writes overwrite it;
the first reachable two-operand query is the requested subtraction. The
frame router learns destinations under this imposed event grammar.
No AST, literal spelling equality, reference operand, answer or answer
length at candidate execution. This only supports the controlled fixture
grammar; it is not a general Python interpreter. For the final ablation
one additional explicit tail-call event recognizes the token pattern
`return <name>()`, where the callee is still selected using learned key
geometry. This ablation is deliberately NOT claimed as autonomous learning.

Two lexical/frame seed pairs, 288 standard quadruples (1,152 inputs) and
96 pass-insertion quadruples (384 inputs) per model. Three routing arms,
three compiler/lexical conditions, 27,648 arithmetic prompt calls total;
if malformed learned events are rejected, the cell receives an empty prompt
and does not hallucinate a numeric result. Same original held data as the
prior fixture studies, not fresh independent generalization. Exact stack
is a same-compiled-event comparison; it is distinct from CPython reference.

| Candidate, standard panel | free exact /2304 | strict /576 |
|---|---:|---:|
| original lexical, learned no-decl |1704|426|
| original lexical, learned declared |1704|426|
| wrapper lexical, learned declared |1700|425|
| wrapper + explicit tail-call, no-decl |1700|425|
| wrapper + explicit tail-call, declared |2276|569|
| wrapper + explicit tail-call, exact stack |2276|569|

Shadow where outer names are redeclared inside a second frame:
original and wrapper without tail event 0/576; wrapper with tail event,
no-decl 0/576, per-name declared learned router 576/576, exact compiled
stack 576/576 (strict144/144). The wrapper role reader correctly labels the
internal subtraction after augmentation but does not emit the missing
tail-call event; without supplying that event it cannot reach the query.
With the same explicit control, learned declaration identity is necessary
in this ablation and the learned router matches the explicit stack.

Pass stress: 288→292→392/768 (strict72→73→98/192) for learned declared;
seed difference remains large (8/384 vs 384/384 with tail-call prior).
The simpler earlier factorized readout reaches 768/768, because it avoids
full call sequencing. Thus that earlier isolated success does not transfer
wholesale to the integrated compiler, and this new chain is not promoted
as a default architecture. Next focus: learn missing call/event and frame
boundary transitions, reduce lexical and control priors under independent
template generalization; preserve arithmetic and learned routing advantages.

Three actual frozen runs and complete compressed output/operand evidence:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_learned_chain.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_learned_chain.run --wrapper
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_learned_chain.run --wrapper --tail-call
```
