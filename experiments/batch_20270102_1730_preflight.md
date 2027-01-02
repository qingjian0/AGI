# Main-chain preflight: runtime reproducibility and scope-sensitive execution

Base f85fa3753f3dd4b6c71b71a1b979e305191ed37c, inherited concurrent
runtime and graph research from the separate manual conversation.
Previous cf66e46 green report was correct for its commit; the subsequent
development lint gate failed (53267827480), and neural 508 tests passed.
Only the default main branch is modified; the independent ASC branch is
untouched. No paid GPU, no external pretrained models, no new course numbers.

## Reproducibility repair

Commit 8e451b3d075a9db502827a8458af5e72036c44be fixes 36 Ruff findings
and adds a workload capture regression test. All six blobs were verified
on the remote. A genuine generator bug is exposed: when workloads are
collected before execution, the original closures reuse the final loop value,
and 366 of 384 results differ from immediate execution. Explicit capture
preserves all 384 immediate results and makes all deferred results match.
collect(16)=4,722, collect(64)=21,736 exact records, 12 standard-library file
fingerprints identical; both frozen runtime and graph audits reproduce
archived JSON exactly. No weight update and no changed archived metrics.
Local 509 tests passed; remote 53277929187 passed both jobs, torch2.16.0+cpu
and scipy1.17.1, neural 509 tests in 10.66 seconds.

Manual continuation: graph transfer's 192/192 strict results and
2,368/2,368 edges were already saturated before shared updates. Original
source localization improved across all eight seeds; independent nine
effective source files improve 94→137/1,315 complete targets, one saved
seed only. AST structure, arithmetic and exact-name difference features
are supplied. This is localization/retention evidence, not independently
learned program execution.

## Independent scope causal evaluation

See [scope acceptance](scope_acceptance/README.md).
Three held data seeds, four generated Python scope families (siblings,
dispatch, deep, shadow), 288 quadruples/1,152 unique inputs, strict
changed-answer noncopy (a digit in each answer not in input). Equal byte
bags, assignment and queried operand locations fixed across scope swap;
separate nuisance value swap. Actual CPython verified references and
ordered operands from separately generated instrumented counterparts.
Three frozen 4,004-parameter anchored subtraction weights each evaluated
on six arms, 20,736 model prompt outputs. No training in this evaluation.

Each model: raw-unadapted exact0/1,152 strict0/288;
oracle-operands 1,152/1,152 strict288/288; latest and earliest name
routing 0/1,152; first declaration 288/1,152 strict72/288;
called-declaration restricted hand rule 1,152/1,152 strict288/288.
Root independently regenerated every CPython reference/operand record and
rescored all 20,736 archived outputs, identical. This isolates lexical
binding from the learned arithmetic cell. The rule is an explicit
fixture prior, not autonomous reasoning; generated scope family is
restricted, no general Python semantic claim.

## Learned raw routing and frozen diagnostic

[Raw scope learning](scope_raw_binding_learning/README.md): 1,280 actual
AdamW updates/20,480 examples, two seeds × position/content attention,
30,468 matched parameters. Training siblings only with CPython span labels;
three template families held out. Actual predicted spans→frozen cell
position88/2304 vs content53/2304 exact, operand pair86→53, all strict0/576.
Uppercase rename audit14→10/384 exact, strict0/96 each. Four NPZ, all4,608
primary generated outputs reproduced exactly. No promotion.

[Independent frozen diagnosis](scope_binding_diagnosis/README.md):
23,040 actual prompt calls against same prior panel. Raw reproduced all
archive outputs exactly. Same-literal boundary snapping produces no benefit.
Position oracle-left565/2304, oracle-right659/2304, both2304/2304.
Content oracle-left713, oracle-right643, both2304. Strict quadruples
remain 0/576 despite either single perfect role; both-oracle576/576.
This shows bilateral slot choice under declaration swaps is the key
bottleneck, not decimal boundaries alone. No new optimizer updates.
