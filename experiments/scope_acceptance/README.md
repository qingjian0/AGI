# Scope-sensitive causal quadruples: computation versus binding

This extends prior flat raw-byte assignment/overwrite causal dependency panels.
The recent Python dependency-graph experiments extract operations and names
from straight-line ASTs, while the 4,004-parameter learned decimal transducer
accepts already parsed ordered operands. Neither tested the following scope
counterfactual as one strict raw-source output task.

## Fresh deterministic held fixtures

Three generation seeds (1733, 1741, 1747), four families, 24 quadruples per
seed/family, **288 independent selected quadruples / 1,152 distinct inputs**.
Each family has 72 quadruples, equally distributed across operand widths
2, 3, 4, and 12 digits. Names contain 2 or 7 randomly selected letters.
Called/uncalled sibling definition order varies; 192/288 have inactive
sibling first. Families:

- siblings: a called and an uncalled nested function declare different
  nonlocal names; the called function assigns to both;
- dispatch: the called/uncalled functions are nested inside a wrapper,
  requiring the nonlocal declaration to bind through its frame;
- deep: three wrapper levels between outer bindings and declarations;
- shadow: the closest enclosing function binds names that shadow outer
  values, and the query returns through that frame.

Each quadruple's four variants swap only the two nonlocal declaration
names (causal arm), exchange only two unused decimal literals (nuisance
arm), or do both. Four byte multisets are exactly equal. Assignment locations
and query are unchanged across the causal pair. Both distinct answers contain
at least one digit absent from each entire source prompt. The generator draws
eight distinct positive literals from a randomly chosen four-digit alphabet;
1719 proposals yielded 288 accepted worlds. Selection depends **only** on
distinct literals, changed answers and noncopy digits, not candidate errors.
The selected panel is deliberately challenging, not an estimate of natural
Python distribution.

Offline CPython executes only these fixed generated function templates
(validated identifiers and bounded positive integers, empty builtins);
arbitrary code is never accepted. A second generated copy replaces the
unique subtraction return with a pair return to independently expose the
actual ordered operands; subtracting the pair is asserted to equal the
original CPython output. The actual source itself is never executed for the
learned model or textual baselines.

## Frozen computation test

Reload three inherited anchored recurrent subtraction models (1583, 1597,
1601), 4,004 trained parameters each, trained previously on two-digit
arithmetic with explicit parser and sign-coordinate prior. No new training
or parameter adaptation. Evaluate six arms with identical held raw sources;
all text results use a fixed 16-byte cap and newline termination. In adapters,
the ordered decimal pair becomes a flat assignment/query prompt derived
from the router; the model generates the answer from that prompt without
an answer prefix, target length, actual reference answer or Python execution.
Thus oracle or rule routing is explicitly supplied information, not
end-to-end raw-byte understanding.

| Input routing | exact operand pairs/model | exact free outputs/model | strict quads/model |
|---|---:|---:|---:|
| Direct original raw source (unsupported grammar) | n/a | 0/1152 | 0/288 |
| CPython oracle operands | 1152/1152 | 1152/1152 | 288/288 |
| latest textual assignment of each queried name | 0/1152 | 0/1152 | 0/288 |
| first textual assignment of each queried name | 0/1152 | 0/1152 | 0/288 |
| first textual nonlocal declaration, choose its written value | 288/1152 | 288/1152 | 72/288 |
| called declaration + penultimate enclosing assignment (hand rule) | 1152/1152 | 1152/1152 | 288/288 |

All three model seeds produce the same counts. 18 evaluated model-arms,
20,736 actual prompt-only model calls; the held prompts are repeated across
arms and checkpoints, not 20,736 independent samples. Exact CPython reference
is 1152/1152 by construction. The directly fed raw source arm rejects all
inputs because the old parser supports only flat assignments. No output
was repaired. All adapted outputs terminate; first-declaration rule scores
96/288 per simple family, but 0/288 in shadow. The stronger called-declaration
rule exploits exactly this grammar: one declaring function is called and
the penultimate literal assignment gives its enclosing binding. It is not
a general Python interpreter. These are not fair neural training competitors,
but useful controls for locating remaining binding failures.

The scoped arithmetic component works on all oracle-routed inputs while
two plausible scope-blind name matching strategies fail. The perfect
hand-coded called-declaration control is evidence that the learned binding
candidate must compete against structural prior, not a demonstration of
learned semantics. General scope, loops, mutation/return values, classes,
closures with more complex dynamic behavior, and unknown operations remain
unvalidated. This is a fixed independent acceptance panel for later learned
binding work; do not use its seeds for training or tune against these labels.
No claim of AGI or autonomous rule discovery.

## Reproduction

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_acceptance.run
PYTHONPATH=src:. python -m pytest tests/test_scope_acceptance.py
```

The source generator, model-arm summary, compressed raw prompts, oracle
ordered operands, deterministic routes and actual outputs are retained.
`evidence.json.gz` has fixed gzip mtime; its SHA256 is in the summary.
Five targeted tests pass, including validation rejecting arbitrary executable
text before compilation. No new weights or optimizer updates.

### Evidence schema for reuse

Import `build(seed, family, count=24, strict_noncopy=True)` from
`experiments.scope_acceptance.fixtures`. It returns immutable ScopeCase
records containing `quad.prompts` and `quad.answers` (four byte strings each,
order original/causal/nuisance/both), `operands` (four pairs of oracle
integers, **offline labels only**), `seed`, `index`, `family`, `width`,
`reordered`, and cumulative sampling `attempts`. Test inputs are raw
`quad.prompts`; the other fields must not be supplied to a raw model.
For unrelated training fixtures, use disjoint seeds and structure families.

The gzip JSON object contains `cases` in the same order, with prompt/answer
bytes decoded as ASCII, `routes` (name→flattened predicted pair array with
case/arm order), and `rows` (one model/route record with `outputs` in the
same flattened order, aggregate and family counts). `results.json` excludes
large case/route/output arrays but supplies the compressed evidence SHA256.

Frozen weight SHA256 (verified on disk):
- 1583: `284d1a67a8bef3787201af3488b5d32607b65e00556e09859ec74dfb3f2e8bc1`
- 1597: `54b4ed5429d1b041b094658deab63e5dc0020692e109c23edf9f34b9fe5e0d87`
- 1601: `9495495e9638ce376408e277502fb5a086ded3eeaa3f6b06198cbfe25521368e`

`verify.log` records the independent re-scoring of all 18 saved model arms
and the three inherited weight hashes.
