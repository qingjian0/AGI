# Intermediate state feedback on actual multi-step behavior

Run:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.trajectory_learning.run
PYTHONPATH=src:. python -m pytest -q tests/test_trajectory_learning.py
```

Native Cognition uses the existing 29,409-parameter Delta UnifiedSequence:
one randomly initialized byte embedding, causal shared state and one 256-byte
decoder. No runtime parser, external weights, calculator or program execution is
part of the model. The training labels are generated offline by executing
bounded integer sequences of actual CPython `operator.add/sub/mul/xor` calls.
The formal syntax and named operations are supplied by the experiment, so
this is a controlled program behavior probe, not evidence of autonomous
operator discovery or general intelligence.

The experiment trains on two-call chains. Swapping their first two calls
preserves the exact prompt byte multiset but changes the answer. Commuting
add/sub pairs are not sampled because they cannot produce this counterfactual.
Evaluation freezes four disjoint paired panels: seen operation combinations with
new exact prompts, withheld combinations add/mul and sub/xor, unseen three-call
chains, and held `math.gcd/lcm` APIs. The last condition supplies neither
operation definitions nor demonstrations; success would require transfer from
other training data or structure, and failure is unsurprising.

Both arms receive the same random initialization, sequence sample order,
final-answer and real CPython code rehearsal data, optimizer and step budget.
Both also run a separate trace-prompt forward with the genuine intermediate
states. The final-only arm applies zero loss weight to the trace (no gradient),
while the trace arm adds .25 times the mean trace-byte cross entropy. Thus the
true-state target information is additional to the common final-answer labels;
this is not equal supervision. It does not distinguish the contribution of
intermediate labels from the extra repetition of the final label in a trace.
The trace task is a second raw prompt, not a hidden teacher state or an answer
provided during final generation.

All output metrics use a fixed 24-byte autoregressive limit and terminate at
the model's generated newline, independently of actual answer length. Report
complete final output, both members of each changed-output pair, and complete
trace output. Train-only nearest lexical neighbor and partial-execution
(first/last only) controls expose potential shallow shortcuts; full actual
execution is an exact oracle, not a trainable baseline. Code BPB is measured
on the project's held CPython modules with 32-byte overlap screening. The
held interpreter APIs remain within CPython and are not independent
natural-language sources. No architecture or training default is promoted.

## Actual CPU results

Three initialization/data seeds (281, 283, 293), two matched arms, 240
AdamW updates each: **1,440 actual updates**. Each arm saw 1,920 training
program exposures per seed (1,144/1,134/1,124 unique exact programs).
Total supervised final targets 32,610 bytes; true intermediate-output arm
adds 31,394 trace target bytes; both arms together 737,280 real-code target
byte exposures (not unique data). The held program panel is fixed across
seeds; denominators below are model-example evaluations, not independent
real programs.

| Held panel | Final-only complete final /144 | Trace-arm complete final /144 | Final-only/trace paired exact /72 | Trace-arm complete trajectory /144 |
|---|---:|---:|---:|---:|
| Same operation combinations | 12 | 13 | 0 / 0 | 0 |
| Unseen operation combinations | 7 | 7 | 0 / 0 | 1 |
| Unseen 3-step length | 3 | 3 | 0 / 0 | 0 |
| Held gcd/lcm API family | 12 | 15 | 0 / 0 | 0 |

Mean held code BPB worsened from 3.41094 to 3.48739 (each seed worsened).
Mean train seconds per arm 22.95 vs 23.67 on this CPU. Free final output
did not reliably improve. The strong nearest-training sequence control
achieved 8/144 and 2/72 paired exact on unseen combinations, 8/144 and
3/72 paired exact on unseen 3-step length; the last-call-only control
achieved 33/144 held API exact. These bypass controls are not an AGI
architecture. Every full oracle execution is correct by construction.

Trace teacher-forced BPB on seen operation combinations decreased
6.2017 -> 1.8180, and the trace arm generated syntactically well-formed
two-state strings on 143/144 seen, 144/144 unseen combinations, and 139/144
held API evaluations. But exact state positions were only 22/288, 16/288,
and 30/288 respectively, and zero 3-step traces had the required three
states. The lone complete trace success was on a held operation combination.
This separates output-format learning from actual state-transition knowledge.

The auxiliary `nested_probe.py` re-renders first-seed held programs as
actual nested Python API calls, without retraining; full final exact 15/192
(final-only) vs 2/192 (trace), paired exact 0/96 both. This is format
transfer of the same held programs, not independent source-corpus evidence.
`diagnostic.py` scores free-run generated trace states and order sensitivity.
All seven neural tests pass; six tests plus one explicit PyTorch-dependent
skip pass without neural dependencies. Ruff clean. Two first-seed
checkpoints reload exactly and reproduce the full held-combination
evaluation. No new mechanism is promoted.
