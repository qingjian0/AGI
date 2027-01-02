# Independent predicted-state composition audit

Load the nine frozen recurrent-anchored, recurrent-unanchored and
reset-anchored checkpoints from the parallel causal-computation study.
No training. Fresh data seed 82019, two families (long borrow chains across
powers of ten, and random nonnegative running difference), 32 independently
generated worlds per family/depth. The same worlds are evaluated for all
three training seeds and all three arms: 256 condition-worlds, 2,304 model
world evaluations, 48,328 actual prompt-only calls. Tested depth1,4,16,64 and operands up to33 digits.

The **actual predicted decimal bytes** from the preceding step become the
next left operand. No correct intermediate value, role or answer prefix is
inserted. A negative/malformed/no-EOS output stops the trajectory as invalid;
we never repair a prediction with a reference value. Right operands and
subtraction operation are externally supplied; the restricted parser,
decimal splitting and sign orientation prior are those of the original
experiment. This tests repeated invocation of a learned shared cell, not
autonomously discovering or choosing the operations, and not raw semantics.

| strict all intermediate outputs | depth1 | depth4 | depth16 | depth64 |
|---|---:|---:|---:|---:|
| anchored recurrent |192/192|192/192|192/192|192/192|
| unanchored recurrent |128/192|128/192|128/192|128/192|
| anchored reset |6/192|0/192|0/192|0/192|

All three anchored recurrent checkpoints pass both families and all depths.
Two unanchored seeds pass; the third fails. No extra gradient updates.
The controller is supplied; no claim of autonomous 64-step planning.
Replay command:

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.recursive_decimal_audit.run
```
