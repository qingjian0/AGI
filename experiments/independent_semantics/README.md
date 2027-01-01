# Independent CPython semantic counterfactual challenge

These are generated calls to three real, allowlisted CPython standard-library
functions: `calendar.weekday`, `string.capwords`, and `textwrap.shorten`.
Their implementations and semantic families are disjoint from the unified
sequence study's training code modules and semantic function families.
This is not arbitrary program evaluation or natural-language understanding.
There is no runtime parser or interpreter in the neural model.

The direct evaluation provides verbatim source and a raw byte invocation and
requires the full exact return representation and trailing newline. The
calendar weekday result is normalized to its integer value (Python sometimes
returns an IntEnum). The model sees no candidate when greedily generating.
A secondary diagnostic compares answer-only mean byte NLL for the true
return and the changed-return foil. Three independent families each contain
16 pairs, with identical whole-prompt byte multisets and changed returns.
Calibration uses separate, nonoverlapping 32 examples per family for
majority and raw call-string nearest neighbor. Source hashes, case hashes,
per-case answer-mask starts and lengths, outputs and losses are recorded.
Full prompt source is deliberately different from training prompts; these
results test out-of-distribution generalization, not same-format quality.

The separate binary-format evaluation uses these same raw invocation
counterfactuals with a single proposed return common to both cases and
a `== proposed_return -> ` suffix, matching the joint training's 0/1 output
format while changing the function semantics and prompt comparison syntax.
It measures freely predicted next byte, paired accuracy, and true-vs-foil
ranking. Majority is 48/96 and 0/48 pairs for this balanced panel. Neither
evaluation uses hidden answers at inference.

| Model | Direct macro BPB | Direct exact /96 | Direct paired rank /48 | Binary BPB | Binary exact /96 | Binary paired exact /48 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 8.288 | 0 | 1 | 8.605 | 0 | 0 |
| GRU joint | 6.944 | 0 | 2 | 1.631 | 47 | 0 |
| Delta joint | 6.931 | 0 | 0 | 1.371 | 47 | 0 |
| Delta language-only | 7.622 | 0 | 0 | 7.134 | 0 | 0 |

These three archived trained checkpoints have been evaluated without further
weight updates; one random initialization serves as an untrained control.
All checkpoint SHA256s are recorded in the outputs. Despite lower byte
loss, the joint models do not beat a balanced majority baseline in binary
outcome recognition and fail all 48 pair-exact tests. No promotion.
The source-and-call output format and unseen variable-length outputs make
direct generation difficult; the binary diagnostic narrows but does not
eliminate the input distribution shift. The study does not show the model
can interpret or reason about arbitrary source code.

Reproduce with CPU PyTorch, local CPython source files, and the three
unified_sequence NPZ checkpoints:
```
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/independent_semantics/run.py
PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/independent_semantics/binary.py
PYTHONPATH=src python -m pytest tests/test_independent_semantics.py
```
