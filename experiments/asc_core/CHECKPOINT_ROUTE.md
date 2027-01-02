# Checkpoint-specific routing

Run python checkpoint_route.py > refit.json or python checkpoint_route.py --replay
from experiments/asc_core (CPython 3.12.16, PyTorch 2.16.0+cpu).
The script fits 32 bootstrap gates per frozen seed-0 model on TEST (394),
then crosses both gate sets with both models at threshold 0.5.
JSON results are indexed by model then gate source. See ROUTE_CALIBRATION.md
for feature and metric definitions. NEW appends 51 modules after all existing
splits so exact context duplicates are skipped. No threshold tuning on NEW.

| Model | Copy | Window gate | Full gate | Oracle |
|---|---:|---:|---:|---:|
| Window, previous 1424 |696|713|687|755|
| Window, new 1463 |691|704|671|752|
| Full, previous 1424 |832|783|832|894|
| Full, new 1463 |796|731|767|852|

Window on NEW rescues 18 missing names out of 255 (41 recoverable).
With gold present it fixes 6 and breaks 11. The full model always has
gold in its candidate list here. Its own gate fixes 25 and breaks 54.
Matching the checkpoint reduces transfer loss but does not justify deployment.
Retain full copy as baseline. Next test reranking visible candidates with
generator likelihood, using a separate unseen evaluation corpus.
Candidate coverage is a label-based diagnostic unavailable at inference.
Windows and models change together. These results do not isolate a causal
effect of context length or measure general code generation.
