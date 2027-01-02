# Experience-derived event boundaries, shared raw-byte model

A causal reference candidate inherits the UnifiedSequence embedding, GRU,
delta memory, normalization and single byte decoder. It augments the shared
representation with a soft-reset local event mean and cumulative hazard.
Given raw hidden-event bytes, its answer is independently generated as
`event-count/last-event-length\n`. The answer characters are absent from
the observed prefix. No boundary labels or group identifiers enter training
or learned inference. A supplied group lookup is a strong diagnostic baseline.

For observable-byte state x_i, the gate g_i gives the survival-weighted local
state m_t = sum_{i<=t} w_ti x_i / sum_{i<=t} w_ti, with
w_ti = product_{i<j<=t}(1-g_j). The cumulative hazard is sum_{i<=t}g_i/8.
These features feed the existing decoder, not a separate answer head.
This is an O(T²) reference, not an efficient state-stream kernel. The
candidate explicitly rejects the base model's incompatible streaming API.

## Study A

Two independent initialization/data seeds, 250 AdamW updates each, two
20,466-parameter arms: content-adaptive linear gate versus learned clock
gate on deterministic position features. Both process identical streams:
16 hidden-event sequences and four 64-byte real CPython training windows
per update. Both arms train answer loss, raw next-byte loss and code loss.
Same forward shapes/parameters/exposure, not measured exact backward FLOPs.

Event streams consist of contiguous random letters from one of six disjoint
emission alphabets, adjacent event groups different, 2–5 event counts and
3–6 event lengths. No separator is present between events. The held panels
use independent draws: same regime, 7–10-byte novel lengths, 6–8 novel
counts, and fully overlapping emissions (true boundaries unidentifiable).
A separate 64-pair panel per seed holds total input length constant and
splits the last hidden event by changing its suffix to another alphabet.
Some changed-event lengths are outside the training range. Group baseline
knows the emission alphabet catalog, not hidden future answers. Exact
generation appends up to 8 bytes, stops only at its own newline, and checks
the complete output; it never reads target length.

| Held exact responses (2 seeds) | Clock | Content |
| --- | ---: | ---: |
| same regime, /256 | 62 | 51 |
| new event length, /256 | 0 | 0 |
| new event count, /256 | 0 | 0 |
| overlapping emissions, /256 | 43 | 48 |
| changed pairs, both correct /128 | 0 | 3 |

Content gate AUC on independent same-regime boundary positions is .467/.472
(two seeds), worse than clock .647/.525. Held CPython code BPB clock
3.9652/3.7154, content 3.9896/3.7092. Supplied group parser solves all
separated-emission held examples, including length/count generalization,
and fails all overlapping-emission examples (where its prior is invalid).

## Diagnostic: prequential surprise

The separately run audit reconstructs all training and held prompts;
zero exact training/held intersections for each seed and every panel.
Prediction error -log P(x_t | x_{<t}) on the *already-observed* byte
locates boundaries with AUC .999–1.000 on every separated emission panel
for all 4 checkpoints, while fully overlapping emissions produce AUC
.494–.498. Prior entropy and latent gate AUC are retained in audit.json.
Thus a learned byte predictor's error contains highly useful structural
evidence on this synthetic environment despite its poor free execution.
The true boundary labels enter only evaluation AUC, never gate training
or inference.

## Reproduce

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.experience_structure.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.experience_structure.audit
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.experience_structure.signal
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.experience_structure.threshold
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m pytest tests/test_experience_structure.py
```

All runs CPU, no pretrained weights, exact Python source manifests and
training tensor hashes, compressed model weights and per-example generated
bytes in results JSON. These tests do not establish semantic understanding,
autonomous discovery of arbitrary rules, or general change-point detection.

### Unsupervised threshold and explicit readout (diagnostic only)

Fit two 1D clusters to the distribution of prequential surprise on **all
training prompts**, using no hidden boundary labels or held samples. Use
the midpoint as threshold and read out the event count and last segment
length by explicit arithmetic. Four checkpoints (2 seeds x 2 gates):

| Held exact, /512 | Diagnostic |
| --- | ---: |
| same regime | 495 |
| novel length | 427 |
| novel count | 456 |
| overlapping emissions | 0 |

Strict changed pairs both correct 243/256 across the four checkpoints.
This tests whether reusable information exists in learned state predictions
when the downstream neural decoder cannot yet use it. The threshold is
fitted from learned prediction errors without boundary labels, but the
count/length answer readout is explicitly programmed. No gain can be
attributed to general neural execution, and no model is promoted.

## Study B: surprise-conditioned trainable gate

Run another 1000 AdamW updates with two matched arms and the identical
per-seed training hashes as study A. Both compute a base predictive
distribution before event features are added, and train a base raw-byte
and base code loss. Replace one learned gate input coordinate by either
prior predictive entropy or the prequential surprise of the current
observed byte. Both are detached signals, no boundary labels. All 4 arms
have 20,466 parameters; compute/data matched within study B, not exact
FLOPs matched against study A (additional decoder use).

| Held exact responses (2 seeds) | Prior entropy | Surprise |
| --- | ---: | ---: |
| same regime, /256 | 39 | 39 |
| novel length, /256 | 0 | 0 |
| novel count, /256 | 0 | 0 |
| overlapping emissions, /256 | 37 | 36 |
| changed pairs both /128 | 0 | 0 |

Same-regime gate boundary AUC improves .477→.501 and .457→.539 but
does not improve end-to-end execution. Held CPython BPB 3.91181→3.91227
and 3.64874→3.64873. The signal's mere availability in a differentiable
state is insufficient to make the learned decoder perform the operation.

Total 2000 actual AdamW steps across 8 trained checkpoints, 32000 event
examples, 512000 exposed code target positions. The paired comparisons use
same training tensors, independently drawn held sequences and exact
train/held raw prompt isolation verified in audit.json. Five dedicated
CPU tests pass, including the signal-conditioned causality checks.
