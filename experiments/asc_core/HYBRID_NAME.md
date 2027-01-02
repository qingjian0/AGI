# Local vs extended identifier retrieval with shared byte generation

Reproduce on Linux, CPython 3.12.16, PyTorch 2.16.0+cpu in experiments/asc_core.
Replay before training (training overwrites the corresponding state).

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python hybrid_name.py --replay
    python hybrid_name.py --local --replay
    python hybrid_name.py > hybrid-name.json
    python hybrid_name.py --local > window-name.json

Seeds 0..7, paired batch schedules, 600 AdamW updates of 32 per model.
Seed 0 states are base64 little-endian float32. Data order per run:
TEST 394, FRESH 775, EXTRA 649. Repeated masks across seeds are not
independent tasks. Training uses 2147 AST-selected masks. Both networks
share a 32-byte local encoder between a GRU decoder and an identifier
scorer. Candidate features are engineered and include nearby assignment
and naming cues. No AST symbol list is passed to the network. Extended
reads function prefix through masked return and remaining expression.
Local truncates candidate extraction AND features to 192+63 bytes.
Full lookup scans text, not persistent indexed memory.

Each subset row follows fields in the JSON. Absent means target bytes
are not a contiguous substring in the short window. Unseen means absent
from training targets. Local column restricts candidates AFTER feature
extraction and is not the strict local comparison. Full means all
candidates in that model. Generation is greedy up to 32 steps.
Hybrid compares a generator logit with name logits. Supervision selects
generation only if no matching lexical candidate exists. All extended
test answers are available. This explains why the generator was chosen
only twice in 14544 evaluations. Extended copy alone scored 8866,
hybrid 8867. Short copy alone scored 7239, hybrid 6756. Improve routing
on truly absent names before adopting it. Different architectures and
training signals prevent attributing differences from prior span baselines
to retrieval alone. No execution-level tests of these predictions.
