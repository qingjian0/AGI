# Learn across genuine stream boundaries
Run `PYTHONPATH=src:. python -m experiments.sequence_chunk_training.run`.
From the same existing joint raw-byte checkpoint, train on 256-byte CPython
windows with identical sample order and three 64-byte-boundary mechanisms:
reset state, preserve state but detach gradients, and preserve state and
full cross-chunk gradients. All arms rehearse the same three cognitive tasks.
Each paired data seed gets 60 AdamW updates per arm. The initial checkpoint
is shared (not independent initialization seeds). Real code held windows
use the existing 32-gram screen. Synthetic recall, correction and simple
Boolean semantics remain diagnostic, not open-ended cognition. Report failed
gates and do not change the default training configuration automatically.

Measured 540 optimizer updates: mean held 256-byte code BPB with continuous
state during evaluation, warm 3.96015, reset training 3.87503, detached
3.87000, full-gradient 3.86901. Mean CPU training seconds per 60-step arm
8.54/8.50/8.80 respectively. Across 192 held examples per diagnostic task,
all three arms give exactly 79 semantics, 67 recall, 70 corrections. The
small observed sustained-state improvement is not evidence of semantic
understanding and does not justify changing default training yet.
