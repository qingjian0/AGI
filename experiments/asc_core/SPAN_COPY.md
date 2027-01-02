# Identifier span transfer

Run from experiments/asc_core on Linux (Python 3.12.16, torch 2.16.0+cpu):

    python span_replay.py
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python span_copy.py

Training prints JSON and writes span-zero.pt locally. The portable state
file contains seed 0 little-endian float32 arrays encoded with base64.
Runs 0..3, each [test, fresh], each [all, unseen as training targets].
Rows count masks, raw coverage, identifier coverage, nearest preceding
non-return lexical hit, unconstrained span hit, lexical span hit.

Same masked AST-selected return loads, byte window and minibatch draws
as byte_copy.py. Only examples with a matching byte substring contribute
to training. The loss marginalizes starts and ends independently over all
occurrences. Decode maximizes their summed scores on one side of the gap.
Lexical mode limits ranges to ASCII identifier-shaped spans, including
keywords or comments. It has no scope or AST candidate list. The full
window contains the answer for 985/1169 tasks. This is substring coverage,
not proof of correct variable binding. The four seeds repeat those tasks.
No program execution or byte generator fallback is used in this metric.
