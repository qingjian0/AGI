# Byte generation and held-out execution

From experiments/asc_core, CPython 3.12.16 Linux, PyTorch 2.16.0+cpu:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python byte_copy.py
    OMP_NUM_THREADS=1 python repair_holdout.py

Output goes to stdout. Each byte result row contains [masks, exact, masks
with a name absent from training targets, exact on those masks]. Same
splits as route_transfer. The decoder gets 192 left and 63 right bytes,
not candidate names. AST still selects local-name gaps and normalizes the
return expression. CNN/GRU with or without a learned byte-copy mixture,
4 paired seeds, 600 updates of 32 per run, greedy decoding to EOS or 32
steps. Exact includes EOS. Repeated seeds use the same test masks.
No new weights archived. Candidate ranking is an easier task.

The second experiment replays the previous gate seed 0, independently of
byte training. Apply the previous collision policy to two local-name
holes across six other functions. Only the installed trusted CPython
functions specified in the script are edited. Same row format as
ROUTE_TRANSFER.md. Paths are from prior evaluation modules. Rounding
uses a new module. Fixed probes are indices 1 and 2. The adaptive
policy evaluates 672 candidates on 5 probes each and selects 30 logical
reference queries across 22 tasks. Reference calls in this offline
comparison are repeated across candidates. Hidden checks use 256 inputs
per function. Path tasks pass 16/16, rounding 3/6. Remaining failures
have 3, 4 and 7 surviving candidates. Neither probe labels nor hidden
inputs are used to update network parameters.
