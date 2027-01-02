# ASC-Core source completion and execution

From experiments/asc_core on Linux with Python 3.12.16 and NumPy 2.3.5:

    OPENBLAS_NUM_THREADS=1 python source_transfer.py > source-transfer.json
    python execute_transfer.py > execution-transfer.json

Use a scratch copy to avoid overwriting the reference outputs. The trainer
uses eight fork workers, seeds 0 through 31, 600 pairwise ranking updates
of 128 pairs per method. The corpus digest, module counts, seed-level hits
and joint seed 0 weights are in source-transfer.json. Installed standard
library contents may vary. The execution script checks the joint seed 0
replay hit count before running any edits.

The AST supplies top-level return statements within function bodies and
one masked Name load in a normalized expression. Candidates are ASCII
positional argument names and syntactic assignment targets from earlier
direct statements. This excludes many real variables and is not runtime
scope resolution. Identical prefix and suffix pairs are deduplicated,
training first. No module appears in both lists. This is constrained copying,
not generative decoding. Each ranker gets the same frequency, position,
re-use and naming features. Byte and pair add context matches at widths
1/2/3 and 2/4/6 bytes respectively. Word uses 1/2/3 lexical units.
Joint concatenates these features. All use a 24-unit tanh layer.
The 394 test masks repeat across seeds and are not independent new tasks.

Execution covers 18 masks from colorsys, a subset of the test split.
Only a single candidate identifier in installed trusted stdlib code is
changed. One probe uses zeros; the second uses (0.3,0.5,0.8).
Each candidate that passes is evaluated against the original function on
256 separate random triples. These are finite checks. The zero probe alone
left 9 failures. Two probes resolved all 18 with neural ranking, 15 with
alphabetical order. This is a small diagnostic using one model seed.
The new NumPy rankers do not update the PyTorch bridge or its language head.
