Run from the repository root with the train extra.

    python experiments/compact/run.py
    python experiments/compact/run.py --uncached
    python -m agi_ai.train --routing --compact --seeds 1

The first command reloads routing seed zero and compares every suffix probability to the existing dictionary reader. Results list baseline then compact. Bytes estimate retained Python objects via recursive sys.getsizeof, counting shared identities once and excluding interpreter metadata, transient sort buffers, batches, weights and process overhead. This measures the index only. Timing is single-pass CPU wall time and sensitive to load. The second command disables the two shortest cached orders. The last command opts into the new index for training evaluation with separate output.

Reversing each eight-byte context turns suffix lookup into prefix range search. The nine-byte sorted records retain duplicates and their labels. This stores training examples verbatim in reversible form, so treat the index like the original data. Benefits depend on corpus redundancy. Storage grows linearly in windows and frequent longer suffixes can be costly to count.
