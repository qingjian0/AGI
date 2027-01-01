From the repository root with the train extra installed, run

    python experiments/offset/run.py
    python experiments/offset/compare.py
    python -m agi_ai.train --routing --offset-support 1 --seeds 1

The first two commands replay routing seed zero. Only training windows enter memory. Support 1 compares every probability against SuffixMemory. Higher thresholds remove rare two-byte postings and stop longer queries when the prefix range contains too few observations. Unigram and empty-context counts are computed before pruning. The empty context always remains. Overlapping windows share storage only when their eight bytes agree. The source bytes remain recoverable.

Bytes are recursive Python object size estimates including the offset array, excluding transient construction buffers, model weights and interpreter overhead. Timings are single-pass CPU reads subject to load. Accuracy and bits per byte are pooled over overlapping positions in five previously seen evaluation splits. No cross-repository claims.
