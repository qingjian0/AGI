Run from the repository root with the train extra installed.

    python -m agi_ai.train --relation-state --seeds 5
    python experiments/relation_state/compare.py
    python experiments/relation_state/stress.py

This optional candidate reuses the UnifiedModel scorer architecture with fresh weights, separate from HybridModel. Each episode starts with zero state. A learned embedding maps both endpoints to unit vectors. A learned scalar rate scales the outer product of the key and the value residual. A query iterates soft reads through the same matrix. Pair segmentation, order, a fixed 12-symbol alphabet, overwrite inductive bias and hop count are supplied. No explicit match flags or age scalars are inputs.

Frozen is random initialization. Additive omits residual subtraction. Single trains one hop only. Joint and additive train one and two hops. Trained arms share steps and examples but single does less compute. Training has 20 records. Long and cycle use 60 with all final keys in the last 12. Delayed is a follow-up control with 43 intervening writes after the queried key. Each cell counts final answers out of 512 per seed. Depth columns are 1, 2, 4, 8, 16, 32. Depths share episodes. Cycles repeat after 12 hops.

Stress reloads joint seed zero and checks one-hop retention on 512 episodes per gap against a hand-coded orthogonal embedding with saturated write rate. This control requires width at least vocabulary size. Neither experiment measures semantic understanding, unknown symbols, or autonomous choice of depth.
