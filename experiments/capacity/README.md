Run from the repository root with train dependencies installed.

    python -m agi_ai.train --capacity --seeds 5
    python experiments/capacity/compare.py
    python experiments/capacity/challenge.py
    python experiments/capacity/geometry.py

Train on 12 random active IDs out of 256, eight conflicting prefix writes, 12 final bindings, one- and two-step labels. Each width sees the same episodes for each seed. The two files of seed-zero weights are reloaded before evaluation. Each accuracy cell uses 128 episodes per seed. Depth columns are 1/2/8/32. Read columns are soft single, hard single, hard four and hard sixteen banks. Banks route by symbol ID modulo bank count without retraining. Random mappings can converge. Cycles preserve distinctions but wrap around. Gap adds 128 writes to other keys and updates the target map. Compared with the earlier 12-symbol experiment, the output vocabulary, episodes and noise budget changed.

State bytes count FP32 matrices per episode only. Width 16 with four banks and width 32 with one bank each use 4096 bytes but have different parameters and compute. A direct 256-byte latest-value table solves the fully observed single-map problem exactly. These probes do not establish a storage advantage.

Challenge checks two externally selected cycle maps and a direct table control. Seed-zero random and trained models use 16 banks per map. Spread and collision use different IDs. Repair holds collision IDs fixed and adds one shared 256-byte first-occurrence route table, computed from first-map keys only. The 16 keys each get a bank. The schedule and number of lookups are supplied.

Geometry is a follow-up on three new samples of 128 full 256-key cycles each, using seed-zero models. It greedily separates similar normalized keys by minimizing summed squared inner products under equal 16-key capacity. The 256-byte static route is shared across episodes and requires no target labels. Rows are width, trained flag, sample seed, method and correct counts at depths 1/8/32. Sample seeds do not measure variation across trained weights.
