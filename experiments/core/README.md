# Shared memory probes

From repository root with torch installed, set `export PYTHONPATH=src` and run in order:

    python -m agi_ai.train --core --width 24 --steps 200 --seeds 5
    python experiments/core/replay.py
    python experiments/core/interference.py
    python experiments/core/stream.py

metrics.json records hits per seed on 1024 sampled byte windows (state.py train,
capacity.py test, within repository, overlapping windows), 1024 missing rows of
three-bit AND/XOR tables with a hidden pair of inputs (same family at train and
test), and 512 chains per length. Exact endpoint AND first halt time required.
Train length 3, fixed action per chain, two edge types stored together.
Byte-only control matches initialization, byte samples and optimizer steps,
with less compute. Task heads separate, writer and embedding shared, states reset.
Joint training hurt byte BPB. core.json stores seed 0 joint parameters.
replay.json checks reload, then measures 512 new graphs per length with extra
state memory, comparing supplied depth and learned stopping.

swaps.json uses a separate width-32 model. Counts per 128 cycles per seed,
16 banks. Repair adds 40 unlabeled optimization steps and periodically recomputes
routes. repair.json is seed 0. stream.json transfers only this writer to fresh
random codebooks, 32 streams per seed. Each has conflicting prefixes, a cycle
and 1024 further writes excluding the delayed query. Compact replay keeps only
last writes in chronological order using an exact index. No online semantic
compression or unknown-word understanding is implied. Larger bank counts cost
proportionally more matrix memory. Exploratory results, no powered confirmation.
