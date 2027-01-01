# Dual direction versus delta bank capacity (05/01)

Given fixed normalized keys in a bank K with full row rank, let D=(KKᵀ)⁻¹K.
Then K Dᵀ=I. The delta update W'=W+dᵢ(vᵢ-kᵢᵀW)ᵀ changes only row i
of KW in exact arithmetic. All keys including unseen future symbols are part of
the fixed vocabulary, not hidden labels. Ridge λ=.1 replaces KKᵀ with KKᵀ+λI,
which trades exact isolation for conditioning. This is standard biorthogonal
geometry, not a claim to have invented a new RLS algorithm. Rank-deficient
exact banks fail explicitly; embedding updates require recomputing directions.

Reproduce (free CPU NumPy, no neural optimizer):
```
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/dual_writer/run.py --weights experiments/capacity/weights_32.json --output /tmp/dual-results.json
PYTHONPATH=src python -m pytest tests/test_dual_writer.py
```

Five independent environment seeds; each includes 64 episodes at 64 active keys,
64 full 256-key cycles, and 64 full cycles followed by 512 repeated random
conflicting writes excluding the initial query key. Same 960 worlds across 2
codebook conditions and all comparison arms. Seed-zero pretrained-within-project
capacity checkpoint supplies the trained 32-dimensional embedding and gate;
five independent raw random codebooks supply the other condition. No externally
pretrained model, no new weight training. All routing uses precomputed geometric
greedy bins, no answer labels. Hard lookup depths 1/8/32 are provided. For static
banks, the 16-bank routes hold exactly 16 symbols, and 24-bank routing holds at
most 11 symbols. Exact latest table processes the same stream and is queried
only at observed keys.

Persisted FP32 bytes per single stream, explicitly counting codebook and stored
gate-rate array, not peak process memory:
- 16 delta banks: 65,536 matrix + 256 route + 32,768 codebook + 1,024 rate = 99,584.
- 16 dual banks: same plus 32,768 dual directions = 132,352.
- 24 delta banks: 98,304 matrix + 256 route + 32,768 codebook + 1,024 rate = 132,352.
- Direct table: 256 bytes. No presence mask needed in this only-observed-key
  evaluation; for unknown-address detection a 32-byte presence bitmap is needed.

Temporary FP64 Gram solves, full learned writer checkpoint and route construction
scratch are excluded: inference stores precomputed codebook, rates, routes and
directions; no optimizer state. Shared metadata can be amortized across streams
but the equal single-stream byte comparison above is conservative. Reported timing
includes only encoding and all lookup depths, not precomputation.

32-hop accuracy (% over 320 cases per row):
| Codebook / panel | delta16 learned | delta16 half | delta24 learned | dual16 exact | dual16 ridge | table |
|---|---:|---:|---:|---:|---:|---:|
| trained,64 | 99.69 | 100 | 100 | 100 | 100 | 100 |
| trained,256 | 88.44 | 98.75 | 100 | 100 | 100 | 100 |
| trained,256+512 | 96.25 | 94.69 | 100 | 100 | 100 | 100 |
| random,64 | 99.69 | 100 | 100 | 100 | 100 | 100 |
| random,256 | 81.25 | 96.56 | 99.69 | 100 | 100 | 100 |
| random,256+512 | 94.06 | 92.50 | 100 | 100 | 100 | 100 |

The dual writer eliminates cross-talk here, but the gain disappears almost entirely
against a memory-matched geometrically partitioned delta writer, and the direct
table is orders of magnitude smaller. Long-delay repeated writes can collapse
cycles, so high final endpoint accuracy is not full relation recovery. No default
promotion, no semantic or general reasoning claim, no neural learning improvement
claim. This static dictionary architecture cannot handle new vocabulary without
rebuilding routes and directions; learned capacity and open-domain unknown symbols
remain unresolved. Two regression tests verify exact dual overwrites and rank
deficiency. Raw per-arm records and timings in results.json.
