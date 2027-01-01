# Bounded contextual count memory on held repository text

This is an optional statistical byte predictor, not a learned cognitive model.
The supplied context orders 1,2,4 are interpolated in increasing order using
p=(c+2p_backoff)/(sum_counts+2) and a smoothed unigram prior. No labels are used
apart from observed next bytes. No semantic ability or external pretrained
model is claimed.

**Packed:** fixed two-way set-associative tagged context rows (64-bit key,
64-bit write recency, eight byte successors with uint16 counts); no false
key aliasing. A full successor row applies Misra-Gries decrement instead
of allocating another slot. Counts are approximate lower bounds, saturated
rows are halved, and evicted rows disappear. Hash-LRU baseline retains
complete exact successor counts per stored row and uses the same interpolation
and write recency, but arbitrary Python dictionary storage. Dense bigram
baseline uses exact direct-address uint32 successor counts for all 256
one-byte contexts, no higher orders. Static per-order quotas 1/4,1/4,1/2
also evaluated; long contexts cannot evict short contexts in this variant.
The hybrid variant instead keeps exact dense uint16 bigram counts with
per-row saturation halving, and 1024 tagged sparse higher-order rows.
All are bounded in row count except hash successors (at most 256 per row);
no claim of fixed byte cap for hash.

## Actual CPU experiment

Three seeds shuffle the same three training files (state.py, core.py,
adaptive_memory.py, 15,216 total bytes); each holdout file independently
evaluated after identical training exposures (capacity.py, raw_numeric.py,
cognitive_state.py). Source SHA256s included. All are code from the same
repository, **not independent unseen-domain language**. Frozen uses no
holdout updates; online scores each byte before its own update; previous
held files are not carried into the next. 3 seeds × 12 configurations = 36
training/evaluation rows, 108 document evaluations per mode of scoring.
Table shows macro-average BPB across seeds/documents; smaller is better.
Bytes estimates recursively count live Python objects and array buffers
once (excluding allocator fragmentation and temporary working memory).
Times from shared CPU are indicative. No parameter optimization steps.

| Mode | Row capacity | Retained bytes | Frozen BPB | Online BPB | Train s |
|---|---:|---:|---:|---:|---:|
| Dense bigram | 256 | 265217 | 3.7087 | 3.4286 | .028 |
| Hash-LRU | 32 | 16558 | 4.6096 | 4.4560 | .066 |
| Hash-LRU | 128 | 64889 | 4.7576 | 3.7395 | .065 |
| Hash-LRU | 512 | 254998 | 3.9019 | 2.7830 | .065 |
| Hash-LRU | 2048 | 978838 | 3.3291 | 2.2717 | .094 |
| Packed | 128 | 7774 | 5.0808 | 4.0484 | .138 |
| Packed | 512 | 23113 | 5.1687 | 3.5889 | .126 |
| Packed | 2048 | 84531 | 4.7773 | 3.2201 | .135 |
| Partitioned | 128 | 9439 | 4.8049 | 3.9336 | .192 |
| Partitioned | 512 | 24766 | 5.5110 | 3.9767 | .176 |
| Partitioned | 2048 | 86184 | 4.9585 | 3.4290 | .159 |
| Hybrid | 1024 higher | 176498 | 3.7928 | 2.6721 | .113 |

Packed 2048 uses 11.58x less retained memory than hash 2048, but worse
prediction and runtime. Quotas did not consistently resolve the tradeoff.
Hybrid reduces retained memory by 30.8% relative to hash 512, improves its
macro-BPB for all three seeds both frozen (3.902→3.793) and online
(2.783→2.672), but uses more context slots in different layout; not
same row budget. Dense bigram alone remains better frozen (3.709 vs
3.793), larger and worse online. Hash 2048 still wins quality at larger
memory. Hybrid measured median throughput frozen 166614 bytes/s and
online 69618 bytes/s, versus hash512 444368/180688 bytes/s and dense bigram
499127/295003 bytes/s. No speed advantage. No default promotion.

Five tests cover exact tag eviction, normalization and fixed row allocation,
frozen evaluation, short-context protection, and hybrid exact bigram
counting. Adversarial high-cardinality continuation counts can lose mass by
Misra-Gries; there is no exact retention guarantee for arbitrary distributions.
Reproduce using `PYTHONPATH=src OMP_NUM_THREADS=1 python -m experiments.bounded_context.run`
and `PYTHONPATH=src python -m pytest tests/test_bounded_context.py`.
