# Learned temporal relational binding from anonymous observations

**Question.** Can a learned shared addressing mechanism track changed
relations and compose them with previously unseen symbol names, without
precomputed equality scores or a supplied lookup table? This extends the
prior relational-query study (where tied cosine had exact equality before
training) and the failing final-only state-operator study. It is not a
replacement for the shared byte model or a demonstration of autonomous
grammar discovery.

The environment independently draws two unrestricted finite mappings over
six anonymous symbols, exposes every initial triple in shuffled order,
then supplies six updates to distinct relation/source pairs. The query
gives an initial symbol and relation-name sequence. Each identifier is an
ordered two-character name from a 16-character alphabet; training names
have even character-sum parity and novel names have odd parity, so no
complete novel name appears in training. All individual characters are
shared. Held worlds use independent RNG streams. No exact test answer or
equality feature is fed to either model. Candidate output names and the
source/relation/destination roles are supplied by the structured interface,
not discovered from text. The randomly generated mappings are not
restricted to bijections.

The 4,321-parameter model learns two character embeddings, untied linear
query and key projections, a recurrent soft content-addressed read, and
an untied output candidate scorer. Two arms use identical initial
parameters, data seeds, 600 optimizer updates, batch 32, alternating
one- and two-step queries and AdamW learning rate 0.002. In the chronology
arm a learned scalar rescales a fixed normalized observation-age feature
in the attention logits. In the control this term is disabled (same
parameter count, but its scalar is inactive). FLOPs are not exactly equal.
There is no intermediate supervision, hard lookup, answer program or
explicit equality score in either network's forward pass. The query
depth is provided, and execution remains a soft mixture rather than
committing to a discrete next state. A direct first-write and last-write
table independently parses the same provided triples as strong analytic
controls. Latest-write is the data-generating rule, so the table is
expected to be optimal; this is an addressing diagnostic, not a claim to
beat traditional data structures.

## Results

Three seeds × two arms × 600 = 3,600 actual optimizer updates, 115,200
training episodes (19,200 per arm); 61,440 primary held evaluations
(20 panels of 512 per arm), plus 12,288 counterfactual evaluations
(four mirrored panels per arm). All CPU, from scratch. Six NPZ weights
and all per-seed counts are retained. The tables below pool the three
paired seeds per arm; they are not confidence intervals over independent
research runs.

| Panel | Content-only | Learned chronology | Latest table |
|---|---:|---:|---:|
| Six known symbols, depth 1 | 1156/1536 | 1510/1536 | 1536/1536 |
| Six novel names, depth 4 | 650/1536 | 1053/1536 | 1536/1536 |
| Ten novel names, depth 8 | 386/1536 | 752/1536 | 1536/1536 |
| Ten novel names, final-write counterfactual both correct | 451/1536 | 1302/1536 | 1536/1536 |

Each strict pair changes only the last observed destination, and queries
that very relation/source. The original and changed answers differ by
construction. The candidate order remains unchanged; the correct answer
is never supplied as a special option. First-write is wrong on every
original counterfactual query because the selected final update always
changes its destination. This paired test isolates temporal binding,
not many-step counterfactual reasoning.

The learned recency coefficients are 0.874, 0.918 and 0.872. Additional
frozen-weight audit on three held panels per seed and three conditions
(initial, trained, chronology disabled; 13,824 primary model queries,
4,608 additional counterfactual evaluations) confirms the effect is not
solely a different training trajectory:

| Ten novel names | Before training | Frozen trained | Frozen without chronology |
|---|---:|---:|---:|
| Depth 8 | 146/1536 | 752/1536 | 414/1536 |
| Final-write pair both correct | 4/1536 | 1302/1536 | 461/1536 |

The learned model has improved markedly over its content-only control,
including unseen identifier combinations and larger support sets.
Nevertheless the direct table is exact on every panel, the deepest held
network remains below 50%, and the temporal feature and overwrite rule
are fixed. The training data have the same observation structure and
relation count as test. This is not evidence of natural-language
understanding, learned update semantics, general memory capacity,
autonomous relation discovery, or AGI; no core-model promotion is
justified. The next useful test would hide the overwrite law and compare
different stable/first-write/conditional reliability regimes, without
providing an indicator of which regime generated the episode.

## Reproduction

From repository root with NumPy and CPU PyTorch:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.relational_observation.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.relational_observation.audit
PYTHONPATH=src:. python -m pytest tests/test_relational_observation.py
```
