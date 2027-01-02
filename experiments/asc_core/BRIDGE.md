# ASC-Core unified bridge — neural policy, verified memory, and shared-weight adaptation

**Status:** experimental bounded arithmetic prototype. No open-ended language generation, learned interpreter, or AGI capability is claimed.

## Why this exists

The existing ASC experiments have (1) a small action-and-report learner in `core.py`,
(2) left-associative program composition and verification in `compose.py`, and
(3) shape search and manually updated memory in `tree_search.py`.
This experiment deliberately *reuses* the existing operation grammar and program
generator, but tests a single trainable byte representation with two output paths
and explicitly separates learned transfer from exact feedback memory.

## Architecture

```text
UTF-8 clauses -> trainable byte embedding/conv -> shared latent
                                         |-> operation logits -> 32-wide candidate beam
                                         |                            |
                                         |                8 I/O examples for verification
                                         |                            |
                                         |                 existing compose.source()
                                         |
                                         +-> learned positional parallel-byte report head

certified single-clause I/O evidence -> exact episodic map -> candidate restriction
                                         |
                                         +-> optional shared-weight fine-tuning
                                             with/without replay of old aliases
```

The two heads are jointly trained from scratch on 15 original aliases and two
synthetic templates per alias (45 inputs, five operations). The report head
produces **only fixed-length byte reports** from the five existing labels; it
does not produce unconstrained sentences. The search grammar remains five
built-in operations and left-associative expressions. The verifier matches
disclosed examples using the existing arithmetic reference implementation.
A separate unit test runs generated Python using a real subprocess.

A memory entry is admitted only when one observed input/output pair uniquely
identifies an operation across the five permitted operators. Conflicting,
newer uniquely identified observations overwrite older entries; ambiguities
are ignored. This is **verified exact memory**, not neural recall or an
automatically learned Bayesian update rule.

## Reproduction

From the repository root:

```bash
python -m pip install -e ".[train,dev]"
cd experiments/asc_core
OPENBLAS_NUM_THREADS=1 python unified_bridge.py --seeds 8 --cases 40 --steps 240 \
  --output bridge-results.json
cd ../..
python -m pytest -q tests/test_asc_unified_bridge.py
```

Local execution for the committed results used Python 3.13.5,
PyTorch 2.10.0+cpu, Linux x86_64, and one PyTorch CPU thread.
Seeds 0–7, 240 full-batch AdamW updates per seed, plus 90 adaptation
updates for each of the two adaptation variants (with and without replay).
The SHA-256 digest of the initial trained state tensors is recorded for
each seed in `bridge-results.json`. Binary weight checkpoints are not
included. The full source tree CI and other ASC regression suites have
not been run as part of this experiment.

## Protocol

- Composition lengths: 3, 5, and 8 clauses; 40 cases/length/seed.
- Eight I/O pairs per task in [-7, 7] select one of at most 32 candidates.
- Another 32 distinct I/O pairs per task have absolute coordinates 16–40
  and measure out-of-range behavioral agreement.
- Training vocabulary is the 15 synonyms from `core.WORDS`. The five
  `core.HARD` synonyms are held out until single-clause feedback is provided.
- The new-expression test uses only `请<困难词>` and
  `<困难词>两个数`. The scaffolds `请` and `两个数`
  appeared during initial training but the difficult stems did not.
- Drift permutes the hard-word-to-operation mapping. **One explicit**
  unambiguous I/O probe per difficult word is used for adaptation.
- Exact program identification and held-out behavioral equivalence are
  recorded separately. They are not automatically identical.

## Eight-seed result summary

| Metric | Exact matches |
|---|---:|
| Unseen ordinary phrasings (no support) | 932/960 |
| Difficult synonyms before support | 104/960 |
| Difficult synonyms after five exact probes | 960/960 |
| Shifted mapping with stale memory | 0/960 |
| Shifted mapping after five fresh probes | 960/960 |
| Shifted mapping after probes, uniform neural prior | 960/960 |
| Unseen phrase variants before shared-weight adaptation | 10/80 |
| Unseen phrase variants after shared-weight adaptation + replay | 80/80 |
| Unseen composition before shared-weight adaptation | 49/960 |
| Unseen composition after shared-weight adaptation + replay | 960/960 |
| Previously trained aliases, no-replay adaptation | 117/120 |
| Previously trained aliases, with-replay adaptation | 120/120 |

The 960/960 exact-memory results **also hold with a uniform operation prior**.
They must not be attributed to neural generalization. The meaningful
joint-learning test here is the short-suffix/prefix variant of the previously
unsupported synonyms and the 3/5/8-step compositions of those variants.

## Known limitations / critical next experiments

1. The task grammar and arithmetic executor are handwritten. Dynamic tree
   discovery and general program synthesis are not trained end-to-end here.
2. The held-out templates are easy, synthetic morphological recombinations;
   natural language, tasks with unfamiliar operators, and unrelated domains
   may fail. Test independently sourced text next.
3. Evidence probes reveal a uniquely identifiable operator, which makes
   adaptation unusually favorable. Test ambiguous/noisy and contradictory
   sources under a fixed interaction budget.
4. The byte generator is fixed length, not open-ended. Preserve the broader
   ASC multi-granularity research program (bytes/characters, subword/token,
   multi-token, words/phrases, sentence/paragraph, AST/edits, tool actions).
5. Replay needs old data; test memory budgets, nonstationary drift and
   catastrophic forgetting over several sequential tasks.
6. The old ASC-Core tree search and its results remain unchanged. Compare
   under identical compute and examples before adopting this bridge as a
   replacement.

This file is a bounded, falsifiable integration experiment—not a new
architectural commitment.
