# Independent raw-sequence dataset shortcut audit

Run from repository root:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/sequence_data_audit/run.py
```

At context 128, sample 2,000 train and 2,000 held prompts per task using independent seeds 111/222. Inspect the actual batch tensors and answer mask. This audit does not train or alter the neural model, nor assert complete independence of all possible random draws.

- Zero exact prompt overlap in sampled train/held splits for all four tasks. Code windows also contain no sampled shared 32-gram. The semantic split is family-disjoint; train and held both have exactly 1,000 positive and 1,000 negative labels.
- Train-only ridge, with literal lengths, character-class counts, simple character matching, punctuation and equality, **no function name or execution**, reaches only 43.6% held accuracy (paired both 10.9%). A best training-set single-feature threshold reaches 59.95% held accuracy (paired both 19.9%). Thus 50% majority is not the strongest shortcut baseline. Threshold selection uses train only.
- Extra held-family calibration (1,556 examples after removing pairs sharing a test prompt; seed 333) yields 94.7% held accuracy with these surface features, 89.4% paired both correct. This consumes extra labels and is not a fair equal-information competitor, but demonstrates how easily the constructed generator can be solved from surface cues.
- Explicit generator-specific cues (not learned, use family name) reach 2,000/2,000: e.g. the held `isalnum` result is whether literal contains no exclamation mark, and `endswith` is whether the second literal contains only digits. These are shortcuts specific to generated calls, not proof of open-ended semantic reasoning. Stronger future panels must vary string classes, punctuation, argument lengths and relative positions, with exact matched-multiset controlled pairs and independent real-function templates.
- Synthetic memory: held latest-global 660/2000, first-global 654/2000, random digit 209/2000; latest-keyed 2000/2000 (same as first-keyed as no writes revised). Correction: latest-global 632/2000, first-global 425/2000, random 212/2000, first-keyed 1019/2000, latest-keyed 2000/2000. The subset of 981 revised queried keys is essential: first-keyed 0/981, latest-global 544/981, latest-keyed 981/981. Remaining 1019 unrevised keys are easier. Model results must be interpreted against these baselines and not falsely labelled autonomous self-correction.
- Duplicate draws *within* splits remain, e.g. 1,930 unique semantic train prompts and 1,745 unique held prompts due to finite generator support. Distinct draws are not all independent information.

See results.json for hashes, per-family counts, label histograms, and subset counts. No production data or model edits.
