# One-query active evidence acquisition

Purpose: test whether a shared raw-byte recurrent/Delta model learns to acquire relevant missing evidence from final-answer training feedback, without supervision of correct query locations.

A world contains four unique letter keys and four independently uniformly sampled values (ASCII 0–3). The prompt specifies a goal key and an ordered list of slots. The model must choose one of four permitted query bytes (A–D); the harness then supplies only that chosen hidden value. The answer is a single unrestricted decoder byte, scored against the goal's hidden value. Alternative actions or values are not exposed to the learner. Correct final-answer labels are provided during training, not inference. The policy's REINFORCE reward is the detached negative final-answer cross entropy; a batch-mean baseline and entropy regularizer are used. Random-query control runs the same model, replay, training steps and query count, with no action gradient. Both receive the same underlying worlds but naturally see different queried evidence. Both share all parameters with code replay and the original cognitive tasks.

Train and held layouts are disjoint using SHA256 partition of permutations of six letters. Novel letters are entirely disjoint from the active training letters (but not necessarily from the inherited language checkpoint). Each seed uses independent world/replay samples and the same inherited project checkpoint, not independent parameter initialization. A paired case changes only the target hidden value; if the goal was not queried the observed prompt is exactly unchanged. The held action is selected once, without inspecting the counterfactual outcome. A forced-random action ablation on the trained weights separates acquisition from read-out. Returning the queried value is a strong non-learning reference for random actions, expected accuracy 7/16, pair accuracy 1/4. Direct symbol lookup and returning the observed value is an explicit same-information oracle with 100% by construction; it is not a model inference path.

Run with `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.active_structure.run` from repository root. `results.json` records actual optimizer updates, queries, held accuracy, paired accuracy, informative-query count, old abilities, weight hashes; the script verifies checkpoint reload. Each answer is exactly one byte by task construction; the action space is explicitly limited. This is a small bounded simulated one-query environment, not general planning, autonomous knowledge discovery, or evidence of AGI.

## Executed result

Two independently sampled data seeds × two arms × 480 updates = 1,920 actual AdamW updates. Each arm consumed exactly 23,040 one-query episodes and 245,760 code-target positions (repeated samples possible); 275 train and 85 held layouts, plus 360 novel-letter layouts. Both held panels have 384 independently sampled worlds with target-changing pairs per seed.

| Held metric (sum across two seeds, denominator 768) | Reward policy | Random query |
|---|---:|---:|
| Known-letter disjoint-layout answer | 329 | 353 |
| Known-letter informative query / strict paired answers | 179 | 210 |
| Novel-letter answer | 327 | 354 |
| Novel-letter informative query / strict paired answers | 179 | 211 |

The model's predictions exactly match the simple observed-byte copy reference on all four panels. The actual learned policy collapsed: seed461 selects A on all 384 held layouts; seed467 selects B on all 384, confirmed by the separate checkpoint diagnostic (`python -m experiments.active_structure.diagnostic`). This shows failure to learn goal-dependent action selection rather than merely failure to emit the observed response. Code BPB improved to 3.1387 and 3.2031 from 3.7816 and 3.9131; random-query control was slightly better at 3.1324 and 3.1990. Old memory/correction BPB degraded; see JSON. No promotion. No claim of autonomous evidence acquisition. Future research should compare a learnable relational action representation and variance-reduced acquisition objective, retaining the same information/interaction budget instead of just scaling this failed objective.
