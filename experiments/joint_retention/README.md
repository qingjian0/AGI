# Shared Core joint updates under old/new interference

CPU, three new seeds (53, 71, 89), all arms use the same 28,970-parameter
Core(24). Per seed 60 warm joint updates (byte next-symbol predictions on
state.py, typed graph, partial rule). Identical cloned warm weights and
target ledger across arms. Target new high-ID 8-symbol 2-hop cycles.
The target-only control uses 120 target updates; late replay uses
84 target + 36 old updates. Joint arms use all 120 target batches, and
on 36 evenly scheduled steps also use an old warm-ledger batch (12 per
old task). The three joint arms are matched in optimizer steps, data
exposure and gradient evaluation count; late replay is optimizer-budget
matched, not equal target exposure or total FLOPs.

- sum: sum old and target gradients.
- project: on shared active parameters, if dot(old,target)<0,
  remove the target component opposing old, then add old. Old-private
  and target-private parameters receive their own gradients. This is
  first-order raw-gradient surgery, not a guarantee for Adam.
- balanced: scale target gradient on shared active parameters by the
  old/target L2 norm ratio clipped to [0.25,4], then add old gradient.
  Private gradients are unchanged.

No new parameters. Persistent old replay payload 142,848 B for all
replay arms (0 for target), excluding tensor metadata. Separate old/new
gradient arrays require at most 2*28970*4 = 231,760 B FP32 storage,
plus combined gradient and the usual parameters, optimizer state and
autograd graph; no measured peak RAM claim. The compact replay mechanism
from the prior commit could reduce payload, but was not applied here.

Held-out real-code files capacity.py and raw_numeric.py are separate
from training state.py but from the same repository. Held graph and rule
tasks independently sampled; target depth 6 is outside warm-depth task.
All arms 120 post-warm updates; total 1,980 actual Adam steps including
180 common warm steps.

| Arm | Code BPB | Extra code BPB | Rule correct/1024 | Graph3/512 | Target2/512 | Target6/512 |
|---|---:|---:|---:|---:|---:|---:|
| Warm |4.218|5.204|1004.0|118.3|485.3|257.7|
| Target |5.816|7.075|874.7|104.0|504.7|485.3|
| Late replay |4.941|6.199|1002.3|240.3|503.3|480.3|
| Joint sum |4.998|6.308|1011.7|248.7|504.7|486.7|
| Joint project |4.968|6.281|1011.7|247.3|504.0|487.0|
| Joint balanced |5.030|6.353|1013.0|248.3|504.7|486.3|

Negative shared-gradient cosine appeared 65/108 joint sum, 63/108
project, 66/108 balanced steps (computed before surgery). Mean times
target .484s, late .675s, sum .801s, project .737s, balanced .664s in
shared CPU environment; timing is noisy. Project slightly improved both
file BPBs relative to joint sum (three-seed means), but did not match
late replay or warm baseline. Joint arms all retain more target-depth6
success than late replay, but with more target exposures; gains cannot
be solely attributed to gradient surgery. Norm balancing did not
improve BPB relative to the naive joint sum. No default promotion.
Saved all three joint weights for seed 53, reloaded and verified
identical metrics. Two unit tests verify conflict projection, private
gradient preservation, norm balance and invalid-mode handling.

Reproduce:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.joint_retention.run
PYTHONPATH=src:. python -m pytest tests/test_joint_retention.py
```
