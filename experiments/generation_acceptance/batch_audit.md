# Independent batch audit: generation, held separation and supervision

Read current run.py sources and auxiliary diagnostics of the five concurrent
research tracks. Executed independent data reconstruction and causal prefix
tests on CPU (no optimizer updates). This is an acceptance scope audit, not
a claim of replication of all training. No owner files edited.

| Track | Information separation | Actual inference and budget |
|---|---|---|
| copy_sequence_risk | Reconstructed 1,680 original training query/demo calls. New same/long/held panels contain 156 distinct queries and 156 distinct support calls (paired rows share support); zero query/support intersection and zero overlap with inherited calls. New train excludes whole test call set, including support. Same and long use inherited operation families; held are distinct from five training functions but observed prior held benchmarks. | Fixed 24-byte free generation; generated newline stops. Both NLL and risk arms make 16-byte training rollouts and score the generated trajectory; same supervised examples and updates but changing trajectory bytes/length and loss gradients mean not strictly equal FLOPs. Beam diagnostic uses deterministic 24-byte limit. No rank metric interpreted as free correctness. |
| semantic_noncopy | Generated 288 unique held prompts (144 pairs); every pair has identical input byte multiset, every example has a true output digit absent from prompt. Training for seeds 307/311 each 240 distinct prompts, zero train/test overlap. Known arithmetic families and longer operands are separate from unseen comb/perm. | Fixed 12-byte free generation; magnitude auxiliary sees true numeric scalar and pair order *during training*. Matched computation path except objective coefficient. Teacher forced scoring separate. Magnitude hook uses causal prefix; actual 16-case random-init probe changing all answer suffix bytes and then removing suffix entirely produced max estimate change 0.0 in both cases. Original pairs swap digits within first operand; scalar order may be monotonic shortcut, so cross-operand balanced audit is important. |
| learned_abstraction | Four 48-row panels ("seen", "composition", "syntax", "new_family") exact full prompt isolation by mutable forbidden set. All 96 paired inputs match multiset. Auxiliary explicitly supervises known operation IDs in training. Per-panel true numerical answer occurs among visible demo outputs 14/48,9/48,7/48,24/48; all answer digits already appear in raw prefix 39/48,42/48,42/48,44/48 (newline excluded for this check). These are visible-information collisions, not test leakage, but no guarantee of noncopyable outputs. | Fixed 8-byte free generation. Train uses same 8 target examples, 8 auxiliary support examples and code windows per update; role/operation family allowed in analytic baseline, not model inference. Separate centroid probe uses labelled support calibration, not autonomous free generation. |
| active_structure | Reconstructed 275 train layouts, 85 held layouts and 360 novel-symbol layouts; intersections train/held and train/novel zero. Independently tested 40 episodes ×4 actions: counterfactual changes hidden target on every episode; actual observed prefix identical iff action is uninformative. For deterministic decoder both correct requires selecting target slot. | One known action among 4 ASCII choices then one unrestricted final byte; not multi-byte open generation. Equal query counts; reward-only selection objective and random action baseline. Informative observation literally contains correct one-byte value: evidence acquisition, not semantic inference. No hidden answer fed to model except that legitimately observed action result and training target. |
| continual_free_generation | New training upper/lower/swapcase vs held capitalize/casefold and longer same-family; training exclusions by function+argument. Independently reconstructed old-copy panel and replay anchor: zero overlap of combined query+support sets with each other and inherited 1,680 training calls; shared fixed new-family demo examples are known visible support not held targets. | Fixed 24-byte generation. Joint/low LR/trust same new/old/anchor supervised examples and update attempts; trust interpolation adds guard forwards, rejected steps still advance Adam moments, no promise of equivalent model movement/FLOPs. Fixed anchor score is training information, not held inputs; independent source diagnostic uses another actual CPython source panel, not hidden target-length. |

The synthetic task and code panels depend on shared SequenceData and may share
prior family distributions or training files. Exact call/prompt isolation does
not imply cross-domain natural-language generalization. Fresh test seeds are not
independent model initializations when checkpoints are inherited; inherited
checkpoints are increasingly specialized. Ranked answers, latent probes,
teacher forcing and analytic oracles are distinct from free correctness.

## Reproduce principal checks

From repository root (training dependencies installed):

```python
import random
from collections import Counter
from experiments.copy_sequence_risk import run as cr
from experiments.semantic_noncopy import run as sn
from experiments.learned_abstraction import run as la
from experiments.continual_free_generation import run as ct
from agi_ai.active_structure import layouts, sample

inherited = cr.prior_calls()
s,e = cr.build_panel(cr.TRAIN,66311,6,inherited,False)
l,e = cr.build_panel(cr.TRAIN,66312,6,e,True)
h,e = cr.build_panel(cr.HELD,66313,6,e,True)
qs = [c.call for p in (s,l,h) for rr in p.values() for c,_ in rr]
ds = [d.call for p in (s,l,h) for rr in p.values() for _,dd in rr[::2] for d in dd]
assert len(set(qs)) == len(qs) == len(set(ds)) == len(ds) == 156
assert not (set(qs) & set(ds)) and not inherited & (set(qs)|set(ds))
num = [r for name in sn.TRAIN for seed,long in ((333,False),(334,True))
       for r in sn.panel(name,random.Random(seed),12,long=long)]
num += [r for name in sn.HELD for r in sn.panel(name,random.Random(335),12)]
forbidden = {r.prompt() for r in num}
assert len(forbidden) == len(num) == 288
assert all(r.missing_digit() for r in num)
assert all(Counter(a.prompt()) == Counter(b.prompt()) for a,b in zip(num[::2],num[1::2]))
for seed in (307,311):
    rng = random.Random(seed)
    train = {r.prompt() for name in sn.TRAIN for r in sn.panel(name,rng,24,forbidden)}
    assert len(train) == 240 and not train & forbidden
assert not set(layouts('train')) & set(layouts('held'))
assert not set(layouts('train')) & set(layouts('novel'))
for a in range(4):
    for i in range(40):
        ep=sample(random.Random(i),layouts('held'))
        assert (ep.observe(a)!=ep.intervene().observe(a))==(ep.keys[a]==ep.goal)
        assert ep.answer()!=ep.intervene().answer()
old=ct.panel(ct.OLD_FUNCTIONS,6781,n=2)
rep=ct.panel(ct.OLD_FUNCTIONS,6782,n=2)
def all_calls(p):
    return {v.call for rr in p.values() for c,s in rr for v in (c,*s)}
assert not all_calls(old) & all_calls(rep)
assert not (all_calls(old)|all_calls(rep)) & inherited
forbidden=set()
for i,k in enumerate(('seen','composition','syntax','new_family')):
    p=la.panel(7123+i,k,24,forbidden)
    assert all(Counter(a.prompt)==Counter(b.prompt) for a,b in p)
    rows=[c for pair in p for c in pair]
    print(k,len(rows),sum(int(c.answer) in [d[-1] for d in c.demos] for c in rows),
          sum(set(c.answer.rstrip())<=set(c.prompt) for c in rows))
```

Causal hook check: initialize NumericSequence with torch.manual_seed(917),
16 examples from semantic_noncopy.panel('add', Random(981), 8). Compare
model.supervised(...)[3] under original input, input with every byte after
prompt index shifted by 1 modulo 256, and hook at decoder input on prompt-only
input. The resulting estimates were bit-identical in the observed CPU run
(maximum absolute difference 0.0). This check concerns tested implementation,
not all possible future modifications.

**Acceptance disposition:** no concrete direct evaluation-answer / reference-length
leakage found in the audited free-generation paths. Scientific restrictions above
must remain explicit; no broad autonomy claim or default promotion follows.
