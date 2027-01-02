# Frozen scope binding bottleneck: boundaries vs both variable roles

On the four learned raw routers in scope_raw_binding_learning, replay all
1,152 unique scope programs and use the same frozen arithmetic transducer.
For each input choose the four predicted span endpoints. Five readout arms:
raw (reproduces all archived outputs exactly), snap only within the same
contiguous digit literal (explicit byte-class prior, no true role), replace
left operand with CPython oracle, replace right operand with oracle, or
replace both. The latter three are diagnostics, not learned abilities.
Invalid predicted spans abstain. 4 frozen weight files, 23,040 actual
model prompt calls, zero training. Evidence contains endpoint predictions
and actual generated outputs for each arm, not just scores.

| same 2 seeds/arm | free exact / 2,304 | strict / 576 |
|---|---:|---:|
| position raw |88|0|
| position snapped |88|0|
| position oracle-left |565|0|
| position oracle-right |659|0|
| position both oracle |2304|576|
| content raw |53|0|
| content snapped |53|0|
| content oracle-left |713|0|
| content oracle-right |643|0|
| content both oracle |2304|576|

Simple boundary snapping changes no correct outputs. Even perfect binding
of either one operand doesn't recover a single strict quadruple. The
primary failure is bilateral role selection under scope changes, not just
digit endpoints. Both-oracle saturation confirms arithmetic cell interface
works under this data distribution. This is a diagnostic on the same prior
panel and weights, not fresh independent generalization evidence. No
promotion of either router.

Reproduce: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.scope_binding_diagnosis.run`.
