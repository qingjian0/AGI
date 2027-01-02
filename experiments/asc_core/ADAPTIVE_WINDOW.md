# Window size, ranking and CPU cost

From experiments/asc_core use the CPython 3.12.16 environment in OPEN_NAME.md.
Run python adaptive_window.py > baseline.json and python indexed_window.py > times.json.
Both scripts also accept --replay. Timing is excluded from equality checks.
The indexed script verifies calibration, total and project metrics against
adaptive-window.json. The lexical implementation builds sets once per context
instead of compiling and searching patterns for every name. Aggregate agreement
does not prove equivalence on arbitrary inputs.

Same 3,142 third-party examples as open_name.py, already explored. Only the
394 standard library calibration rows select the threshold (maximize correct,
break ties by fewer expansions). Calibration triples are threshold, correct,
negative expansions. Adaptive starts at local192 and repeats retrieval and
scoring with full1536 if the prefix exceeds 192 bytes and the generate logit
minus the highest copy logit exceeds -6. It expands 1,761 rows. All policies
copy only. The right window stays at 63 bytes. Full refers to the frozen
hybrid-state checkpoint, not an unlimited window.

| Policy | Correct | Missing | Fixed | Broken | Original s | Indexed s |
|---|---:|---:|---:|---:|---:|---:|
| local192 |1057|560|0|0|5.473|0.866|
| full192 |934|560|181|304|5.526|0.974|
| full384 |1106|275|381|332|8.547|1.339|
| full768 |1223|108|489|323|14.865|1.840|
| full1536 |1316|25|575|316|31.822|2.009|
| adaptive |1282|116|387|162|25.482|2.311|

Fixed and broken compare to local192. With the same full checkpoint, widening
from 192 to 1536 adds 382 hits. Against local192, full1536 gains 36 on Jinja2,
37 on Packaging and 186 on NetworkX. Adaptive wins on Jinja2 (213 vs 206)
but loses overall. Once feature extraction is indexed, rescoring expanded
rows costs more than always running full1536 in both indexed passes
(second run 2.093 vs 1.918 seconds).

Times are single-thread CPU wall seconds for sequential retrieval, feature
construction and model scoring on parsed inputs, excluding setup, parsing,
calibration and metrics. One original pass, two indexed passes, no controlled
latency benchmark. No default inference changes or claims about generation
speed. Next test reusing scores and features across expansions. Validate
on new projects and multiple training seeds before promoting a policy.
