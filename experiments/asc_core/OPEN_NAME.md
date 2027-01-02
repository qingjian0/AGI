# Can a frozen generator supply names outside the visible candidates?

Run python open_name.py > refit.json and python open_name.py --replay
with CPython 3.12.16, torch 2.16.0+cpu and the package versions in
open-name.json. The script reads installed Python sources as data and
skips tests directories and test_ files. It removes exact (left,right)
duplicates against the previous standard library splits and across packages.

Use the seed-0 window model. Visible candidates come from 192 left and
63 right bytes. The generator sees 24 left and 8 right bytes. Compare
greedy decoding and beam width 5 with at most 32 steps including EOS.
Retain finished paths in the beam and filter invalid identifiers, keywords
and visible names after decoding. Rank by total sequence log probability.
Switch when the generator logit plus the best remaining sequence log
probability exceeds the maximum copy logit by more than the threshold.
Tune on 394 standard library TEST rows by correct count, then fewer switches.
Both thresholds were zero. No changes to the default inference path.

| Package | N | Copy | Greedy | Beam 5 |
|---|---:|---:|---:|---:|
| Jinja2 |482|170|172|172|
| Packaging |434|171|174|174|
| NetworkX |2226|716|714|712|
| Total |3142|1057|1060|1058|

Of 560 missing names, beam search proposed 41 (reachable), ranked 35
first among out-of-list choices (first), and actually selected 5 (fixed).
Six were lost to ranking, 30 to switching, and 519 were never proposed.
Greedy proposed 31 and selected 5. Beam broke four correct copies versus
two for greedy. Both regress on NetworkX. The small net improvements do
not establish a robust advantage. Prior full-context reranking results
used different data and a different checkpoint and cannot be compared
directly. Missing from the local list does not mean unseen in training.
Next measure longer context retrieval on the same missing cases before
increasing beam width. No speed, multi-seed or free-form coding claims.

## Lexical coverage follow-up

Run python name_coverage.py on the same splits. Keeping 63 right bytes,
the number of missing identifiers drops from 560 to 275, 108 and 25 for
192, 384, 768 and 1536 left bytes respectively. This measures membership
only. Candidates can include partial words at the boundary and distractors.
An adaptive retrieval study must evaluate ranking accuracy and latency.
