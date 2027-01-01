# ASC-3 · bounded experiment synthesis

Run from repository root with Python 3.12 (CPU, standard library):

    PYTHONPATH=src python experiments/asc_active/run.py

Regenerates results.json. No optimizer or new neural weights. ASC-2 fits four
rules from one unambiguous syntax example with no overwrites. An enumerator
generates 188 valid probes on two names and two digits, up to three writes.
Active selection minimizes worst surviving group size, breaking ties by
length then enumeration order. Random draws without replacement from the same
pool, including many uninformative probes. Equal query caps, unequal compute.
The callback simulates forward value propagation independently of the rule
interpreter. Noiseless observations, acyclic initialized references only.

Seeds 13/29/47, 32 trials per seed in each of two syntax directions. Each
session is scored on three renamed chains of depths 2/12/96 with held digits.
Same underlying problems across directions, modes and methods. 576 readings
per mode are repeated measures of a few laws, not independent rule draws.
Counts missing from JSON are zero. Trace outputs are ASCII integer codes.

| Environment | Random <=2 correct | Active <=2 correct | Active plus challenge |
|---|---:|---:|---:|
| First write wins |312|576|576 correct|
| Snapshot |0|576|576 correct|
| Live links |24|576|576 correct|
| One-hop propagation outside family |0 (24 wrong)|0 (576 wrong)|576 abstain|

Without observations all abstain. First-write retains two indistinguishable
rules after one question. Unique identification is unnecessary for agreement.
For one-hop, the first two questions cannot disambiguate live references.
The additional probe spends one extra query on a two-hop chain, rejecting
all candidates if inconsistent. This is detection, not learning the new law.

Development history: after observing the failure we added a targeted challenge.
The initial search linked c after overwriting a, still producing 576 errors
(archived late_link.json; remove the temporal guard in transfer_challenge to
replay). Requiring both edges before mutation exposed the missing rule.
Thus this is a post-hoc regression panel, not independent confirmation.
No general open-set guarantee, parser learning or unrestricted graph synthesis.
