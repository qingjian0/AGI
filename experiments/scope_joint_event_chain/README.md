# Independent integration of learned indent and call events

Frozen prefix gate, learned lexical call/return events, learned 9-weight
frame router and frozen subtraction cell. No new training. Two matched
checkpoint pairs and fresh CPython-verified data seeds19871/19873,64 base
quadruples across four scope families, reformat into four indentation
styles (2/7 spaces, tabs, globally nonuniform) for 256 condition-worlds,
1,024 input sources (styles share base programs). Five arms × two seed
pairs =10,240 actual prompt calls. Call classifier has off-line role
supervision; prefix gate has off-line leading-byte labels. Generic lexical
segmentation, normalized rank-to-depth mapping, explicit call scheduling,
nonlocal/declared frame state law, and subtraction operation supplied.
No true answer or operand at inference. No explicit tail-call heuristic in
joint_learned. Oracle prefix is a diagnostic, not independent intelligence.

| Combined fresh four-style panel | exact /2048 | strict /512 |
|---|---:|---:|
| original fixed4 + explicit tail cue |0|0|
| oracle normalization + old explicit tail cue |1976|492|
| oracle normalization + learned call |1976|492|
| learned prefix + learned call |1976|492|
| learned prefix + old call without tail cue |1464|364|

This joins two independently learned mechanisms and removes their previous
specific fixed indentation width and explicit tail-call cue; external
frame/role structure is still present. Exact upper bound here is
normalization plus *same learned role reader*, not the CPython interpreter.

## Fresh uppercase identifiers, nonuniform indentation

Fresh seeds19931/19949,64 base quads,256 inputs. 2 seed pairs ×2 readouts
=1024 actual prompts. Same learned caller with oracle prefix 460/512
strict114/128, learned prefix 24/512 strict5/128: truly unseen character
categories were unconstrained. This is not a tail-call or arithmetic failure.

Conservative fixed prior tested on same frozen prefix weights: any byte
not present in the training line set (213 categories) is set to reject
leading-prefix membership; no new supervised labels or train steps.
On uppercase, 24→460/512 and strict5→114/128, matches oracle normalization.
Fresh original lowercase/nonuniform panel 494/512 remains unchanged.
Two seeds ×2 panels ×256 =1024 extra prompt calls. This is a hand-specified
unknown-category guard, not learned recognition of arbitrary whitespace;
unknown *valid* indentation could be rejected, and arbitrary Python
syntax remains unsupported. Results are conditional, no default promotion.
Total root frozen prompt calls 12,288.

Reproduce with modules run, uppercase, unknown_guard. Full compressed
evidence and compact summary included.
