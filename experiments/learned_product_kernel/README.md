# Multiplication acquired using a frozen learned addition core

Two complementary restricted experiments extend the previous one-operation
transfer. Decimal segmentation and positional grade-school decomposition are
explicit hypotheses, not discoveries. The same existing three addition-only
kernels from native_multioperation_cell are frozen and unchanged. Their hard
argmax realization uses the learned transition table, learned input chart
and initial carry, not Python arithmetic. On 128 fresh 32-digit addition
examples per seed, original soft model and hard realization exactly agree
with each other and reference. The original addition-only weight hashes are
recorded; every source tensor remains bitwise equal before and after.

## Local digit product and composition

Three random seeds. Train a 2,000-parameter 10x10x2x10 categorical digit
product table using only final one-digit multiplication labels: 200 AdamW
steps per seed, batches64. 600 steps, 38,400 presentations. All 100 local
digit combinations seen during training: memorizing this small table is a
valid solution, not generalizing to missing local combinations. No long
multiplication labels or exact intermediate carry supervision.

Each learned product emits units/tens digits. A fixed positional operator
aligns these into sparse contributions and sums with the frozen learned
adder using a balanced tree. No multiplication of operand values at
candidate inference. There is explicit restricted assignment parsing: the
given operation glyph and operand names are read with the existing parser
(the product glyph is mapped to its accepted plus glyph for operand
extraction only). Long held inputs 2/4/8/16/32/64 digits are generated
independently, 32 causal/nuisance quadruples per length, 192 quads /768 unique
prompt records, same multiset across variants. Each answer contains a digit
not in the prompt. Product output may be up to128 decimal digits plus EOS.
Same held inputs for all seeds; pooled model calls not independent worlds.

| Frozen control (3 seeds) | exact /2304 | strict /576 |
|---|---:|---:|
| trained local table + learned addition |2304|576|
| trained table + random frozen addition |0|0|
| trained table + carry reset in learned addition |174|15|
| untrained product table + learned addition |0|0|
| given exact local product table + learned addition |2304|576|

All three learned tables recover100/100 one-digit products. All three
addition cores retain384/384 pooled held addition predictions, both
original soft and hard realizations. Explicit known table is equally
effective; no claim of surpassing ordinary multiplication.

## 100-parameter chart: more direct reuse

Replace the learned 2,000-param digit table by a 10x10 multiplicity
chart (100 trainable logits, 20x fewer parameters). A fixed hypothesis
generator enumerates zero through nine repetitions of each digit using
only frozen learned addition. Training sees final one-digit products,
not count indices, and learns selection probability via marginalizing
candidates equal to the final answer. Each of three seeds uses same
120x64 training budget for learned and random frozen addition, 720 actual
updates /46,080 presentations. Hard chart argmax learns 0..9 exactly in
all three learned-add seeds; random-kernel matched arms fail. The
learned chart's selected repeated-add output becomes the local product
table in the same positional composition. Long exact2304/2304, strict576/576
vs random frozen addition0/2304 and0/576. Source addition128/128 per seed
under both soft and hard on each independent arm, parameters unchanged.

Combined controlled training: 1,320 AdamW updates,84,480 one-digit
presentations,9 new NPZ. Duplicate development replay not counted.
Weight replay verifies every held output and metrics (16,128 product
prompt calls across all arms). No GPU. Caveats: supplied variable
binding, decimal coordinates, candidate repetition counts, and
grade-school positional law. The 100-param chart learns which enumerated
candidate to select; it does not invent multiplication or establish
semantic generalization. The controls show reusable learned additive
transition matters within this architecture.

Reproduce:
```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_product_kernel.run
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_product_kernel.multiplicity
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m experiments.learned_product_kernel.replay
PYTHONPATH=src:. python -m pytest tests/test_learned_product.py
```
