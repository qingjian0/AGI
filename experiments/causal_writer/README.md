# Prefix-only write routing with bounded streaming carry

The input-conditioned AutoWriter routes from the entire supplied sequence.
That is legitimate for completed episodes, but its earlier write rates can
depend on later pairs. It cannot simply be used for causal unit-by-unit
processing. CausalWriter is an opt-in subclass with identical parameters and
task heads; each write gate sees the current observed pair and the cumulative
mean of prior observed pair embeddings, never future pairs.

For a pair vector z_t = [k_t; v_t] and Boolean mask m_t, the carry is
(S_t, A_t, N_t), where A_t = A_(t-1) + m_t z_t and N_t = N_(t-1) + m_t.
The router uses A_t / max(1,N_t); the existing three writer logits are mixed
before sigmoid. The same delta rule updates S_t. A masked pair contributes
nothing to either memory or routing statistics. Carry is functional and
differentiable, with the same update order whether the episode is provided
whole or chunked. At width 24 with FP32, the matrix is 2,304 bytes and the
additional carry is 200 bytes (48 floats and one int64), excluding metadata.
There are no extra learned parameters compared with AutoWriter.

The tests verify both additive and delta modes, soft and hard routing, masks
including invalid padding payloads, empty chunk identity, exact observation
count, FP64 full/chunk state and gradient equivalence, unchanged parameter
shapes and rejection of malformed active IDs/carry. The implementation is
causal only for the supplied pair stream, not a solution to autonomous task
recognition. Existing completed-episode AutoWriter weights can be loaded
but their quality need not transfer to prefix routing. No default change.

The matching training study is in ../writer_capacity_next. Its vectorized
prefix reference is equivalent to the package streaming implementation
in the unmasked FP64 reference cases (maximum state difference 8.33e-17,
router gradient difference 2.22e-16). Its prefix model has slightly worse
held-code BPB than whole-episode routing; causal correctness is not a
claim of improved model intelligence.
