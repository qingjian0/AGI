# State carry and ragged-stream contract

This is an engineering/numerical probe for the inherited RelationState writer in Core,
not a learned long-context ability result. Previously each call allocated a zero
state regardless of prior chunks. In a constructed orthogonal-code example,
write (1,8), then (2,9) in separate calls: resetting loses relation 1→8; carrying
the preceding matrix preserves it. Padded zero pairs were treated as real writes;
negative IDs aliased the last symbol via advanced indexing.

Now initial_state continues the same ordered recurrence without mutating the
incoming matrix. A Boolean write_mask excludes arbitrary padding IDs before
lookup and zeroes the write rate; default calls and full-stream results remain
unchanged for valid observations. Explicitly detach carry only for truncated
backpropagation. Model weights/codebook must stay fixed across chunks.

For normalized key k and scalar gate 0≤β≤1, the difference between two states
under the same observations is D'=(I−βkkᵀ)D. The factor's eigenvalues are 1 and
1−β||k||² in [0,1] for ||k||≤1, so ||D'||_F≤||D||_F in exact arithmetic.
This does not guarantee retained information: repeated correlated writes may
erase state differences. Chunking does not improve memory capacity.

Reproduce with PYTHONPATH=src python experiments/state_stream/run.py and
PYTHONPATH=src python -m pytest tests/test_state_stream.py. Five random-init
seeds, eight streams each, 1,025 positions, FP64 CPU; the same valid masked
writes and nonzero state are compared across chunk sizes 1/17/128/513. Reset
is a deliberately broken continuation control. Gradient parity and negative
input rejection are separate tests. No optimization or training was performed.

All 20 seed/chunk arms reproduced full state exactly (maximum absolute carry
error 0); the reset-vs-full maximum absolute errors ranged 0.006265–0.577797.
The largest final ratio of two-state Frobenius distance to initial distance
was 0.00046795, illustrating substantial contraction/forgetting, not recall.
Tests passed 7/7 (four new cases, three pre-existing). Prior Core benchmark
uses the contents of state.py as byte training data; reproduce its historical
scores at pinned commit 9e62542acad41233694bab2e78849e8f4924d5f6, not with
the changed source bytes at this commit.
