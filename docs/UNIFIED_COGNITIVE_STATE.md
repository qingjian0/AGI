# Unified cognitive state contract

The first shared state boundary is implemented in `src/agi_ai/cognitive_state.py`.
It composes the existing immutable concept/relation graph and symbolic world
state with provenance-bearing evidence observations:

- `CognitiveState`: accepted concepts and directed relations.
- `WorldState`: currently represented symbolic environment facts.
- `ClaimKey`: stable subject/relation/object identity.
- `EvidenceObservation`: source, source version, polarity, confidence, tick,
  and optional external verification reference.
- `CognitiveSnapshot`: immutable envelope and cross-reference validation.

Conflicting evidence is retained as distinct observations. The snapshot does
not average evidence, infer source independence, or convert an observation's
confidence into a calibrated truth probability. Those are separate learning
and calibration operations. Existing modules continue to work independently;
this contract is a stable integration boundary, not a completed unified AGI
model and not a learned memory or world model. Schema version 1 provides canonical JSON serialization and validated round-trip reconstruction; graph collections and evidence records are defensively frozen at the boundary.

Run the focused contract tests with:

```bash
PYTHONPATH=src python -m pytest tests/test_cognitive_state.py tests/test_cognition.py tests/test_world_model.py
```
