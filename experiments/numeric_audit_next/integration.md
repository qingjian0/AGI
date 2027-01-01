# Numeric inference integration check

The default Core discovery strategy remains additive cycles. The alternative
`Core.discover_numeric(..., strategy="doubling")` is opt-in, uses the same
oracle and budget contract, and never changes neural parameters. The
mathematical inference is conditional on the supplied arithmetic family and
correct carry semantics, not learned neural arithmetic.

A second issue was reproduced against source revision a205875:
`execute_with_evidence` ignored requested verification after narrowing two
or more candidates to one. A deliberately inconsistent oracle returned the
chosen mapping during selection and a different mapping on held-out queries.
The original pipeline returned (b'20', 0) with no verification object. The
repaired pipeline returns no output and reports contradiction (7 checking
observations). Both active selection and checking now share the response
budget and split alpha on multi-candidate execution. Initial singleton
checking retains the whole budget. This does not certify arbitrary
out-of-family behavior: the proof remains conditional, and supplied
verification responses must be fresh.

Tests: `pytest tests/test_numeric_final_verification.py` checks post-selection
rejection, successful verification, total response-call accounting, budget
exhaustion, opt-in Core entrypoint, and unchanged neural parameters.
