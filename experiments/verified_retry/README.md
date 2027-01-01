# Verified retry learning from actual first attempts
Run `PYTHONPATH=src:. python -m experiments.verified_retry.run`.
All arms inherit the same previously project-trained byte model (behavior
contrast checkpoint). Two independent data seeds, each 60 updates per arm.
A frozen copy actually generates its attempts on fresh training inputs.
Direct supervision, retry without verdict, and retry with the offline
allowlisted CPython execution verdict receive the same correct answer bytes
and real code rehearsal. Retry prompts use extra observed bytes, thus compute
is not matched. No answer is present in the feedback prompt. Held examples
are newly sampled from the prior behavior family's source-separated panel,
not new source families relative to every earlier project experiment.
All first and second attempts use the fixed 24-byte generation limit.
A blind retry replaces every output; gated retry retains known correct outputs
using a perfect external verifier. Gated results are not autonomous correction.
The setup tests offline feedback-conditioned learning, not online RL or
general self-correction. Compare SCoRe (arXiv:2409.12917) for online correction
under the policy's own error distribution; this implementation is not SCoRe.

Results: 360 actual AdamW updates (2 data seeds ×3 arms ×60).
Across the 960 cached training attempts, the frozen model got only 74
correct; this highly imbalanced feedback means learning to use the verifier
is especially hard. Held over 96 examples: direct first 7 correct,
unchecked retry training first 0, verified retry first 2. Blind unchecked
retry exact 4/3/5, blind verified retry exact 4/3/3. External gated unchecked
retry 7/3/7, gated verified retry 7/3/5. The latter paired both is 0/48
for all; gated unchecked in verified-training arm 1/48. Mean held code
BPB 3.58975/3.61378/3.61218. Verifier feedback has not improved performance
over the same training target exposure or unchecked retries, no promotion.
