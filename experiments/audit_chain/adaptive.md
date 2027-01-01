
Run `PYTHONPATH=src:. python experiments/audit_chain/adaptive.py` for
path-directed verification. Each result contains correct, wrong, abstained
and total audit calls. Policies stop when budget is exhausted or a cycle
appears. Global ranking uses all 128 estimated uncertainties. Path
verification only checks visited nodes with positive estimated uncertainty.
The comparison uses exact simulated audits. Results vary substantially with
depth and shared or late errors. The path policy can follow an incorrect
edge and exhaust its budget.
