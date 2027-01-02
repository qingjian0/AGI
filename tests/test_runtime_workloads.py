"""The trace workload generator must support delayed execution of cases."""
from experiments.binding_execution.runtime_data import workloads


def test_workloads_bind_each_emitted_case():
    def evaluate(items):
        # The parser has no value equality, but all workload representations
        # are deterministic within a single interpreter.
        return [(split, module.__name__, repr(work())) for split, module, work in items]

    immediate = evaluate(workloads())
    deferred = evaluate(list(workloads()))
    assert len(immediate) == len(deferred) == 384
    assert immediate == deferred
