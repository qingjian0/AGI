import pytest

torch = pytest.importorskip("torch")

from experiments.scope_acceptance.fixtures import build
from experiments.scope_factorized_memory.run import labels, lexical
from experiments.scope_learned_chain.run import compile_events, result_pair


def test_compiler_preserves_scoped_causal_intervention_with_supplied_roles():
    case=build(1747,"deep",1)[0]
    for prompt,gold in zip(case.quad.prompts,case.operands,strict=True):
        words=lexical(prompt)
        roles=labels(prompt,words)
        # Exact identity for this isolated unit test, not experimental inference.
        vocabulary={w.group():j for j,w in enumerate({w.group():w for w in words}.values())}
        keys=torch.eye(len(vocabulary))[[vocabulary[w.group()] for w in words]]
        assert result_pair(compile_events(prompt,words,roles,keys),None,True)==gold


def test_reject_ambiguous_event_instead_of_inventing_value():
    p=build(1747,"siblings",1)[0].quad.prompts[0]
    words=lexical(p)
    with pytest.raises(ValueError):
        compile_events(p,words,[0]*len(words),torch.zeros(len(words),2))


def test_tail_call_prior_is_explicit_and_needed_for_shadow():
    case=build(1747,"shadow",1)[0]
    for prompt,gold in zip(case.quad.prompts,case.operands,strict=True):
        words=lexical(prompt)
        roles=labels(prompt,words)
        vocabulary={w.group():j for j,w in enumerate({w.group():w for w in words}.values())}
        keys=torch.eye(len(vocabulary))[[vocabulary[w.group()] for w in words]]
        with pytest.raises(ValueError,match="no reachable learned query"):
            compile_events(prompt,words,roles,keys)
        assert result_pair(compile_events(prompt,words,roles,keys,tail_call=True),None,True)==gold
