import pytest

pytest.importorskip("torch")

from experiments.scope_acceptance.fixtures import build
from experiments.scope_factorized_memory.run import labels, lexical
from experiments.scope_factorized_memory.wrapper_transfer import wrap


def test_wrapper_augmentation_has_same_answer_and_no_duplicate_query_roles():
    for family in ("siblings","dispatch"):
        case=build(7719,family,1)[0]
        prompts=[wrap(p,y,77) for p,y in zip(case.quad.prompts,case.quad.answers,strict=True)]
        for p in prompts:
            roles=labels(p,lexical(p))
            assert roles.count(6)==roles.count(7)==1
            assert p.count(b"return ")==2
