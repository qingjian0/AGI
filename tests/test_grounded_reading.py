import random
from collections import Counter

import pytest

from agi_ai.grounded_reading import HELD, TRAIN, LexicalGrounder, load_notes, pair, panel


def test_sources_questions_and_matched_counterfactuals():
    notes=load_notes()
    assert len(notes)==32
    assert {row[0] for row in TRAIN}.isdisjoint(row[0] for row in HELD)
    for split in ("train","held"):
        for a,b in panel(notes,split,19,3):
            assert a.answer!=b.answer
            assert Counter(a.prompt)==Counter(b.prompt)
            assert Counter(a.scrambled)==Counter(a.prompt)
            assert a.prompt!=b.prompt and a.prompt!=a.scrambled
            assert a.answer.rstrip() in a.prompt and b.answer.rstrip() in b.prompt
            assert a.answer.rstrip() in a.scrambled and b.answer.rstrip() in a.scrambled


def test_lexical_context_has_unseen_document_names_without_test_fit():
    notes=load_notes()
    train={x[0] for x in TRAIN}
    lexical=LexicalGrounder([n for n in notes.values() if n.source in train])
    rows=panel(notes,"held",77,2)
    # A context retrieval reference can return names outside the train set.
    got=[lexical.guess(e)==e.answer for g in rows for e in g]
    assert sum(got)>len(got)//2


def test_answer_loss_covers_terminator_not_prompt():
    torch=pytest.importorskip("torch")
    from agi_ai.grounded_reading import encode

    examples=list(pair(load_notes(),TRAIN[0],random.Random(1)))
    for scrambled in (False,True):
        x,y,valid,target=encode(examples,scrambled=scrambled)
        for i,e in enumerate(examples):
            assert bytes(y[i,target[i]].tolist())==e.answer
            assert target[i].sum()==len(e.answer)
            assert torch.all(valid[i,target[i]])
            prompt=e.scrambled if scrambled else e.prompt
            assert bytes(x[i,:len(prompt)].tolist())==prompt


def test_free_generation_ignores_reference_and_reference_length():
    torch=pytest.importorskip("torch")
    from dataclasses import replace

    from agi_ai.unified_sequence import UnifiedSequence
    from experiments.grounded_reading.run import BUDGET, free

    torch.manual_seed(9)
    model=UnifiedSequence(width=8,memory=True)
    e=pair(load_notes(),TRAIN[0],random.Random(1))[0]
    alt=replace(e, answer=b"a-different-and-much-longer-answer\n")
    got=free(model,[e,alt])
    assert got[0]==got[1]
    assert len(got[0])<=BUDGET
