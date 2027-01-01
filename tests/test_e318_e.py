from experiments.e318_e.run import run


def test_e318_e_source_family_holdout_and_silent_inversion_controls():
    result = run()
    holdout = result["source_family_holdout"]
    assert holdout["heldout_abstains"]
    assert holdout["heldout_family_posterior"] is None
    assert holdout["known_family_posterior"] is not None

    inversion = result["silent_inversion"]
    assert inversion["pairwise_models_equal"]
    assert inversion["opposite_orientation"]

    anchor = result["delayed_anchor"]
    assert not anchor["decision_before_last_reveal"]
    assert anchor["decision_tick"] == 24
    assert anchor["agreements"] == 10
    assert anchor["detected"]
