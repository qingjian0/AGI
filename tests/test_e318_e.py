from experiments.e318_e.evaluate import run as run_evaluation
from experiments.e318_e.run import run as run_controls


def test_e318_e_deterministic_protocol_controls():
    result = run_controls()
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


def test_e318_e_multiseed_holdout_threshold_and_anchor_protocol():
    result = run_evaluation()
    config = result["config"]
    assert config["seed_count"] == 10
    assert config["thresholds_fitted_before_test"]
    assert not config["heldout_family_used_for_training_or_thresholds"]

    for method in ("pooled_joint", "pooled_marginal", "context_joint", "context_marginal"):
        assert result["summary"]["seen_families"][method]["n"] == 2560
        assert result["summary"]["heldout_family"][method]["n"] == 2560
        assert all(
            abs(row["validation_coverage"][method] - 0.25) < 1e-12
            for row in result["per_seed"]
        )

    context_joint = result["summary"]["heldout_family"]["context_joint"]
    assert context_joint["coverage"] == 0.0
    selectors = result["summary"]["selector_comparison"]
    assert selectors["seen_families"]["e317_supplied_groups"]["n"] == 2560
    assert selectors["seen_families"]["e317_unanimous"]["n"] == 2560
    assert selectors["seen_families"]["e318d_context_guard"]["n"] == 2560
    assert selectors["heldout_family"]["e318d_context_guard"]["coverage"] == 0.0
    assert selectors["heldout_family"]["always_abstain"]["coverage"] == 0.0
    assert (
        selectors["seen_families"]["e317_unanimous"]
        == selectors["seen_families"]["e318d_context_guard"]
    )
    assert (
        result["summary"]["seen_families"]["context_joint"]["seed_ci95"]
        ["coverage"]["n_seeds"] == 10
    )
    assert (
        result["summary"]["anchor_streams"]["stable"]["seed_ci95"]["n_seeds"]
        == 10
    )
    anchors = result["summary"]["anchor_streams"]
    assert anchors["stable"]["streams"] == 1000
    assert anchors["shifted"]["streams"] == 1000
    sweep = result["summary"]["anchor_sweep"]
    assert len(sweep) == 9
    assert all(
        cell[mode]["streams"] == 1000
        and cell[mode]["seed_ci95"]["n_seeds"] == 10
        and cell[mode]["decision_tick"] == cell["sample_size"] + cell["delay_ticks"]
        for cell in sweep
        for mode in ("stable", "shifted")
    )
    cells = {
        (cell["sample_size"], cell["delay_ticks"]): cell for cell in sweep
    }
    assert cells[(15, 3)]["shifted"]["rate"] < 0.95
    assert cells[(21, 3)]["shifted"]["rate"] >= 0.95
    assert cells[(21, 3)]["stable"]["rate"] <= 0.01
    assert cells[(31, 3)]["shifted"]["rate"] >= 0.95
    assert anchors["stable"]["rate"] <= 0.03
    assert anchors["shifted"]["rate"] >= 0.90
    assert result["summary"]["silent_inversion"]["opposite_orientation"]
