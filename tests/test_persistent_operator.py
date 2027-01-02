import pytest

from agi_ai.persistent_operator import endpoint_distribution, resampled_distribution


def test_shared_hidden_involution():
    laws = (((0, 1),), ((1, 0),))
    assert endpoint_distribution(laws, (1, 1), 0, (0, 0)) == (1., 0.)
    assert resampled_distribution(laws, (1, 1), 0, (0, 0)) == (.5, .5)


def test_nonbijective_and_shared_multi_operation():
    laws = (((0, 0, 1), (1, 2, 2)), ((2, 1, 1), (0, 0, 1)))
    assert endpoint_distribution(laws, (1, 3), 0, (0, 1)) == (0., 1., 0.)
    assert endpoint_distribution(laws, (1, 3), 2, ()) == (0., 0., 1.)


@pytest.mark.parametrize("weights", [(0, 0), (-1, 2), (float("nan"), 1)])
def test_reject_invalid_weights(weights):
    with pytest.raises(ValueError):
        endpoint_distribution((((0, 1),), ((1, 0),)), weights, 0, (0,))


def test_reject_invalid_states_or_operations():
    with pytest.raises(ValueError):
        endpoint_distribution((((0, 2),),), (1,), 0, (0,))
    with pytest.raises(ValueError):
        resampled_distribution((((0, 1),),), (1,), 0, (1,))


def test_large_finite_weights_do_not_overflow():
    laws = (((0, 1),), ((1, 0),))
    assert endpoint_distribution(laws, (1e308, 1e308), 0, (0,)) == (.5, .5)
    assert resampled_distribution(laws, (1e308, 1e308), 0, (0,)) == (.5, .5)
