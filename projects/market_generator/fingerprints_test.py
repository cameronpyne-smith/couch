import warnings

import numpy as np

from projects.market_generator.fingerprints import tail_share


def calm_days_with(extreme):
    calm = np.tile([0.01, -0.01], 500)[:999]
    return np.append(calm, extreme)


def test_bell_curve_noise_has_almost_no_extreme_days():
    noise = np.random.default_rng(0).normal(size=100_000)
    assert tail_share(noise) < 0.0002


def test_one_extreme_rise_in_a_thousand_days_is_one_thousandth():
    assert tail_share(calm_days_with(1.0)) == 1 / 1000


def test_an_extreme_fall_counts_the_same_as_a_rise():
    assert tail_share(calm_days_with(-1.0)) == 1 / 1000


def test_lower_threshold_counts_more_days():
    noise = np.random.default_rng(0).normal(size=100_000)
    assert tail_share(noise, threshold=2.0) > tail_share(noise, threshold=4.0)


def test_share_that_never_moves_has_no_extreme_days():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert tail_share(np.zeros(100)) == 0.0
