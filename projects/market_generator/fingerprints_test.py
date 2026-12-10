import warnings

import numpy as np

import pytest

from projects.market_generator.fingerprints import (
    correlation,
    direction_memory,
    leverage_effect,
    measure,
    measure_shares,
    tail_share,
    unchanged_share,
    volatility_clustering,
)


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


def noise():
    return np.random.default_rng(0).normal(size=100_000)


def calm_and_stormy_spells():
    sizes = np.repeat(np.tile([0.01, 0.05], 500), 100)
    return noise() * sizes


def bigger_day_after(direction):
    signs = np.random.default_rng(0).choice([-1.0, 1.0], size=100_000)
    sizes = np.ones(100_000)
    sizes[1:][signs[:-1] == direction] = 3.0
    return signs * sizes


def test_correlation_of_a_series_with_itself_is_one():
    assert correlation(noise(), noise()) == pytest.approx(1.0)


def test_correlation_with_a_flat_series_is_undefined():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(correlation(np.zeros(100), np.arange(100.0)))


def test_noise_has_no_direction_memory():
    assert abs(direction_memory(noise())) < 0.02


def test_alternating_days_have_full_negative_direction_memory():
    assert direction_memory(np.tile([0.01, -0.01], 500)) == pytest.approx(-1.0)


def test_alternating_days_repeat_at_lag_two():
    assert direction_memory(np.tile([0.01, -0.01], 500), lag=2) == pytest.approx(1.0)


def test_noise_has_no_volatility_clustering():
    assert abs(volatility_clustering(noise())) < 0.02


def test_calm_and_stormy_spells_show_volatility_clustering():
    assert volatility_clustering(calm_and_stormy_spells()) > 0.2


def test_calm_and_stormy_spells_still_have_no_direction_memory():
    assert abs(direction_memory(calm_and_stormy_spells())) < 0.02


def test_noise_has_no_leverage_effect():
    assert abs(leverage_effect(noise())) < 0.02


def test_bigger_days_after_falls_give_a_negative_leverage_effect():
    assert leverage_effect(bigger_day_after(-1.0)) < -0.5


def test_bigger_days_after_rises_give_a_positive_leverage_effect():
    assert leverage_effect(bigger_day_after(1.0)) > 0.5


def test_share_that_never_moves_has_undefined_correlations():
    flat = np.zeros(100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(direction_memory(flat))
        assert np.isnan(volatility_clustering(flat))
        assert np.isnan(leverage_effect(flat))


def test_one_day_is_too_short_for_a_correlation():
    assert np.isnan(direction_memory(np.array([0.01])))


def test_unchanged_share_counts_days_with_no_move():
    assert unchanged_share(np.array([0.0, 0.1, 0.0, -0.1])) == 0.5


def test_noise_has_no_unchanged_days():
    assert unchanged_share(noise()) == 0.0


def test_measure_gives_every_fingerprint_for_one_share():
    assert measure(calm_days_with(1.0)) == {
        "tail_share": 1 / 1000,
        "volatility_clustering": volatility_clustering(calm_days_with(1.0)),
        "direction_memory": direction_memory(calm_days_with(1.0)),
        "leverage_effect": leverage_effect(calm_days_with(1.0)),
        "unchanged_share": 0.0,
    }


def test_measure_shares_gives_one_row_per_share():
    table = measure_shares({"calm": calm_days_with(1.0), "noise": noise()})
    assert list(table.index) == ["calm", "noise"]
    assert table.loc["calm", "tail_share"] == 1 / 1000
    assert table.loc["noise", "unchanged_share"] == 0.0


def test_median_across_shares_leaves_out_undefined_values():
    table = measure_shares(
        {"flat": np.zeros(100), "alternating": np.tile([0.01, -0.01], 500)}
    )
    assert table["direction_memory"].median() == pytest.approx(-1.0)
