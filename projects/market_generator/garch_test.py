import numpy as np
import pytest

from projects.market_generator.fingerprints import (
    direction_memory,
    tail_share,
    volatility_clustering,
)
from projects.market_generator.garch import fit_garch, simulate_garch


def simulate(alpha, beta, seed=0, omega=0.0001, days=100_000):
    return simulate_garch(days, omega, alpha, beta, np.random.default_rng(seed))


def test_without_alpha_and_beta_it_is_plain_noise():
    returns = simulate(alpha=0.0, beta=0.0)
    assert returns.std() == pytest.approx(0.01, rel=0.02)
    assert abs(volatility_clustering(returns)) < 0.02


def test_typical_settings_show_volatility_clustering():
    assert volatility_clustering(simulate(alpha=0.1, beta=0.85)) > 0.1


def test_direction_stays_unpredictable():
    assert abs(direction_memory(simulate(alpha=0.1, beta=0.85))) < 0.02


def test_long_run_variance_matches_the_formula():
    returns = simulate(alpha=0.1, beta=0.85)
    assert returns.var() == pytest.approx(0.0001 / (1 - 0.1 - 0.85), rel=0.1)


def test_clustering_gives_more_extreme_days_than_plain_noise():
    assert tail_share(simulate(alpha=0.1, beta=0.85)) > 5 * tail_share(
        simulate(alpha=0.0, beta=0.0)
    )


def test_same_seed_gives_the_same_series():
    assert np.array_equal(simulate(0.1, 0.85, seed=3), simulate(0.1, 0.85, seed=3))


def test_different_seeds_give_different_series():
    assert not np.array_equal(simulate(0.1, 0.85, seed=3), simulate(0.1, 0.85, seed=4))


def test_gives_one_return_per_day():
    assert len(simulate(alpha=0.1, beta=0.85, days=250)) == 250


@pytest.mark.parametrize("alpha, beta", [(0.2, 0.8), (0.5, 0.6)])
def test_alpha_plus_beta_of_one_or_more_is_refused(alpha, beta):
    with pytest.raises(AssertionError):
        simulate(alpha=alpha, beta=beta)


def test_fit_recovers_the_settings_a_series_was_made_with():
    omega, alpha, beta = fit_garch(simulate(alpha=0.1, beta=0.85, days=20_000))
    assert alpha == pytest.approx(0.1, abs=0.02)
    assert beta == pytest.approx(0.85, abs=0.03)
    assert omega == pytest.approx(0.0001, rel=0.2)


def test_fit_finds_no_alpha_in_plain_noise():
    omega, alpha, beta = fit_garch(simulate(alpha=0.0, beta=0.0, days=20_000))
    assert alpha < 0.02


def test_fit_keeps_the_size_of_plain_noise():
    omega, alpha, beta = fit_garch(simulate(alpha=0.0, beta=0.0, days=20_000))
    assert omega / (1 - alpha - beta) == pytest.approx(0.0001, rel=0.1)


def test_fit_leaves_the_returns_it_was_given_unchanged():
    returns = simulate(alpha=0.1, beta=0.85, days=5_000)
    before = returns.copy()
    fit_garch(returns)
    assert np.array_equal(returns, before)
