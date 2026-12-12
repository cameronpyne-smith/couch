import numpy as np
import pytest

from projects.market_generator.windows import scale, windows


def test_ten_returns_cut_to_length_four_give_seven_windows():
    assert windows(np.arange(10.0), 4).shape == (7, 4)


def test_first_and_last_windows_are_the_ends_of_the_series():
    cut = windows(np.arange(10.0), 4)
    assert list(cut[0]) == [0, 1, 2, 3]
    assert list(cut[-1]) == [6, 7, 8, 9]


def test_neighbouring_windows_overlap_by_all_but_one_day():
    cut = windows(np.random.default_rng(0).normal(size=50), 8)
    assert np.array_equal(cut[1][:-1], cut[0][1:])


def test_a_series_exactly_one_window_long_gives_one_window():
    assert windows(np.arange(4.0), 4).shape == (1, 4)


def test_too_few_returns_give_no_windows():
    assert windows(np.arange(3.0), 4).shape == (0, 4)


def test_scaled_returns_have_a_standard_deviation_of_one():
    scaled, spread = scale(np.random.default_rng(0).normal(0, 0.02, size=1000))
    assert scaled.std() == pytest.approx(1.0)


def test_multiplying_back_by_the_spread_undoes_the_scaling():
    returns = np.random.default_rng(0).normal(0, 0.02, size=1000)
    scaled, spread = scale(returns)
    assert np.allclose(scaled * spread, returns)


def test_scale_leaves_the_returns_it_was_given_unchanged():
    returns = np.random.default_rng(0).normal(0, 0.02, size=1000)
    before = returns.copy()
    scale(returns)
    assert np.array_equal(returns, before)


def test_a_series_that_never_moves_cannot_be_scaled():
    with pytest.raises(AssertionError):
        scale(np.zeros(10))
