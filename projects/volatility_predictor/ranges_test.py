import numpy as np
import pytest

from projects.volatility_predictor.ranges import range_volatility


def test_a_day_with_no_range_has_no_volatility():
    assert range_volatility(np.array([5.0]), np.array([5.0])).tolist() == [0.0]


def test_the_price_level_does_not_matter():
    cheap = range_volatility(np.array([102.0]), np.array([100.0]))
    dear = range_volatility(np.array([1020.0]), np.array([1000.0]))
    assert np.allclose(cheap, dear)


def test_a_high_of_twice_the_low_gives_the_known_value():
    assert np.allclose(range_volatility(np.array([2.0]), np.array([1.0])), np.sqrt(np.log(2)) / 2)


def test_a_wider_range_gives_a_larger_volatility():
    made = range_volatility(np.array([101.0, 105.0, 120.0]), np.array([100.0, 100.0, 100.0]))
    assert made[0] < made[1] < made[2]


def test_each_day_is_measured_on_its_own():
    made = range_volatility(np.array([2.0, 7.0, 40.0]), np.array([1.0, 7.0, 10.0]))
    assert made.shape == (3,)
    assert made[1] == 0.0
    assert np.allclose(made[2], 2 * made[0])


def test_a_high_below_the_low_is_refused():
    with pytest.raises(AssertionError):
        range_volatility(np.array([10.0, 9.0]), np.array([9.0, 10.0]))


def test_a_price_of_zero_or_less_is_refused():
    with pytest.raises(AssertionError):
        range_volatility(np.array([10.0, 5.0]), np.array([9.0, 0.0]))
    with pytest.raises(AssertionError):
        range_volatility(np.array([10.0, -1.0]), np.array([9.0, -2.0]))
