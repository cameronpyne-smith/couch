import numpy as np
import pandas as pd

from projects.volatility_predictor.baselines import fixed_guess, har_features, recent_average, same_as_today
from projects.volatility_predictor.scores import log_error
from projects.volatility_predictor.targets import with_targets


def stacked(highs, lows):
    dates = pd.bdate_range("2020-01-06", periods=len(highs))
    frame = pd.DataFrame({"date": dates, "high": highs, "low": lows})
    return frame.assign(market="us", name="ONE")


CHANGING = with_targets(stacked([11.0, 12.0, 15.0, 11.0], [10.0, 10.0, 10.0, 10.0]))
STEADY = with_targets(stacked([11.0, 22.0, 33.0, 44.0], [10.0, 20.0, 30.0, 40.0]))


def test_the_fixed_guess_is_one_prediction_for_each_row_all_the_same():
    result = fixed_guess(CHANGING, 0.02)
    assert result.tolist() == [0.02, 0.02, 0.02]


def test_same_as_today_is_todays_volatility():
    assert same_as_today(CHANGING).tolist() == CHANGING["volatility"].tolist()


def test_same_as_today_differs_from_the_target_when_volatility_changes():
    assert log_error(same_as_today(CHANGING), CHANGING["target"].to_numpy()) > 0


def test_same_as_today_scores_zero_when_volatility_never_changes():
    assert np.isclose(log_error(same_as_today(STEADY), STEADY["target"].to_numpy()), 0.0)


def test_the_fixed_guess_scores_zero_only_at_the_true_value():
    actual = STEADY["target"].to_numpy()
    assert np.isclose(log_error(fixed_guess(STEADY, actual[0]), actual), 0.0)
    assert log_error(fixed_guess(STEADY, actual[0] * 2), actual) > 0.5


TWO_SHARES = pd.DataFrame(
    {"market": "us", "name": ["A", "A", "A", "B", "B"], "volatility": [0.01, 0.04, 0.04, 0.2, 0.2]}
)


def test_a_one_day_average_is_same_as_today():
    assert np.allclose(recent_average(CHANGING, 1), same_as_today(CHANGING))


def test_the_average_of_a_constant_share_is_that_constant():
    assert np.allclose(recent_average(STEADY, 2), STEADY["volatility"])


def test_the_average_is_taken_in_logs():
    assert np.isclose(recent_average(TWO_SHARES, 2)[1], 0.02)


def test_the_window_holds_only_the_last_days():
    assert np.isclose(recent_average(TWO_SHARES, 2)[2], 0.04)


def test_a_shares_first_day_uses_only_itself_and_not_the_share_above():
    assert np.isclose(recent_average(TWO_SHARES, 2)[3], 0.2)


def test_a_shares_early_days_use_the_days_there_are():
    assert np.allclose(recent_average(TWO_SHARES, 22)[:2], [0.01, 0.02])


def test_the_same_name_in_two_markets_is_averaged_separately():
    frame = TWO_SHARES.assign(market=["us", "us", "us", "uk", "uk"], name="A")
    assert np.isclose(recent_average(frame, 2)[3], 0.2)


def test_the_features_are_four_numbers_for_each_row():
    assert har_features(CHANGING).shape == (len(CHANGING), 4)


def test_the_first_feature_is_always_one():
    assert har_features(CHANGING)[:, 0].tolist() == [1.0, 1.0, 1.0]


def test_the_second_feature_is_the_log_of_todays_volatility():
    assert np.allclose(har_features(CHANGING)[:, 1], np.log(CHANGING["volatility"]))


def test_on_a_constant_share_all_three_logs_are_the_log_of_that_constant():
    result = har_features(STEADY)
    expected = np.log(STEADY["volatility"].to_numpy())
    for column in (1, 2, 3):
        assert np.allclose(result[:, column], expected)


def test_the_week_and_the_month_differ_once_a_share_has_more_than_a_week():
    long = pd.DataFrame({"market": "us", "name": "A", "volatility": [0.01] * 5 + [0.04] * 5})
    result = har_features(long)
    assert np.isclose(result[-1, 2], np.log(0.04))
    assert np.isclose(result[-1, 3], np.log(0.02))
