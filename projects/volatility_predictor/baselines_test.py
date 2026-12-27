import numpy as np
import pandas as pd

from projects.volatility_predictor.baselines import fixed_guess, same_as_today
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
