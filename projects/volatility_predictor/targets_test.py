import numpy as np
import pandas as pd

from projects.volatility_predictor.ranges import range_volatility
from projects.volatility_predictor.targets import with_target


def share(highs, lows):
    dates = pd.bdate_range("2020-01-06", periods=len(highs))
    return pd.DataFrame({"date": dates, "high": highs, "low": lows})


THREE_DAYS = share([11.0, 12.0, 15.0], [10.0, 10.0, 10.0])


def test_the_target_on_a_day_is_the_next_days_volatility():
    measured = range_volatility(np.array([11.0, 12.0, 15.0]), np.array([10.0, 10.0, 10.0]))
    result = with_target(THREE_DAYS)
    assert np.allclose(result["volatility"], measured[:2])
    assert np.allclose(result["target"], measured[1:])


def test_the_last_day_is_dropped_because_it_has_no_next_day():
    result = with_target(THREE_DAYS)
    assert result["date"].tolist() == THREE_DAYS["date"].tolist()[:2]
    assert result["target"].notna().all()


def test_a_flat_day_is_raised_to_the_floor_as_today_and_as_a_target():
    result = with_target(share([11.0, 5.0, 11.0], [10.0, 5.0, 10.0]))
    assert result["target"].tolist()[0] == 0.001
    assert result["volatility"].tolist()[1] == 0.001


def test_a_normal_day_is_not_changed_by_the_floor():
    result = with_target(THREE_DAYS)
    assert result["volatility"].tolist()[0] == range_volatility(np.array([11.0]), np.array([10.0]))[0]


def test_the_floor_can_be_changed():
    result = with_target(share([11.0, 5.0, 11.0], [10.0, 5.0, 10.0]), floor=0.01)
    assert result["target"].tolist()[0] == 0.01


def test_the_other_columns_are_kept():
    result = with_target(THREE_DAYS)
    assert list(result.columns) == ["date", "high", "low", "volatility", "target"]
    assert result["high"].tolist() == [11.0, 12.0]


def test_the_input_is_not_changed():
    frame = THREE_DAYS.copy()
    with_target(frame)
    assert frame.equals(THREE_DAYS)
