import numpy as np
import pandas as pd

from projects.volatility_predictor.ranges import range_volatility
from projects.volatility_predictor.targets import with_target, with_targets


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


def named(market, name, highs, lows):
    return share(highs, lows).assign(market=market, name=name)


QUIET = named("us", "QUIET", [10.1, 10.2, 10.1], [10.0, 10.0, 10.0])
WILD = named("us", "WILD", [20.0, 30.0, 25.0], [10.0, 10.0, 10.0])
STACKED = pd.concat([QUIET, WILD], ignore_index=True)


def rows_of(frame, name):
    return frame[frame["name"] == name].reset_index(drop=True)


def test_each_share_gets_the_same_rows_as_with_target_on_that_share_alone():
    result = with_targets(STACKED)
    for alone in (QUIET, WILD):
        name = alone["name"].iloc[0]
        expected = with_target(alone).reset_index(drop=True)
        pd.testing.assert_frame_equal(rows_of(result, name)[expected.columns], expected)


def test_a_shares_last_target_is_its_own_day_and_not_the_next_shares_first():
    result = rows_of(with_targets(STACKED), "QUIET")
    own = range_volatility(np.array([10.1]), np.array([10.0]))[0]
    assert result["target"].iloc[-1] == own


def test_one_day_is_dropped_for_each_share():
    result = with_targets(STACKED)
    assert len(result) == 4
    assert result.groupby("name").size().tolist() == [2, 2]


def test_the_same_name_in_two_markets_is_two_shares():
    other = WILD.assign(market="uk", name="QUIET")
    result = with_targets(pd.concat([QUIET, other], ignore_index=True))
    us = result[result["market"] == "us"].reset_index(drop=True)
    assert np.allclose(us["target"], with_target(QUIET)["target"])


def test_the_floor_applies_across_the_stacked_frame():
    flat = named("us", "FLAT", [5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    result = with_targets(pd.concat([QUIET, flat], ignore_index=True), floor=0.002)
    assert rows_of(result, "FLAT")["target"].tolist() == [0.002, 0.002]


def test_the_stacked_frame_given_is_not_changed():
    before = STACKED.copy()
    with_targets(STACKED)
    pd.testing.assert_frame_equal(STACKED, before)
