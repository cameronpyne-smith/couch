import pandas as pd
import pytest

from projects.volatility_predictor.data import without_impossible_bars

GOOD = {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5}


def bars(*rows):
    return pd.DataFrame([{**GOOD, **row} for row in rows])


def test_good_bars_are_untouched():
    frame = bars({}, {"open": 20.0, "high": 22.0, "low": 19.0, "close": 21.0})
    assert without_impossible_bars(frame).equals(frame)


@pytest.mark.parametrize(
    "broken",
    [
        {"high": 8.0},
        {"high": 10.2},
        {"open": 11.5},
        {"low": 10.2},
        {"close": 8.5},
        {"low": 0.0},
        {"open": -1.0},
        {"close": 0.0},
    ],
)
def test_a_bar_that_cannot_have_happened_is_removed(broken):
    kept = without_impossible_bars(bars({}, broken))
    assert kept.to_dict("records") == [GOOD]


@pytest.mark.parametrize("column", ["open", "high", "low", "close"])
def test_a_bar_with_a_missing_price_is_removed(column):
    kept = without_impossible_bars(bars({}, {column: float("nan")}))
    assert kept.to_dict("records") == [GOOD]


def test_a_flat_day_stays():
    flat = {"open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0}
    assert without_impossible_bars(bars(flat)).to_dict("records") == [flat]


def test_the_other_columns_and_the_order_are_kept():
    frame = bars({"high": 8.0}, {}, {"close": 10.0})
    frame["date"] = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    frame["volume"] = [100, 200, 300]
    kept = without_impossible_bars(frame)
    assert kept["volume"].tolist() == [200, 300]
    assert kept.index.tolist() == [0, 1]
    assert list(kept.columns) == list(frame.columns)


def test_the_input_is_not_changed():
    frame = bars({}, {"high": 8.0})
    without_impossible_bars(frame)
    assert len(frame) == 2
