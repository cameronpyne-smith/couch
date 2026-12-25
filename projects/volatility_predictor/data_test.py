import pandas as pd
import pytest

from projects.volatility_predictor.data import (
    flat_share,
    is_too_flat,
    read_share,
    without_impossible_bars,
)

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


FLAT = {"open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0}


def days(flat, moving):
    return bars(*([FLAT] * flat + [{}] * moving))


def test_a_share_with_no_flat_days_has_a_flat_share_of_zero():
    assert flat_share(days(0, 4)) == 0.0


def test_a_share_that_never_moves_has_a_flat_share_of_one():
    assert flat_share(days(4, 0)) == 1.0


def test_the_flat_share_is_the_fraction_of_days():
    assert flat_share(days(1, 3)) == 0.25


def test_a_share_with_no_days_is_refused():
    with pytest.raises(AssertionError):
        flat_share(days(0, 0))


def test_a_share_exactly_at_the_limit_is_kept():
    assert not is_too_flat(days(1, 19))


def test_a_share_above_the_limit_is_dropped():
    assert is_too_flat(days(2, 18))


def test_the_limit_can_be_changed():
    assert is_too_flat(days(2, 18), maximum_flat=0.05)
    assert not is_too_flat(days(2, 18), maximum_flat=0.5)


def raw_file(folder):
    frame = bars({"close": 10.3}, {"close": 10.2}, {"close": 10.1})
    frame["date"] = pd.to_datetime(["2020-01-06", "2020-01-03", "2020-01-02"])
    frame["volume"] = [300, 200, 100]
    frame["symbol"] = "ABC"
    frame["dividend"] = 0.0
    path = folder / "ABC.parquet"
    frame[["symbol", "volume", "close", "date", "dividend", "low", "high", "open"]].to_parquet(path)
    return path


def test_reading_a_share_gives_only_the_six_columns_in_order(tmp_path):
    frame = read_share(raw_file(tmp_path))
    assert list(frame.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_reading_a_share_gives_the_oldest_day_first(tmp_path):
    frame = read_share(raw_file(tmp_path))
    assert frame["volume"].tolist() == [100, 200, 300]
    assert frame["close"].tolist() == [10.1, 10.2, 10.3]


def test_reading_a_share_numbers_the_rows_from_zero(tmp_path):
    assert read_share(raw_file(tmp_path)).index.tolist() == [0, 1, 2]
