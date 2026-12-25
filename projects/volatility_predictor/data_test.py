import pandas as pd
import pytest

from projects.market_generator.data import is_unseen_share
from projects.volatility_predictor.data import (
    clean_shares,
    contradicted_dates,
    flat_share,
    is_too_flat,
    read_second_source,
    read_share,
    rejection,
    without_impossible_bars,
    write_snapshot,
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


def test_a_close_above_the_high_by_rounding_alone_stays():
    rounded = {"open": 0.25, "high": 0.3, "low": 0.2, "close": 0.1 + 0.2}
    assert rounded["close"] > rounded["high"]
    assert len(without_impossible_bars(bars(rounded))) == 1
    flipped = {"open": 0.35, "high": 0.4, "low": 0.1 + 0.2, "close": 0.3}
    assert flipped["close"] < flipped["low"]
    assert len(without_impossible_bars(bars(flipped))) == 1


def test_a_close_above_the_high_by_a_real_amount_is_removed():
    assert len(without_impossible_bars(bars({"close": 11.0 * 1.0001}))) == 0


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


DAY = pd.Timestamp("2020-01-02")


def one_day(high, low, date=DAY):
    return pd.DataFrame({"date": [date], "high": [high], "low": [low]})


def test_a_huge_range_the_second_source_does_not_show_is_contradicted():
    assert contradicted_dates(one_day(20.0, 10.0), one_day(10.5, 10.0)) == [DAY]


def test_a_huge_range_the_second_source_confirms_is_kept():
    assert contradicted_dates(one_day(20.0, 10.0), one_day(19.0, 10.0)) == []


def test_a_range_of_exactly_half_ours_confirms_it():
    assert contradicted_dates(one_day(16.0, 1.0), one_day(4.0, 1.0)) == []


def test_a_huge_range_with_no_second_source_bar_is_kept():
    other_day = one_day(10.5, 10.0, pd.Timestamp("2020-01-03"))
    assert contradicted_dates(one_day(20.0, 10.0), other_day) == []


def test_an_ordinary_range_is_never_contradicted():
    assert contradicted_dates(one_day(10.4, 10.0), one_day(10.01, 10.0)) == []


def test_a_flat_second_source_bar_contradicts_a_huge_range():
    assert contradicted_dates(one_day(20.0, 10.0), one_day(10.0, 10.0)) == [DAY]


def test_a_second_source_bar_with_a_missing_price_contradicts_nothing():
    assert contradicted_dates(one_day(20.0, 10.0), one_day(float("nan"), 10.0)) == []


def test_only_the_contradicted_days_are_listed():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    ours = pd.DataFrame({"date": dates, "high": [20.0, 20.0, 10.2], "low": [10.0, 10.0, 10.0]})
    theirs = pd.DataFrame({"date": dates, "high": [10.2, 19.5, 10.2], "low": [10.0, 10.0, 10.0]})
    assert contradicted_dates(ours, theirs) == [dates[0]]


def test_a_share_with_too_few_days_is_short():
    assert rejection(days(0, 5), minimum_days=6) == "short"


def test_a_share_with_too_many_flat_days_is_flat():
    assert rejection(days(2, 18), minimum_days=6) == "flat"


def test_a_long_enough_share_that_moves_is_kept():
    assert rejection(days(1, 19), minimum_days=6) is None


def dated(frame, start="2023-12-18"):
    return frame.assign(
        date=pd.bdate_range(start, periods=len(frame)),
        volume=100,
        symbol="ABC",
    )


def write_raw(root, market, name, frame):
    folder = root / f"market={market}"
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / f"{name}.parquet")


NO_FLAGS = pd.DataFrame({"market": [], "name": [], "date": []})


def test_clean_shares_keeps_good_shares_and_counts_the_rest(tmp_path):
    write_raw(tmp_path, "us", "GOOD", dated(days(0, 20)))
    write_raw(tmp_path, "us", "SHORT", dated(days(0, 3)))
    write_raw(tmp_path, "us_dead", "FLAT", dated(days(10, 10)))
    kept, counts = clean_shares(tmp_path, NO_FLAGS, minimum_days=6)
    assert list(kept) == [("us", "GOOD")]
    assert (counts["kept"], counts["short"], counts["flat"]) == (1, 1, 1)


def test_clean_shares_removes_impossible_bars_before_counting_days(tmp_path):
    frame = dated(bars(*([{}] * 6), {"high": 8.0}))
    write_raw(tmp_path, "us", "A", frame)
    kept, counts = clean_shares(tmp_path, NO_FLAGS, minimum_days=6)
    assert len(kept[("us", "A")]) == 6
    assert counts["impossible_bars"] == 1
    kept, counts = clean_shares(tmp_path, NO_FLAGS, minimum_days=7)
    assert counts["short"] == 1


def test_clean_shares_removes_flagged_bars_of_that_share_only(tmp_path):
    frame = dated(days(0, 8))
    write_raw(tmp_path, "us", "A", frame)
    write_raw(tmp_path, "us", "B", frame)
    flagged = pd.DataFrame({"market": ["us"], "name": ["A"], "date": [frame["date"][2]]})
    kept, counts = clean_shares(tmp_path, flagged, minimum_days=6)
    assert len(kept[("us", "A")]) == 7
    assert len(kept[("us", "B")]) == 8
    assert counts["flagged_bars"] == 1


def second_source_file(folder, symbol, dates, highs, lows):
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"date": dates, "adjHigh": highs, "adjLow": lows, "close": 1.0})
    frame.to_parquet(folder / f"{symbol}.parquet")


def test_reading_the_second_source_names_the_columns_as_ours(tmp_path):
    second_source_file(tmp_path, "ABC", [DAY], [11.0], [9.0])
    frame = read_second_source(tmp_path / "ABC.parquet")
    assert list(frame.columns) == ["date", "high", "low"]


def test_clean_shares_removes_bars_the_second_source_contradicts(tmp_path):
    frame = dated(bars(*([{}] * 7), {"high": 25.0}, {"high": 25.0}))
    write_raw(tmp_path / "prices", "us", "A", frame)
    write_raw(tmp_path / "prices", "us_dead", "A", frame)
    dates = frame["date"].tolist()[-2:]
    second_source_file(tmp_path / "second", "ABC", dates, [11.0, 24.0], [9.0, 9.0])
    kept, counts = clean_shares(tmp_path / "prices", NO_FLAGS, tmp_path / "second", minimum_days=6)
    assert kept[("us", "A")]["date"].tolist() == frame["date"].tolist()[:7] + dates[1:]
    assert len(kept[("us_dead", "A")]) == 9
    assert (counts["checked_shares"], counts["contradicted_bars"]) == (1, 1)


def test_the_snapshot_splits_by_share_and_by_date(tmp_path):
    names = [f"S{number}" for number in range(40)]
    kept = {("us", name): dated(days(0, 12)).drop(columns="symbol") for name in names}
    manifest = write_snapshot(tmp_path, kept, pd.Timestamp("2024-01-01"), {"note": "test"})
    train = pd.read_parquet(tmp_path / "train.parquet")
    unseen_shares = pd.read_parquet(tmp_path / "unseen_shares.parquet")
    unseen_period = pd.read_parquet(tmp_path / "unseen_period.parquet")
    unseen = {name for name in names if is_unseen_share("us", name)}
    assert 0 < len(unseen) < len(names)
    assert set(unseen_shares["name"]) == unseen
    assert set(train["name"]) == set(names) - unseen
    assert set(unseen_period["name"]) == set(names)
    assert train["date"].max() < pd.Timestamp("2024-01-01") <= unseen_period["date"].min()
    assert len(train) + len(unseen_shares) + len(unseen_period) == 40 * 12
    assert list(train.columns) == ["market", "name", "date", "open", "high", "low", "close", "volume"]
    assert manifest["note"] == "test"
    assert manifest["train"] == {"shares": len(names) - len(unseen), "days": len(train)}


def test_a_share_with_no_days_after_the_cutoff_is_left_out_of_the_unseen_period(tmp_path):
    kept = {("us", "OLD"): dated(days(0, 5), start="2020-01-06").drop(columns="symbol")}
    manifest = write_snapshot(tmp_path, kept, pd.Timestamp("2024-01-01"), {})
    assert manifest["unseen_period"] == {"shares": 0, "days": 0}
