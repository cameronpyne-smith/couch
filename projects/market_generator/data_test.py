import json
import math

import numpy as np
import pandas as pd
import pytest
from projects.market_generator.data import before_first_close_under, clean_shares, combine, write_snapshot, has_bad_price, idle_share, is_unseen_share, log_returns, read_share, rejection, split_by_date, split_shares, to_returns, with_corrections, without_flagged, without_missing_closes

def test_log_returns_doubling_then_halving():
    assert np.allclose(log_returns(np.array([10, 20, 10])), [math.log(2), -math.log(2)])

def test_log_returns_add_up():
    closes = np.array([10, 11, 12])
    output = log_returns(closes)
    assert math.isclose(output.sum(), math.log(closes[-1] / closes[0]))

def test_log_returns_flat_price():
    assert np.allclose(log_returns(np.array([10, 10, 10])), [0, 0])

def test_log_returns_raises_on_bad_input():
    with pytest.raises(AssertionError):
        log_returns(np.array([-1, 10, 10]))

def write_share(path):
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-04", "2024-01-02", "2024-01-03"]),
        "open": [29.0, 9.0, 19.0],
        "close": [30.0, 10.0, 20.0],
        "volume": [300, 100, 200],
    })
    frame.to_parquet(path)

def test_read_share_returns_only_date_close_and_volume(tmp_path):
    write_share(tmp_path / "share.parquet")
    assert list(read_share(tmp_path / "share.parquet").columns) == ["date", "close", "volume"]

def test_read_share_rows_are_in_date_order(tmp_path):
    write_share(tmp_path / "share.parquet")
    result = read_share(tmp_path / "share.parquet")
    assert result["close"].tolist() == [10.0, 20.0, 30.0]
    assert result["volume"].tolist() == [100, 200, 300]
    assert result.index.tolist() == [0, 1, 2]

def share(closes, volumes):
    dates = pd.date_range("2024-01-02", periods=len(closes), freq="B")
    return pd.DataFrame({"date": dates, "close": closes, "volume": volumes})

def test_a_negative_close_is_a_bad_price():
    assert has_bad_price(share([10.0, -1.0, 10.0], [100, 100, 100]))
    assert not has_bad_price(share([10.0, 11.0, 10.0], [100, 100, 100]))

def test_idle_share_is_the_fraction_of_days_with_no_volume():
    assert idle_share(share([10.0, 10.0, 11.0, 12.0], [100, 0, 100, 100])) == 0.25

def test_a_share_with_a_bad_price_is_rejected():
    assert rejection(share([10.0, 0.0, 10.0], [100, 100, 100]), minimum_days=3) == "bad_price"

def test_a_share_with_too_little_history_is_rejected():
    assert rejection(share([10.0, 11.0, 12.0], [100, 100, 100]), minimum_days=4) == "short"

def test_a_share_idle_on_more_than_half_its_days_is_rejected():
    assert rejection(share([10.0, 10.0, 10.0, 11.0], [0, 0, 0, 100]), minimum_days=4) == "idle"

def test_a_share_idle_on_exactly_half_its_days_is_kept():
    assert rejection(share([10.0, 10.0, 11.0, 12.0], [0, 0, 100, 100]), minimum_days=4) is None

def test_a_clean_share_is_kept():
    assert rejection(share([10.0, 11.0, 12.0, 13.0], [100, 100, 100, 100]), minimum_days=4) is None

def test_a_flagged_date_is_removed_and_its_neighbours_stay():
    frame = share([10.0, 50.0, 10.0], [100, 100, 100])
    result = without_flagged(frame, pd.to_datetime(["2024-01-03"]))
    assert result["close"].tolist() == [10.0, 10.0]
    assert result["date"].tolist() == pd.to_datetime(["2024-01-02", "2024-01-04"]).tolist()

def test_no_flagged_dates_changes_nothing():
    frame = share([10.0, 11.0, 12.0], [100, 100, 100])
    assert without_flagged(frame, []).equals(frame)

def test_a_flagged_date_the_share_does_not_have_changes_nothing():
    frame = share([10.0, 11.0, 12.0], [100, 100, 100])
    assert without_flagged(frame, pd.to_datetime(["2030-01-01"])).equals(frame)

def test_rows_are_renumbered_after_a_removal():
    frame = share([10.0, 50.0, 10.0], [100, 100, 100])
    assert without_flagged(frame, pd.to_datetime(["2024-01-03"])).index.tolist() == [0, 1]

def write_market(root, market, shares):
    folder = root / f"market={market}"
    folder.mkdir()
    for name, frame in shares.items():
        frame.to_parquet(folder / f"{name}.parquet")

def flags(rows):
    frame = pd.DataFrame(rows, columns=["market", "name", "date"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame

def test_a_clean_share_is_kept_and_a_short_one_is_counted(tmp_path):
    write_market(tmp_path, "us", {"GOOD": share([10.0, 11.0, 12.0], [100, 100, 100]), "SHORT": share([10.0, 11.0], [100, 100])})
    write_market(tmp_path, "us_dead", {})
    kept, counts = clean_shares(tmp_path, flags([]), minimum_days=3)
    assert list(kept) == [("us", "GOOD")]
    assert counts == {"kept": 1, "short": 1}

def test_a_flagged_bar_is_removed_from_a_kept_share(tmp_path):
    write_market(tmp_path, "us", {"SPIKE": share([10.0, 50.0, 10.0, 11.0], [100, 100, 100, 100])})
    write_market(tmp_path, "us_dead", {})
    kept, _ = clean_shares(tmp_path, flags([("us", "SPIKE", "2024-01-03")]), minimum_days=3)
    assert kept[("us", "SPIKE")]["close"].tolist() == [10.0, 10.0, 11.0]

def test_the_same_name_in_both_markets_is_two_shares(tmp_path):
    write_market(tmp_path, "us", {"SAME": share([10.0, 11.0, 12.0], [100, 100, 100])})
    write_market(tmp_path, "us_dead", {"SAME": share([20.0, 21.0, 22.0], [100, 100, 100])})
    kept, counts = clean_shares(tmp_path, flags([]), minimum_days=3)
    assert list(kept) == [("us", "SAME"), ("us_dead", "SAME")]
    assert counts == {"kept": 2}

def test_a_flag_applies_only_to_its_own_market(tmp_path):
    write_market(tmp_path, "us", {"SAME": share([10.0, 11.0, 12.0], [100, 100, 100])})
    write_market(tmp_path, "us_dead", {"SAME": share([20.0, 21.0, 22.0], [100, 100, 100])})
    kept, _ = clean_shares(tmp_path, flags([("us_dead", "SAME", "2024-01-03")]), minimum_days=2)
    assert kept[("us", "SAME")]["close"].tolist() == [10.0, 11.0, 12.0]
    assert kept[("us_dead", "SAME")]["close"].tolist() == [20.0, 22.0]

def test_a_day_with_no_close_is_removed_and_rows_are_renumbered():
    result = without_missing_closes(share([10.0, None, 11.0], [100, 100, 100]))
    assert result["close"].tolist() == [10.0, 11.0]
    assert result.index.tolist() == [0, 1]

def test_a_kept_share_has_no_missing_close(tmp_path):
    write_market(tmp_path, "us", {"GAP": share([10.0, None, 11.0, 12.0], [100, 100, 100, 100])})
    write_market(tmp_path, "us_dead", {})
    kept, _ = clean_shares(tmp_path, flags([]), minimum_days=3)
    assert kept[("us", "GAP")]["close"].tolist() == [10.0, 11.0, 12.0]

def test_a_share_gets_the_same_answer_every_time():
    assert is_unseen_share("us", "ABC") == is_unseen_share("us", "ABC")

def test_about_one_share_in_ten_is_unseen():
    unseen = sum(is_unseen_share("us", f"NAME{i}") for i in range(1000))
    assert 50 < unseen < 150

def test_a_row_on_the_cutoff_goes_to_the_later_part():
    before, after = split_by_date(share([10.0, 11.0, 12.0], [100, 100, 100]), pd.Timestamp("2024-01-03"))
    assert before["close"].tolist() == [10.0]
    assert after["close"].tolist() == [11.0, 12.0]
    assert after.index.tolist() == [0, 1]

def many_shares():
    return {("us", f"NAME{i}"): share([10.0, 11.0, 12.0, 13.0], [100, 100, 100, 100]) for i in range(200)}

def test_no_share_is_in_both_training_and_unseen_shares():
    train, unseen_shares, _ = split_shares(many_shares(), pd.Timestamp("2024-01-04"))
    assert len(train) > 0 and len(unseen_shares) > 0
    assert not set(train) & set(unseen_shares)
    assert len(train) + len(unseen_shares) == 200

def test_the_cutoff_separates_the_unseen_period_from_the_rest():
    cutoff = pd.Timestamp("2024-01-04")
    train, unseen_shares, unseen_period = split_shares(many_shares(), cutoff)
    assert all((frame["date"] < cutoff).all() for frame in [*train.values(), *unseen_shares.values()])
    assert all((frame["date"] >= cutoff).all() and len(frame) == 2 for frame in unseen_period.values())
    assert len(unseen_period) == 200

def test_history_ends_before_the_first_close_under_the_minimum_price():
    frame = share([1.0, 0.5, 0.04, 0.5, 0.03], [100, 100, 100, 100, 100])
    assert before_first_close_under(frame, 0.05)["close"].tolist() == [1.0, 0.5]

def test_a_share_that_stays_above_the_minimum_price_is_unchanged():
    frame = share([1.0, 0.5, 0.05], [100, 100, 100])
    assert before_first_close_under(frame, 0.05).equals(frame)

def test_a_share_cut_short_by_the_minimum_price_is_counted_as_short(tmp_path):
    write_market(tmp_path, "us", {"FADED": share([1.0, 0.5, 0.04, 0.03], [100, 100, 100, 100])})
    write_market(tmp_path, "us_dead", {})
    kept, counts = clean_shares(tmp_path, flags([]), minimum_days=3)
    assert kept == {}
    assert counts == {"short": 1}


def test_to_returns_gives_one_return_per_day_after_the_first():
    returns = to_returns(share([10, 20, 10], [1, 1, 1]))
    assert list(returns.columns) == ["date", "log_return"]
    assert np.allclose(returns["log_return"], [math.log(2), -math.log(2)])

def test_to_returns_dates_each_return_by_its_later_day():
    frame = share([10, 20, 10], [1, 1, 1])
    assert list(to_returns(frame)["date"]) == list(frame["date"][1:])

def test_to_returns_ignores_the_row_labels_of_the_frame():
    frame = share([10, 20, 10], [1, 1, 1])
    frame.index = [7, 8, 9]
    assert np.allclose(to_returns(frame)["log_return"], [math.log(2), -math.log(2)])

def test_with_corrections_replaces_only_the_named_date():
    returns = to_returns(share([10, 20, 10, 10], [1, 1, 1, 1]))
    corrections = pd.Series([0.5], index=[returns["date"][1]])
    assert np.allclose(with_corrections(returns, corrections)["log_return"], [math.log(2), 0.5, 0])

def test_with_corrections_keeps_the_dates():
    returns = to_returns(share([10, 20, 10], [1, 1, 1]))
    corrections = pd.Series([0.5], index=[returns["date"][1]])
    assert list(with_corrections(returns, corrections)["date"]) == list(returns["date"])

def test_with_no_corrections_nothing_changes():
    returns = to_returns(share([10, 20, 10], [1, 1, 1]))
    assert with_corrections(returns, pd.Series(dtype=float)).equals(returns)

def test_with_corrections_ignores_dates_the_share_does_not_have():
    returns = to_returns(share([10, 20, 10], [1, 1, 1]))
    corrections = pd.Series([0.5], index=[pd.Timestamp("1999-01-01")])
    assert with_corrections(returns, corrections).equals(returns)

def test_with_corrections_leaves_the_table_it_was_given_unchanged():
    returns = to_returns(share([10, 20, 10], [1, 1, 1]))
    before = returns.copy()
    with_corrections(returns, pd.Series([0.5], index=[returns["date"][1]]))
    assert returns.equals(before)

def test_split_by_date_keeps_the_return_of_the_first_day_after_the_cutoff():
    returns = to_returns(share([10, 20, 10, 10], [1, 1, 1, 1]))
    before, after = split_by_date(returns, returns["date"][1])
    assert len(before) == 1
    assert np.allclose(after["log_return"], [-math.log(2), 0])


def two_shares_of_returns():
    return {
        ("us", "AAA"): to_returns(share([10, 20, 10], [1, 1, 1])),
        ("us_dead", "BBB"): to_returns(share([5, 5, 5, 10], [1, 1, 1, 1])),
    }

def test_combine_stacks_every_share_into_one_table():
    table = combine(two_shares_of_returns())
    assert len(table) == 5
    assert list(table["market"]) == ["us", "us", "us_dead", "us_dead", "us_dead"]
    assert list(table["name"]) == ["AAA", "AAA", "BBB", "BBB", "BBB"]
    assert np.allclose(table["log_return"], [math.log(2), -math.log(2), 0, 0, math.log(2)])

def test_combine_orders_the_columns():
    assert list(combine(two_shares_of_returns()).columns) == ["market", "name", "date", "log_return"]

def test_combine_of_no_shares_is_an_empty_table_with_the_same_columns():
    table = combine({})
    assert len(table) == 0
    assert list(table.columns) == ["market", "name", "date", "log_return"]

def test_combine_copes_with_a_share_that_has_no_days():
    shares = two_shares_of_returns()
    shares[("us", "CCC")] = shares[("us", "AAA")].iloc[:0]
    assert len(combine(shares)) == 5

def test_write_snapshot_files_read_back_as_written(tmp_path):
    shares = two_shares_of_returns()
    first = {("us", "AAA"): shares[("us", "AAA")]}
    second = {("us_dead", "BBB"): shares[("us_dead", "BBB")]}
    write_snapshot(tmp_path / "snapshot", first, second, shares, {})
    assert pd.read_parquet(tmp_path / "snapshot/train.parquet").equals(combine(first))
    assert pd.read_parquet(tmp_path / "snapshot/unseen_shares.parquet").equals(combine(second))
    assert pd.read_parquet(tmp_path / "snapshot/unseen_period.parquet").equals(combine(shares))

def test_write_snapshot_manifest_reads_back_as_written(tmp_path):
    details = {"minimum_days": 1260, "counts": {"kept": 2}}
    write_snapshot(tmp_path, two_shares_of_returns(), {}, {}, details)
    assert json.loads((tmp_path / "manifest.json").read_text()) == details
