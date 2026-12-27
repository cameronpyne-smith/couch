import numpy as np
import pandas as pd

from projects.volatility_predictor.inputs import windows

FRAME = pd.DataFrame(
    {
        "market": "us",
        "name": ["A"] * 4 + ["B"] * 4,
        "volatility": [0.01, 0.02, 0.03, 0.04, 0.10, 0.20, 0.30, 0.40],
    }
)


def test_the_table_has_one_column_for_each_day_and_one_row_for_each_full_window():
    table, _ = windows(FRAME, days=3)
    assert table.shape == (4, 3)


def test_a_window_runs_from_the_oldest_day_on_the_left_to_today_on_the_right():
    table, _ = windows(FRAME, days=3)
    assert np.allclose(table[0], np.log([0.01, 0.02, 0.03]))
    assert np.allclose(table[1], np.log([0.02, 0.03, 0.04]))


def test_the_right_hand_column_is_the_log_of_todays_volatility():
    table, keep = windows(FRAME, days=3)
    assert np.allclose(table[:, -1], np.log(FRAME["volatility"].to_numpy()[keep]))


def test_a_shares_first_window_starts_at_its_own_first_day_and_not_in_the_share_above():
    table, _ = windows(FRAME, days=3)
    assert np.allclose(table[2], np.log([0.10, 0.20, 0.30]))


def test_the_mask_has_one_entry_for_each_row_and_drops_each_shares_first_days():
    _, keep = windows(FRAME, days=3)
    assert keep.tolist() == [False, False, True, True, False, False, True, True]


def test_a_share_shorter_than_the_window_gives_no_rows():
    table, keep = windows(FRAME, days=5)
    assert table.shape == (0, 5)
    assert not keep.any()


def test_a_window_of_one_day_keeps_every_row():
    table, keep = windows(FRAME, days=1)
    assert keep.all()
    assert np.allclose(table[:, 0], np.log(FRAME["volatility"]))


def test_the_same_name_in_two_markets_is_two_shares():
    frame = FRAME.assign(market=["us"] * 4 + ["uk"] * 4, name="A")
    _, keep = windows(frame, days=3)
    assert keep.tolist() == [False, False, True, True, False, False, True, True]


def test_no_window_holds_a_missing_value():
    table, _ = windows(FRAME, days=3)
    assert not np.isnan(table).any()
