import numpy as np
import pandas as pd
import torch

from projects.volatility_predictor.inputs import load_part, windows
from projects.volatility_predictor.ranges import range_volatility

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


def doubling_share(name, days=6):
    highs = [10 * 1.01 ** (2**day) for day in range(days)]
    return pd.DataFrame({"market": "us", "name": name, "high": highs, "low": 10.0})


def written(tmp_path, frame):
    path = tmp_path / "part.parquet"
    frame.to_parquet(path)
    return path


def test_a_part_loads_as_windows_and_one_target_for_each_window(tmp_path):
    table, targets = load_part(written(tmp_path, doubling_share("A")), days=3)
    assert table.shape == (3, 3)
    assert targets.shape == (3,)


def test_a_part_loads_as_32_bit_numbers(tmp_path):
    table, targets = load_part(written(tmp_path, doubling_share("A")), days=3)
    assert table.dtype == torch.float32
    assert targets.dtype == torch.float32


def test_a_rows_target_is_the_log_of_the_next_days_volatility(tmp_path):
    table, targets = load_part(written(tmp_path, doubling_share("A")), days=3)
    assert torch.allclose(targets - table[:, -1], torch.full((3,), float(np.log(2))), atol=1e-5)


def test_the_windows_hold_the_log_of_the_measured_volatility(tmp_path):
    frame = doubling_share("A")
    table, _ = load_part(written(tmp_path, frame), days=3)
    measured = np.log(range_volatility(frame["high"].to_numpy(), frame["low"].to_numpy()))
    assert np.allclose(table[0].numpy(), measured[:3], atol=1e-5)


def test_targets_stay_lined_up_with_their_windows_across_two_shares(tmp_path):
    second = doubling_share("B")
    second["high"] = [10 * 1.01 ** (3**day) for day in range(6)]
    frame = pd.concat([doubling_share("A"), second], ignore_index=True)
    table, targets = load_part(written(tmp_path, frame), days=3)
    steps = (targets - table[:, -1]).numpy()
    assert np.allclose(steps[:3], np.log(2), atol=1e-5)
    assert np.allclose(steps[3:], np.log(3), atol=1e-4)


def test_a_flat_day_enters_the_windows_at_the_floor(tmp_path):
    frame = doubling_share("A")
    frame.loc[2, "high"] = 10.0
    table, _ = load_part(written(tmp_path, frame), days=3)
    assert np.isclose(table[0, 2].item(), np.log(0.001))
