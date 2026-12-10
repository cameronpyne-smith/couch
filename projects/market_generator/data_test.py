import math

import numpy as np
import pandas as pd
import pytest
from projects.market_generator.data import log_returns, read_share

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
