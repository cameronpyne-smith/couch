import math

import numpy as np
import pytest
from projects.market_generator.data import log_returns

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
