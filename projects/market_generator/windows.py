import numpy as np


def windows(returns, length):
    if len(returns) < length:
        return np.empty((0, length))
    return np.lib.stride_tricks.sliding_window_view(returns, length)


def scale(returns):
    spread = returns.std()
    assert spread > 0
    return returns / spread, spread
