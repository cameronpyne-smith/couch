import numpy as np


def fixed_guess(frame, value):
    return np.full(len(frame), value)


def same_as_today(frame):
    return frame["volatility"].to_numpy()
