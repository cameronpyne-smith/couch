import numpy as np

from projects.volatility_predictor.ranges import range_volatility


def with_target(frame, floor=0.001):
    raw = range_volatility(frame["high"].to_numpy(), frame["low"].to_numpy())
    floored = np.maximum(raw, floor)
    measured = frame.assign(volatility=floored)
    targeted = measured.assign(target=measured["volatility"].shift(-1))
    return targeted.iloc[:-1]
