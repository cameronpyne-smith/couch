import numpy as np

from projects.volatility_predictor.ranges import range_volatility


def with_target(frame, floor=0.001):
    raw = range_volatility(frame["high"].to_numpy(), frame["low"].to_numpy())
    floored = np.maximum(raw, floor)
    measured = frame.assign(volatility=floored)
    targeted = measured.assign(target=measured["volatility"].shift(-1))
    return targeted.iloc[:-1]


def with_volatility(snapshot, floor=0.001):
    raw = range_volatility(snapshot["high"].to_numpy(), snapshot["low"].to_numpy())
    return snapshot.assign(volatility=np.maximum(raw, floor))


def with_targets(snapshot, floor=0.001):
    measured = with_volatility(snapshot, floor)
    by_share = measured.groupby(["market", "name"], sort=False)["volatility"]
    targeted = measured.assign(target=by_share.shift(-1))
    return targeted[targeted["target"].notna()]
