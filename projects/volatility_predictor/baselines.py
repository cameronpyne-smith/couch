import numpy as np


def fixed_guess(frame, value):
    return np.full(len(frame), value)


def same_as_today(frame):
    return frame["volatility"].to_numpy()

def recent_average(frame, days):
    logs = np.log(frame["volatility"])
    by_share = logs.groupby([frame["market"], frame["name"]], sort=False)
    averaged = by_share.transform(lambda one: one.rolling(days, min_periods=1).mean())
    return np.exp(averaged).to_numpy()

# HAR = heterogeneous autoregressive model
def har_features(frame):
    ones = np.ones(len(frame))
    logs = [np.log(recent_average(frame, days)) for days in (1, 5, 22)]
    return np.column_stack([ones, *logs])
