import numpy as np


def tail_share(returns, threshold=4.0):
    spread = returns.std()
    if spread == 0:
        return 0.0
    distances = np.abs((returns - returns.mean()) / spread)
    return (distances > threshold).mean()


def correlation(first, second):
    if len(first) < 2 or first.std() == 0 or second.std() == 0:
        return np.nan
    return np.corrcoef(first, second)[0, 1]


def direction_memory(returns, lag=1):
    return correlation(returns[:-lag], returns[lag:])


def volatility_clustering(returns, lag=1):
    sizes = np.abs(returns)
    return correlation(sizes[:-lag], sizes[lag:])


def leverage_effect(returns, lag=1):
    return correlation(returns[:-lag], np.abs(returns[lag:]))


def unchanged_share(returns):
    return (returns == 0).mean()
