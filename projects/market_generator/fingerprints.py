import numpy as np
import pandas as pd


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


def lag_profile(returns, fingerprint, lags):
    return {lag: fingerprint(returns, lag=lag) if lag < len(returns) else np.nan for lag in lags}


def clustering_within_windows(windows, lag):
    sizes = np.abs(windows)
    return correlation(sizes[:, :-lag].ravel(), sizes[:, lag:].ravel())


FINGERPRINTS = {
    "tail_share": tail_share,
    "volatility_clustering": volatility_clustering,
    "direction_memory": direction_memory,
    "leverage_effect": leverage_effect,
    "unchanged_share": unchanged_share,
}


def measure(returns):
    return {name: fingerprint(returns) for name, fingerprint in FINGERPRINTS.items()}


def measure_shares(returns_by_share):
    rows = {share: measure(returns) for share, returns in returns_by_share.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(FINGERPRINTS))
