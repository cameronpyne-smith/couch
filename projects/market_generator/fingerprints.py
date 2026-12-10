import numpy as np


def tail_share(returns, threshold=4.0):
    spread = returns.std()
    if spread == 0:
        return 0.0
    distances = np.abs((returns - returns.mean()) / spread)
    return (distances > threshold).mean()
